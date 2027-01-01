// DFlash2 speculative drafting kernels and Qwen4 auxiliary hidden-state tap gather.

struct Q4DfGatherParams {
    uint n_rows;
    uint n_embd4;
    uint n_taps;
    uint slot;
};

// Copies `src [n_rows, n_embd]` into `dst [n_rows, n_taps * n_embd]` at column offset `slot * n_embd`.
// Grid: [(n_embd/4 + 63) / 64, n_rows, 1], threads: [64, 1, 1].
kernel void q4df_gather_aux_slot(
    device const float4 *src [[buffer(0)]],
    device float4 *dst [[buffer(1)]],
    constant Q4DfGatherParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.n_embd4 || gid.y >= p.n_rows) return;
    const ulong dst_row = ulong(gid.y) * ulong(p.n_taps) * ulong(p.n_embd4);
    const ulong dst_col = ulong(p.slot) * ulong(p.n_embd4) + ulong(gid.x);
    dst[dst_row + dst_col] = src[ulong(gid.y) * ulong(p.n_embd4) + ulong(gid.x)];
}

static inline float q4df_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

static inline ushort q4df_f32_to_bf16(float v) {
    uint b = as_type<uint>(v);
    // Round-to-nearest-even matching PyTorch/Metal BF16 conversion.
    const uint lsb = (b >> 16u) & 1u;
    const uint rounding_bias = 0x7FFFu + lsb;
    b += rounding_bias;
    return ushort(b >> 16u);
}

static inline float4 q4df_bf16x4_to_f32x4(ushort4 u) {
    return float4(
        q4df_bf16_to_f32(u.x),
        q4df_bf16_to_f32(u.y),
        q4df_bf16_to_f32(u.z),
        q4df_bf16_to_f32(u.w));
}

struct Q4DfNormParams {
    uint n_rows;
    uint dim;
    float eps;
    uint add_res; // 0: y = rmsnorm(x, w); 1: res += x; y = rmsnorm(res, w)
};

// Plain RMSNorm with BF16 weights (`w`, NOT `1 + w`). Optional fused residual add in-place.
// Grid: [n_rows, 1, 1], threads: [256, 1, 1].
[[max_total_threads_per_threadgroup(256)]]
kernel void q4df_rmsnorm_bf16(
    device const float *x [[buffer(0)]],
    device const ushort *w [[buffer(1)]],
    device float *res [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Q4DfNormParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.n_rows) return;
    const ulong base = ulong(row) * ulong(p.dim);
    device const float *xr = x + base;
    device float *rr = res + base;
    device float *yr = y + base;

    float sum_sq = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = xr[i];
        if (p.add_res != 0u) {
            v += rr[i];
            rr[i] = v;
        }
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float sbuf[8];
    if (lane == 0u) sbuf[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = lane < 8u ? sbuf[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) sbuf[0] = rsqrt(s / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sbuf[0];
    for (uint i = tid; i < p.dim; i += 256u) {
        const float v = (p.add_res != 0u) ? rr[i] : xr[i];
        yr[i] = v * inv * q4df_bf16_to_f32(w[i]);
    }
}

struct Q4DfMatParams {
    uint n_rows;
    uint n_in;
    uint n_out;
};

// Bandwidth-optimal BF16 matvec for small batches (`n_rows <= 8`).
// Reads each weight row ONCE across all `n_rows` input vectors in registers.
// Grid: [(n_out + 3) / 4, 1, 1], threads: [128, 1, 1] (4 simdgroups, 1 output row each).
[[max_total_threads_per_threadgroup(128)]]
kernel void q4df_gemv_bf16(
    device const ushort *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant Q4DfMatParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint out_r = tg * 4u + sg;
    if (out_r >= p.n_out) return;
    const uint nr = p.n_rows;
    const uint n4 = p.n_in >> 2u;
    const uint tail = p.n_in & 3u;
    device const ushort4 *wr4 = (device const ushort4 *)(w + ulong(out_r) * ulong(p.n_in));
    device const float4 *x4 = (device const float4 *)x;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (uint i = lane; i < n4; i += 32u) {
        const float4 wv = q4df_bf16x4_to_f32x4(wr4[i]);
        if (nr > 0u) acc0 += dot(wv, x4[0ul * n4 + i]);
        if (nr > 1u) acc1 += dot(wv, x4[1ul * n4 + i]);
        if (nr > 2u) acc2 += dot(wv, x4[2ul * n4 + i]);
        if (nr > 3u) acc3 += dot(wv, x4[3ul * n4 + i]);
        if (nr > 4u) acc4 += dot(wv, x4[4ul * n4 + i]);
        if (nr > 5u) acc5 += dot(wv, x4[5ul * n4 + i]);
        if (nr > 6u) acc6 += dot(wv, x4[6ul * n4 + i]);
        if (nr > 7u) acc7 += dot(wv, x4[7ul * n4 + i]);
    }
    if (tail != 0u && lane < tail) {
        const uint col = (n4 << 2u) + lane;
        const float wv = q4df_bf16_to_f32(w[ulong(out_r) * ulong(p.n_in) + col]);
        if (nr > 0u) acc0 += wv * x[0ul * p.n_in + col];
        if (nr > 1u) acc1 += wv * x[1ul * p.n_in + col];
        if (nr > 2u) acc2 += wv * x[2ul * p.n_in + col];
        if (nr > 3u) acc3 += wv * x[3ul * p.n_in + col];
        if (nr > 4u) acc4 += wv * x[4ul * p.n_in + col];
        if (nr > 5u) acc5 += wv * x[5ul * p.n_in + col];
        if (nr > 6u) acc6 += wv * x[6ul * p.n_in + col];
        if (nr > 7u) acc7 += wv * x[7ul * p.n_in + col];
    }

    if (nr > 0u) { float s = simd_sum(acc0); if (lane == 0u) y[0ul * p.n_out + out_r] = s; }
    if (nr > 1u) { float s = simd_sum(acc1); if (lane == 0u) y[1ul * p.n_out + out_r] = s; }
    if (nr > 2u) { float s = simd_sum(acc2); if (lane == 0u) y[2ul * p.n_out + out_r] = s; }
    if (nr > 3u) { float s = simd_sum(acc3); if (lane == 0u) y[3ul * p.n_out + out_r] = s; }
    if (nr > 4u) { float s = simd_sum(acc4); if (lane == 0u) y[4ul * p.n_out + out_r] = s; }
    if (nr > 5u) { float s = simd_sum(acc5); if (lane == 0u) y[5ul * p.n_out + out_r] = s; }
    if (nr > 6u) { float s = simd_sum(acc6); if (lane == 0u) y[6ul * p.n_out + out_r] = s; }
    if (nr > 7u) { float s = simd_sum(acc7); if (lane == 0u) y[7ul * p.n_out + out_r] = s; }
}

// Tiled BF16 GEMM for prefill context projection (`n_rows > 8`): `y = x @ w^T`.
// Grid: [(n_out + 15) / 16, (n_rows + 15) / 16, 1], threads: [16, 16, 1].
[[max_total_threads_per_threadgroup(256)]]
kernel void q4df_gemm_bf16(
    device const ushort *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant Q4DfMatParams &p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    const uint out_c = tgpig.x * 16u + tid.x;
    const uint row = tgpig.y * 16u + tid.y;
    threadgroup float sX[16][16];
    threadgroup float sW[16][16];

    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.n_in; k0 += 16u) {
        const uint kx = k0 + tid.x;
        sX[tid.y][tid.x] = (row < p.n_rows && kx < p.n_in)
            ? x[ulong(row) * ulong(p.n_in) + kx] : 0.0f;
        const uint kw = k0 + tid.y;
        sW[tid.y][tid.x] = (out_c < p.n_out && kw < p.n_in)
            ? q4df_bf16_to_f32(w[ulong(out_c) * ulong(p.n_in) + kw]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < 16u; k++) {
            acc = fma(sX[tid.y][k], sW[k][tid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.n_rows && out_c < p.n_out) {
        y[ulong(row) * ulong(p.n_out) + out_c] = acc;
    }
}

struct Q4DfConvParams {
    uint n_rows;
    uint hidden_size;
    uint block_size;
    uint num_groups;
    uint group_size;
    uint side; // 0: prepare (input), 1: finish (output)
};

// DFlash2 grouped dynamic depthwise 2-tap causal conv within each block.
// Matches SGLang `DFlashGroupedConv._grouped_conv`:
//   base_kernel: BF16 [2 (side), 2 (tap), hidden_size]
//   delta: F32 [n_rows, 2 (side), 2 (tap), num_groups]
// Grid: [(hidden_size + 63) / 64, n_rows, 1], threads: [64, 1, 1].
kernel void q4df_grouped_conv(
    device const float *x [[buffer(0)]],
    device const float *delta [[buffer(1)]],
    device const ushort *base_k [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Q4DfConvParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= p.hidden_size || r >= p.n_rows) return;
    const uint g = d / p.group_size;
    const ulong d_base0 = ((ulong(r) * 2ul + ulong(p.side)) * 2ul + 0ul) * ulong(p.num_groups) + g;
    const ulong d_base1 = ((ulong(r) * 2ul + ulong(p.side)) * 2ul + 1ul) * ulong(p.num_groups) + g;
    const ulong b_base0 = (ulong(p.side) * 2ul + 0ul) * ulong(p.hidden_size) + d;
    const ulong b_base1 = (ulong(p.side) * 2ul + 1ul) * ulong(p.hidden_size) + d;

    const float c0 = q4df_bf16_to_f32(base_k[b_base0]) + delta[d_base0];
    float acc = c0 * x[ulong(r) * ulong(p.hidden_size) + d];
    if ((r % p.block_size) >= 1u && r >= 1u) {
        const float c1 = q4df_bf16_to_f32(base_k[b_base1]) + delta[d_base1];
        acc += c1 * x[ulong(r - 1u) * ulong(p.hidden_size) + d];
    }
    out[ulong(r) * ulong(p.hidden_size) + d] = acc;
}

struct Q4DfRopeParams {
    uint n_rows;
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint pos0;
    uint window;
    float rope_theta;
    float eps;
    uint mode; // 0: ctx KV -> BF16 ring cache; 1: draft block Q+K in-place F32
};

// Per-head RMSNorm (BF16 weights) + NeoX RoPE (`rotate_half`) for DFlash2.
// mode=0: Grid [kv_heads, n_rows, 1], threads [32, 1, 1] -> writes BF16 k_cache/v_cache at (pos0 + r) % window.
// mode=1: Grid [q_heads + kv_heads, n_rows, 1], threads [32, 1, 1] -> norms + rotates Q & K in place.
kernel void q4df_qk_norm_rope(
    device float *q_buf [[buffer(0)]],
    device float *k_buf [[buffer(1)]],
    device const float *v_buf [[buffer(2)]],
    device const ushort *q_norm [[buffer(3)]],
    device const ushort *k_norm [[buffer(4)]],
    device ushort *k_cache [[buffer(5)]],
    device ushort *v_cache [[buffer(6)]],
    constant Q4DfRopeParams &p [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint r = tgpig.y;
    if (r >= p.n_rows) return;
    const uint hd = p.head_dim;
    const uint half_d = hd >> 1u;
    const uint pos = p.pos0 + r;

    bool is_q = false;
    uint h = tgpig.x;
    if (p.mode == 1u) {
        if (h < p.q_heads) {
            is_q = true;
        } else {
            h -= p.q_heads;
            if (h >= p.kv_heads) return;
        }
    } else if (h >= p.kv_heads) {
        return;
    }

    const uint n_heads = is_q ? p.q_heads : p.kv_heads;
    device float *row_ptr = (is_q ? q_buf : k_buf) + (ulong(r) * ulong(n_heads) + ulong(h)) * ulong(hd);
    device const ushort *nw = is_q ? q_norm : k_norm;

    // 1. Per-head RMSNorm.
    float sq = 0.0f;
    for (uint i = lane; i < hd; i += 32u) {
        const float v = row_ptr[i];
        sq += v * v;
    }
    const float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);

    // 2. Apply norm weight + NeoX RoPE in registers per pair (i, i + half_d).
    const float fpos = float(pos);
    const float log_theta = log(p.rope_theta);
    const ulong slot = ulong(pos % p.window);
    const ulong cache_off = (slot * ulong(p.kv_heads) + ulong(h)) * ulong(hd);
    const ulong v_off = (ulong(r) * ulong(p.kv_heads) + ulong(h)) * ulong(hd);

    for (uint i = lane; i < half_d; i += 32u) {
        const float a = row_ptr[i] * inv * q4df_bf16_to_f32(nw[i]);
        const float b = row_ptr[i + half_d] * inv * q4df_bf16_to_f32(nw[i + half_d]);
        const float freq = exp(-log_theta * (float(2u * i) / float(hd)));
        const float ang = fpos * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        const float ra = a * c - b * s;
        const float rb = a * s + b * c;
        if (p.mode == 0u) {
            k_cache[cache_off + i] = q4df_f32_to_bf16(ra);
            k_cache[cache_off + i + half_d] = q4df_f32_to_bf16(rb);
            v_cache[cache_off + i] = q4df_f32_to_bf16(v_buf[v_off + i]);
            v_cache[cache_off + i + half_d] = q4df_f32_to_bf16(v_buf[v_off + i + half_d]);
        } else {
            row_ptr[i] = ra;
            row_ptr[i + half_d] = rb;
        }
    }
}

struct Q4DfAttnParams {
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint ctx_len;
    uint n_block;
    uint window;
    float scale;
};

// Causal sliding-window GQA attention for DFlash2 draft block (`n_block <= 8`, `head_dim <= 128`).
// Query row `r` at position `ctx_len + r` attends to ring KV `[max(0, pos_q + 1 - window), ctx_len)`
// plus ephemeral block KV `[0, r]`.
// Grid: [q_heads, n_block, 1], threads: [128, 1, 1] (4 simdgroups cooperating across keys).
[[max_total_threads_per_threadgroup(128)]]
kernel void q4df_swa_gqa_attn(
    device const float *q_blk [[buffer(0)]],
    device const float *k_blk [[buffer(1)]],
    device const float *v_blk [[buffer(2)]],
    device const ushort *k_cache [[buffer(3)]],
    device const ushort *v_cache [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant Q4DfAttnParams &p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint qh = tgpig.x;
    const uint r = tgpig.y;
    if (qh >= p.q_heads || r >= p.n_block) return;
    const uint group_sz = p.q_heads / p.kv_heads;
    const uint kvh = qh / group_sz;
    const uint hd = p.head_dim;
    const uint hd4 = hd >> 2u;

    const uint pos_q = p.ctx_len + r;
    const uint ctx_start = (pos_q + 1u > p.window) ? (pos_q + 1u - p.window) : 0u;
    const uint ctx_count = (p.ctx_len > ctx_start) ? (p.ctx_len - ctx_start) : 0u;
    const uint total_keys = ctx_count + (r + 1u);

    const bool active = lane < hd4;
    const ulong q_off = (ulong(r) * ulong(p.q_heads) + ulong(qh)) * ulong(hd);
    const float4 qv = active
        ? *(device const float4 *)(q_blk + q_off + lane * 4u)
        : float4(0.0f);

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float4 o_run = float4(0.0f);

    const uint kv_row_stride = p.kv_heads * hd;
    for (uint idx = sg; idx < total_keys; idx += 4u) {
        float4 kv = float4(0.0f);
        float4 vv = float4(0.0f);
        if (active) {
            if (idx < ctx_count) {
                const uint abs_pos = ctx_start + idx;
                const ulong slot = ulong(abs_pos % p.window);
                const ulong off = slot * ulong(kv_row_stride) + ulong(kvh) * ulong(hd) + lane * 4u;
                kv = q4df_bf16x4_to_f32x4(*(device const ushort4 *)(k_cache + off));
                vv = q4df_bf16x4_to_f32x4(*(device const ushort4 *)(v_cache + off));
            } else {
                const uint b = idx - ctx_count;
                const ulong off = (ulong(b) * ulong(p.kv_heads) + ulong(kvh)) * ulong(hd) + lane * 4u;
                kv = *(device const float4 *)(k_blk + off);
                vv = *(device const float4 *)(v_blk + off);
            }
        }
        const float score = simd_sum(dot(qv, kv)) * p.scale;
        const float m_new = max(m_run, score);
        const float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        const float beta = exp(score - m_new);
        l_run = l_run * alpha + beta;
        o_run = o_run * alpha + vv * beta;
        m_run = m_new;
    }

    // Reduce the 4 simdgroups' partial (m, l, o) via threadgroup memory.
    threadgroup float sm[4];
    threadgroup float sl[4];
    threadgroup float4 so[4][32];
    if (lane == 0u) {
        sm[sg] = m_run;
        sl[sg] = l_run;
    }
    so[sg][lane] = o_run;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float mg = -INFINITY;
        for (uint s = 0u; s < 4u; s++) {
            mg = max(mg, sm[s]);
        }
        float lg = 0.0f;
        float4 og = float4(0.0f);
        for (uint s = 0u; s < 4u; s++) {
            if (sl[s] > 0.0f) {
                const float w = exp(sm[s] - mg);
                lg += sl[s] * w;
                og += so[s][lane] * w;
            }
        }
        if (active) {
            const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
            *(device float4 *)(out + q_off + lane * 4u) = og * inv_l;
        }
    }
}

struct Q4DfSwigluParams {
    uint n4;
};

// Elementwise `silu(gate) * up` in float4 chunks.
// Grid: [(n4 + 255) / 256, 1, 1], threads: [256, 1, 1].
kernel void q4df_swiglu(
    device const float4 *gate [[buffer(0)]],
    device const float4 *up [[buffer(1)]],
    device float4 *out [[buffer(2)]],
    constant Q4DfSwigluParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n4) return;
    const float4 g = gate[i];
    const float4 s = g / (1.0f + exp(-g));
    out[i] = s * up[i];
}

struct Q4DfTopkParams {
    uint n_vocab;
    uint n_parts;
    uint n_rows;
    uint k;
};

static inline bool q4df_better(float va, uint ia, float vb, uint ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Exact stage-1 top-k (`k <= 16`) per row slice using register sorted top-k + k-round TG extract.
// Grid: [n_parts, n_rows, 1], threads: [256, 1, 1].
[[max_total_threads_per_threadgroup(256)]]
kernel void q4df_topk16_part(
    device const float *logits [[buffer(0)]],
    device float *part_val [[buffer(1)]],
    device uint *part_idx [[buffer(2)]],
    constant Q4DfTopkParams &p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint tg = tgpig.x;
    const uint row = tgpig.y;
    if (row >= p.n_rows || tg >= p.n_parts) return;
    const uint k = min(p.k, 16u);
    const uint chunk = (p.n_vocab + p.n_parts - 1u) / p.n_parts;
    const uint lo = tg * chunk;
    const uint hi = min(lo + chunk, p.n_vocab);
    device const float *lr = logits + ulong(row) * ulong(p.n_vocab);

    float tv[16];
    uint ti[16];
    for (uint j = 0u; j < k; j++) {
        tv[j] = -INFINITY;
        ti[j] = 0xFFFFFFFFu;
    }

    for (uint i = lo + tid; i < hi; i += 256u) {
        const float v = lr[i];
        if (q4df_better(v, i, tv[k - 1u], ti[k - 1u])) {
            uint pos = k - 1u;
            while (pos > 0u && q4df_better(v, i, tv[pos - 1u], ti[pos - 1u])) {
                tv[pos] = tv[pos - 1u];
                ti[pos] = ti[pos - 1u];
                pos--;
            }
            tv[pos] = v;
            ti[pos] = i;
        }
    }

    threadgroup float pv[8];
    threadgroup uint pi[8];
    uint ptr = 0u;
    const ulong out_base = (ulong(row) * ulong(p.n_parts) + ulong(tg)) * ulong(k);
    for (uint r = 0u; r < k; r++) {
        float bv = (ptr < k) ? tv[ptr] : -INFINITY;
        uint bi = (ptr < k) ? ti[ptr] : 0xFFFFFFFFu;
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_down(bv, o);
            const uint oi = simd_shuffle_down(bi, o);
            if (q4df_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { pv[sg] = bv; pi[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wv = -INFINITY;
        uint wi = 0xFFFFFFFFu;
        for (uint s = 0u; s < 8u; s++) {
            if (q4df_better(pv[s], pi[s], wv, wi)) { wv = pv[s]; wi = pi[s]; }
        }
        if (ptr < k && ti[ptr] == wi) {
            ptr++;
        }
        if (tid == 0u) {
            part_val[out_base + r] = wv;
            part_idx[out_base + r] = wi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Exact stage-2 top-k (`k <= 16`) reducing `n_parts * k <= 1024` stage-1 candidates per row.
// Grid: [1, n_rows, 1], threads: [256, 1, 1].
[[max_total_threads_per_threadgroup(256)]]
kernel void q4df_topk16_final(
    device const float *part_val [[buffer(0)]],
    device const uint *part_idx [[buffer(1)]],
    device uint *out_idx [[buffer(2)]],
    device float *out_val [[buffer(3)]],
    constant Q4DfTopkParams &p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgpig.y;
    if (row >= p.n_rows) return;
    const uint k = min(p.k, 16u);
    const uint total = p.n_parts * k;
    const ulong in_base = ulong(row) * ulong(total);

    float tv[16];
    uint ti[16];
    uint count = 0u;
    for (uint i = tid; i < total && count < 16u; i += 256u) {
        const float v = part_val[in_base + i];
        const uint id = part_idx[in_base + i];
        uint pos = count;
        while (pos > 0u && q4df_better(v, id, tv[pos - 1u], ti[pos - 1u])) {
            tv[pos] = tv[pos - 1u];
            ti[pos] = ti[pos - 1u];
            pos--;
        }
        tv[pos] = v;
        ti[pos] = id;
        count++;
    }

    threadgroup float pv[8];
    threadgroup uint pi[8];
    uint ptr = 0u;
    const ulong out_base = ulong(row) * ulong(k);
    for (uint r = 0u; r < k; r++) {
        float bv = (ptr < count) ? tv[ptr] : -INFINITY;
        uint bi = (ptr < count) ? ti[ptr] : 0xFFFFFFFFu;
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_down(bv, o);
            const uint oi = simd_shuffle_down(bi, o);
            if (q4df_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { pv[sg] = bv; pi[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wv = -INFINITY;
        uint wi = 0xFFFFFFFFu;
        for (uint s = 0u; s < 8u; s++) {
            if (q4df_better(pv[s], pi[s], wv, wi)) { wv = pv[s]; wi = pi[s]; }
        }
        if (ptr < count && ti[ptr] == wi) {
            ptr++;
        }
        if (tid == 0u) {
            out_idx[out_base + r] = (wi == 0xFFFFFFFFu) ? 0u : wi;
            out_val[out_base + r] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
