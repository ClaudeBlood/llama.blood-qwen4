// Inkling 2 kernels: attn
// Formulas ported from llama.cpp (llama.cpp/src/models/inkling2.cpp, tests/inkling/ref.py, MIT).

struct InkPrepKvParams {
    uint rows;
    uint kv_heads;
    uint cap;
    uint pos0;
    uint full;
    float qk_clip;
    float eps;
};

struct InkPrepQrParams {
    uint rows;
    uint heads;
    uint pos0;
    uint full;
    uint log_scale_floor;
    float qk_clip;
    float rel_clip_thresh;
    float log_scale_alpha;
};

static inline float ink_tau(uint pos, uint full, uint floor_n, float alpha) {
    if (full == 0u || pos + 1u <= floor_n) return 1.0f;
    return 1.0f + alpha * precise::log(float(pos + 1u) / float(floor_n));
}

// Clip K per KV head to L2 <= qk_clip, RMSNorm V per KV head (no weight), store both as f16
// into [kv_heads][cap][128] (linear for full layers, ring mod cap for windowed layers).
// Grid: (ceil(kv_heads / 4), rows, 1). Threads: (128, 1, 1) (4 simdgroups).
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_prep_kv(
    device const float4 *k [[buffer(0)]],
    device const float4 *v [[buffer(1)]],
    device half4 *k_cache [[buffer(2)]],
    device half4 *v_cache [[buffer(3)]],
    constant InkPrepKvParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg.x * 4u + sg;
    const uint r = tg.y;
    if (g >= p.kv_heads || r >= p.rows) return;

    const ulong src_off = (ulong(r) * p.kv_heads + g) * 32u + lane;
    const uint pos = p.pos0 + r;
    const uint phys = (p.full != 0u) ? pos : (pos % p.cap);
    const ulong dst_off = (ulong(g) * p.cap + phys) * 32u + lane;

    const float4 kv = k[src_off];
    const float k_norm = sqrt(simd_sum(dot(kv, kv)));
    const float k_scale = (k_norm > p.qk_clip) ? (p.qk_clip / k_norm) : 1.0f;
    k_cache[dst_off] = half4(kv * k_scale);

    const float4 vv = v[src_off];
    const float v_sq = simd_sum(dot(vv, vv));
    const float v_inv = rsqrt(v_sq * (1.0f / 128.0f) + p.eps);
    v_cache[dst_off] = half4(vv * v_inv);
}

// Multiply Q by q_clip, clip L2 <= qk_clip, multiply R by rel_clip, clip L2 <= rel_clip_thresh,
// and multiply both by tau for full layers.
// Grid: (ceil(heads / 4), rows, 1). Threads: (128, 1, 1) (4 simdgroups).
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_prep_qr(
    device const float4 *q [[buffer(0)]],
    device const float4 *q_clip [[buffer(1)]],
    device const float4 *r [[buffer(2)]],
    device const float4 *rel_clip [[buffer(3)]],
    device float4 *q_ready [[buffer(4)]],
    device float4 *r_ready [[buffer(5)]],
    constant InkPrepQrParams &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tg.x * 4u + sg;
    const uint row = tg.y;
    if (h >= p.heads || row >= p.rows) return;

    const float tau = ink_tau(p.pos0 + row, p.full, p.log_scale_floor, p.log_scale_alpha);

    const ulong q_off = (ulong(row) * p.heads + h) * 32u + lane;
    const float4 qv = q[q_off] * q_clip[ulong(h) * 32u + lane];
    const float q_norm = sqrt(simd_sum(dot(qv, qv)));
    const float q_scale = ((q_norm > p.qk_clip) ? (p.qk_clip / q_norm) : 1.0f) * tau;
    q_ready[q_off] = qv * q_scale;

    float4 rv = float4(0.0f);
    if (lane < 4u) {
        const ulong r_off = (ulong(row) * p.heads + h) * 4u + lane;
        rv = r[r_off] * rel_clip[ulong(h) * 4u + lane];
    }
    const float r_norm = sqrt(simd_sum(dot(rv, rv)));
    if (lane < 4u) {
        const float r_scale = ((r_norm > p.rel_clip_thresh) ? (p.rel_clip_thresh / r_norm) : 1.0f) * tau;
        const ulong r_off = (ulong(row) * p.heads + h) * 4u + lane;
        r_ready[r_off] = rv * r_scale;
    }
}

struct InkBiasTabParams {
    uint heads;
    uint rel_extent;
    uint n_d;
    uint pos;
    uint full;
    uint log_scale_floor;
    float rel_clip_thresh;
    float log_scale_alpha;
};

struct InkAttnDecParams {
    uint heads;
    uint kv_heads;
    uint cap;
    uint pos;
    uint window;
    uint rel_extent;
    uint n_parts;
    uint log_scale_floor;
    float scale;
    float qk_clip;
    float rel_clip_thresh;
    float log_scale_alpha;
};

struct InkAttnMergeParams {
    uint heads;
    uint n_parts;
};

// Precompute 1-row relative bias table: bias_tab[h, d] = dot(r_ready[h], rel_bias[d]) * LOG2E
// for d in [0, n_d), reading raw r and rel_clip directly (fusing clip + tau).
// Grid: (ceil(n_d / 32), ceil(heads / 24), 1). Threads: (128, 1, 1) (4 simdgroups, 8 dists/sg).
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_rel_bias_tab(
    device const float4 *r [[buffer(0)]],
    device const float4 *rel_clip [[buffer(1)]],
    device const float *rel_bias [[buffer(2)]],
    device float *bias_tab [[buffer(3)]],
    constant InkBiasTabParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr float INK_LOG2E = 1.4426950408889634f;
    const uint d_base = tg.x * 32u;
    const uint h_base = tg.y * 24u;
    if (d_base >= p.n_d || h_base >= p.heads) return;

    const uint hn = min(24u, p.heads - h_base);
    const float tau = ink_tau(p.pos, p.full, p.log_scale_floor, p.log_scale_alpha);

    threadgroup float r_tg[24u * 16u];
    threadgroup float4 *r_tg4 = (threadgroup float4 *)r_tg;

    // Cooperatively load, clip, and scale up to 24 heads of r into r_tg (4 simdgroups, 6 heads each)
    for (uint hi = sg; hi < 24u; hi += 4u) {
        if (hi < hn) {
            const uint h = h_base + hi;
            float4 rv = float4(0.0f);
            if (lane < 4u) {
                rv = r[ulong(h) * 4u + lane] * rel_clip[ulong(h) * 4u + lane];
            }
            const float rn = sqrt(simd_sum(dot(rv, rv)));
            if (lane < 4u) {
                const float rs = ((rn > p.rel_clip_thresh) ? (p.rel_clip_thresh / rn) : 1.0f) * tau * INK_LOG2E;
                r_tg4[hi * 4u + lane] = rv * rs;
            }
        } else if (lane < 4u) {
            r_tg4[hi * 4u + lane] = float4(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint d0 = d_base + sg * 8u;
    if (d0 >= p.n_d) return;

    if (d0 + 8u <= p.rel_extent && hn == 24u) {
        // Fast path: 3 x (8x8) simdgroup_matrix multiply: r_tg[24, 16] @ rel_bias[d0..d0+7, 16]^T -> [24, 8]
        simdgroup_float8x8 rb0, rb1;
        simdgroup_load(rb0, rel_bias + ulong(d0) * 16u, 16u, ulong2(0), true);
        simdgroup_load(rb1, rel_bias + ulong(d0) * 16u + 8u, 16u, ulong2(0), true);
        for (uint hb = 0u; hb < 3u; hb++) {
            simdgroup_float8x8 ra0, ra1;
            simdgroup_load(ra0, r_tg + hb * 8u * 16u, 16u);
            simdgroup_load(ra1, r_tg + hb * 8u * 16u + 8u, 16u);
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            simdgroup_multiply_accumulate(acc, ra0, rb0, acc);
            simdgroup_multiply_accumulate(acc, ra1, rb1, acc);
            simdgroup_store(acc, bias_tab + ulong(h_base + hb * 8u) * p.rel_extent + d0, p.rel_extent);
        }
    } else {
        // General fallback for non-multiple-of-8 rel_extent or heads % 24 != 0
        const uint d_end = min(d0 + 8u, p.n_d);
        device const float4 *rb4 = (device const float4 *)rel_bias;
        for (uint d = d0; d < d_end; d++) {
            const float4 b0 = rb4[ulong(d) * 4u + 0u];
            const float4 b1 = rb4[ulong(d) * 4u + 1u];
            const float4 b2 = rb4[ulong(d) * 4u + 2u];
            const float4 b3 = rb4[ulong(d) * 4u + 3u];
            if (lane < hn) {
                const float v = dot(r_tg4[lane * 4u + 0u], b0)
                              + dot(r_tg4[lane * 4u + 1u], b1)
                              + dot(r_tg4[lane * 4u + 2u], b2)
                              + dot(r_tg4[lane * 4u + 3u], b3);
                bias_tab[ulong(h_base + lane) * p.rel_extent + d] = v;
            }
        }
    }
}

struct InkHalf8 {
    half4 lo;
    half4 hi;
};

static inline float ink_hsum16(float x) {
    x += simd_shuffle_xor(x, 8);
    x += simd_shuffle_xor(x, 4);
    x += simd_shuffle_xor(x, 2);
    x += simd_shuffle_xor(x, 1);
    return x;
}

// High-bandwidth half-warp streaming split-KV 1-row decode kernel (head_dim = 128, rel_dim = 16).
// 1 simdgroup (32 lanes) per query head, split into 2 half-warps of 16 lanes each:
//   - Half-warp 0 (lanes 0..15) processes even cells, half-warp 1 (lanes 16..31) processes odd cells.
//   - Each lane reads 128-bit InkHalf8 (8 halfs = 16 B) -> 32 lanes read 2 full cells (512 B) coalesced!
//   - In-loop rel_bias uses all 16 lanes of each half-warp (exact match for rel_dim = 16, 1 reg, 0 divergence!).
//   - 2x-unrolled (4 cells/iter) with overlapped V loads; half-warps merge once at the end.
// Grid: (kv_heads * n_hgroups, 1, n_parts). Threads: (rh * 32, 1, 1).
template <bool INK_FULL, bool INK_USE_TAB>
kernel void ink_attn_dec(
    device const float4 *q [[buffer(0)]],
    device const float4 *q_clip [[buffer(1)]],
    device const float *r [[buffer(2)]],
    device const float *rel_clip [[buffer(3)]],
    device const float *rel_bias [[buffer(4)]],
    device const float *bias_tab [[buffer(5)]],
    device const InkHalf8 *k_cache [[buffer(6)]],
    device const InkHalf8 *v_cache [[buffer(7)]],
    device float4 *part_o [[buffer(8)]],
    device float2 *part_ms [[buffer(9)]],
    constant InkAttnDecParams &p [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint INK_D8 = 16u;
    constexpr float INK_LOG2E = 1.4426950408889634f;
    constexpr float INK_LN2   = 0.6931471805599453f;

    const uint R = p.heads / p.kv_heads;
    const uint n_hgroups = (R + 7u) / 8u;
    const uint g = tg.x / n_hgroups;
    const uint hg = tg.x % n_hgroups;
    const uint part = tg.z;
    if (g >= p.kv_heads || part >= p.n_parts) return;

    const uint h_rel = hg * 8u + sg;
    if (h_rel >= R) return;
    const uint h = g * R + h_rel;
    const uint pos = p.pos;

    const uint j_start = (!INK_FULL && (pos + 1u > p.window)) ? (pos + 1u - p.window) : 0u;
    const uint total_cells = pos + 1u - j_start;
    const uint chunk = (total_cells + p.n_parts - 1u) / p.n_parts;
    const uint c_start = j_start + part * chunk;
    const uint c_end = min(pos + 1u, c_start + chunk);

    const ulong part_row = ulong(part) * p.heads + h;
    if (c_start >= c_end) {
        part_o[part_row * 32u + lane] = float4(0.0f);
        if (lane == 0u) part_ms[part_row] = float2(-FLT_MAX, 0.0f);
        return;
    }

    const uint sub = lane >> 4;   // 0 or 1
    const uint d8 = lane & 15u;   // 0..15 (dims 8*d8 .. 8*d8+7)

    const float tau = ink_tau(pos, INK_FULL ? 1u : 0u, p.log_scale_floor, p.log_scale_alpha);

    // Load & clip Q (each lane holds 8 floats: q0, q1; all 32 lanes compute identical q_norm via ink_hsum16)
    const ulong q_base = ulong(h) * 32u + d8 * 2u;
    const float4 qv0 = q[q_base] * q_clip[q_base];
    const float4 qv1 = q[q_base + 1u] * q_clip[q_base + 1u];
    const float q_norm = sqrt(ink_hsum16(dot(qv0, qv0) + dot(qv1, qv1)));
    const float q_sc = ((q_norm > p.qk_clip) ? (p.qk_clip / q_norm) : 1.0f) * tau * (p.scale * INK_LOG2E);
    const float4 q0 = qv0 * q_sc;
    const float4 q1 = qv1 * q_sc;

    device const InkHalf8 *k8 = k_cache + ulong(g) * p.cap * INK_D8;
    device const InkHalf8 *v8 = v_cache + ulong(g) * p.cap * INK_D8;

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float m = -FLT_MAX;
    float z = 0.0f;

    const uint near_start = (pos + 1u > p.rel_extent) ? (pos + 1u - p.rel_extent) : 0u;
    const uint split = clamp(near_start, c_start, c_end);

    // 1. Far range [c_start, split): dist >= rel_extent -> zero relative bias
    // Each iteration processes 2 cells (1 cell per half-warp) via 128-bit coalesced InkHalf8 loads!
    if (c_start < split) {
        uint cur = c_start;
        while (cur < split) {
            const uint phys0 = INK_FULL ? cur : (cur % p.cap);
            const uint seg_len = INK_FULL ? (split - cur) : min(split - cur, p.cap - phys0);
            uint off = phys0 * INK_D8 + lane;
            uint i = 0u;
            for (; i + 1u < seg_len; i += 2u) {
                const InkHalf8 ka = k8[off];
                const float sa = ink_hsum16(dot(q0, float4(ka.lo)) + dot(q1, float4(ka.hi)));
                const InkHalf8 va = v8[off];
                if (sa > m) {
                    const float f = (z > 0.0f) ? exp2(m - sa) : 0.0f;
                    z *= f;
                    acc0 *= f;
                    acc1 *= f;
                    m = sa;
                }
                const float wa = exp2(sa - m);
                z += wa;
                acc0 = fma(wa, float4(va.lo), acc0);
                acc1 = fma(wa, float4(va.hi), acc1);
                off += 32u;
            }
            if (i < seg_len) {
                const uint off1 = (phys0 + i) * INK_D8 + d8;
                const InkHalf8 ka = k8[off1];
                const float sa = ink_hsum16(dot(q0, float4(ka.lo)) + dot(q1, float4(ka.hi)));
                const InkHalf8 va = v8[off1];
                if (sub == 0u) {
                    if (sa > m) {
                        const float f = (z > 0.0f) ? exp2(m - sa) : 0.0f;
                        z *= f;
                        acc0 *= f;
                        acc1 *= f;
                        m = sa;
                    }
                    const float wa = exp2(sa - m);
                    z += wa;
                    acc0 = fma(wa, float4(va.lo), acc0);
                    acc1 = fma(wa, float4(va.hi), acc1);
                }
            }
            cur += seg_len;
        }
    }

    // 2. Near range [split, c_end): dist < rel_extent -> includes relative distance bias
    if (split < c_end) {
        float r_reg = 0.0f;
        if (!INK_USE_TAB) {
            const float rv = r[ulong(h) * 16u + d8] * rel_clip[ulong(h) * 16u + d8];
            const float r_norm = sqrt(ink_hsum16(rv * rv));
            const float r_sc = ((r_norm > p.rel_clip_thresh) ? (p.rel_clip_thresh / r_norm) : 1.0f) * tau * INK_LOG2E;
            r_reg = rv * r_sc;
        }
        device const float *bias_h = INK_USE_TAB ? (bias_tab + ulong(h) * p.rel_extent) : nullptr;

        uint cur = split;
        while (cur < c_end) {
            const uint phys0 = INK_FULL ? cur : (cur % p.cap);
            const uint seg_len = INK_FULL ? (c_end - cur) : min(c_end - cur, p.cap - phys0);
            uint off = phys0 * INK_D8 + lane;
            uint d = pos - cur;
            uint i = 0u;
            for (; i + 1u < seg_len; i += 2u) {
                const InkHalf8 ka = k8[off];
                const uint da = d - sub;
                float sa;
                if (INK_USE_TAB) {
                    sa = ink_hsum16(dot(q0, float4(ka.lo)) + dot(q1, float4(ka.hi))) + bias_h[da];
                } else {
                    const float pa = fma(r_reg, rel_bias[da * 16u + d8], dot(q0, float4(ka.lo)) + dot(q1, float4(ka.hi)));
                    sa = ink_hsum16(pa);
                }
                const InkHalf8 va = v8[off];
                if (sa > m) {
                    const float f = (z > 0.0f) ? exp2(m - sa) : 0.0f;
                    z *= f;
                    acc0 *= f;
                    acc1 *= f;
                    m = sa;
                }
                const float wa = exp2(sa - m);
                z += wa;
                acc0 = fma(wa, float4(va.lo), acc0);
                acc1 = fma(wa, float4(va.hi), acc1);
                off += 32u;
                d -= 2u;
            }
            if (i < seg_len) {
                const uint off1 = (phys0 + i) * INK_D8 + d8;
                const InkHalf8 ka = k8[off1];
                float sa;
                if (INK_USE_TAB) {
                    sa = ink_hsum16(dot(q0, float4(ka.lo)) + dot(q1, float4(ka.hi))) + bias_h[d];
                } else {
                    const float pa = fma(r_reg, rel_bias[d * 16u + d8], dot(q0, float4(ka.lo)) + dot(q1, float4(ka.hi)));
                    sa = ink_hsum16(pa);
                }
                const InkHalf8 va = v8[off1];
                if (sub == 0u) {
                    if (sa > m) {
                        const float f = (z > 0.0f) ? exp2(m - sa) : 0.0f;
                        z *= f;
                        acc0 *= f;
                        acc1 *= f;
                        m = sa;
                    }
                    const float wa = exp2(sa - m);
                    z += wa;
                    acc0 = fma(wa, float4(va.lo), acc0);
                    acc1 = fma(wa, float4(va.hi), acc1);
                }
            }
            cur += seg_len;
        }
    }

    // Merge the two half-warps' partial (acc, m, z) once and store (sequentially to minimize peak regs)
    const float m_other = simd_shuffle_xor(m, 16);
    const float z_other = simd_shuffle_xor(z, 16);
    const float top = max(m, m_other);
    const float f0 = (z > 0.0f) ? exp2(m - top) : 0.0f;
    const float f1 = (z_other > 0.0f) ? exp2(m_other - top) : 0.0f;
    {
        const float4 a0_other = simd_shuffle_xor(acc0, 16);
        if (sub == 0u) part_o[part_row * 32u + d8 * 2u] = acc0 * f0 + a0_other * f1;
    }
    {
        const float4 a1_other = simd_shuffle_xor(acc1, 16);
        if (sub == 0u) {
            part_o[part_row * 32u + d8 * 2u + 1u] = acc1 * f0 + a1_other * f1;
            if (d8 == 0u) {
                const float z_tot = z * f0 + z_other * f1;
                part_ms[part_row] = (z_tot > 0.0f) ? float2(top * INK_LN2, z_tot) : float2(-FLT_MAX, 0.0f);
            }
        }
    }
}

#define INK_DEC_INST(NAME, FULL, TAB) \
    template [[host_name(NAME)]] \
    kernel void ink_attn_dec<FULL, TAB>( \
        device const float4 *, device const float4 *, device const float *, device const float *, \
        device const float *, device const float *, device const InkHalf8 *, device const InkHalf8 *, \
        device float4 *, device float2 *, constant InkAttnDecParams &, uint3, uint, uint);
INK_DEC_INST("ink_attn_dec_win_loop",  false, false)
INK_DEC_INST("ink_attn_dec_full_loop", true,  false)
INK_DEC_INST("ink_attn_dec_win_tab",   false, true)
INK_DEC_INST("ink_attn_dec_full_tab",  true,  true)
#undef INK_DEC_INST

// Merge split-KV partial outputs for 1 row, apply zero-value sink logit, and fuse sigmoid(gate).
// Grid: (ceil(heads / 4), 1, 1). Threads: (128, 1, 1) (4 simdgroups, 1 head per simdgroup).
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_attn_merge(
    device const float4 *part_o [[buffer(0)]],
    device const float2 *part_ms [[buffer(1)]],
    device const float *sink [[buffer(2)]],
    device const float4 *gate [[buffer(3)]],
    device float4 *out [[buffer(4)]],
    constant InkAttnMergeParams &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint INK_D4 = 32u;
    const uint h = tg * 4u + sg;
    if (h >= p.heads) return;

    const float sink_val = sink[h];
    float top = sink_val;
    for (uint i = 0u; i < p.n_parts; i++) {
        const float2 mz = part_ms[ulong(i) * p.heads + h];
        if (mz.y > 0.0f) top = max(top, mz.x);
    }

    float4 o = float4(0.0f);
    float z = precise::exp(sink_val - top);
    for (uint i = 0u; i < p.n_parts; i++) {
        const float2 mz = part_ms[ulong(i) * p.heads + h];
        if (mz.y > 0.0f) {
            const float f = precise::exp(mz.x - top);
            o += f * part_o[(ulong(i) * p.heads + h) * INK_D4 + lane];
            z += f * mz.y;
        }
    }

    const float4 att = (z > 0.0f) ? (o / z) : float4(0.0f);
    const float4 gv = gate[ulong(h) * INK_D4 + lane];
    const float4 sig = 1.0f / (1.0f + precise::exp(-gv));
    out[ulong(h) * INK_D4 + lane] = att * sig;
}

struct InkAttnPrefillParams {
    uint rows;
    uint heads;
    uint kv_heads;
    uint cap;
    uint pos0;
    uint window;
    uint rel_extent;
    float scale;
};

// Causal FlashAttention for prefill (up to 512 rows, 1 query head x 8 query rows per TG, head_dim = 128).
// Handles both full (linear KV) and windowed (ring KV mod cap) layers, learned relative distance bias
// (zero-cost skip when tile has dist >= rel_extent), zero-value sink logit, and fused sigmoid(gate).
// Grid: (heads, ceil(rows / 8), 1). Threads: (256, 1, 1) (8 simdgroups).
template <bool INK_FULL>
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_attn_prefill(
    device const float *q_ready [[buffer(0)]],
    device const float *r_ready [[buffer(1)]],
    device const float4 *rel_bias4 [[buffer(2)]],
    device const half *k_cache [[buffer(3)]],
    device const half *v_cache [[buffer(4)]],
    device const float *sink [[buffer(5)]],
    device const float *gate [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant InkAttnPrefillParams &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint INK_D = 128u;
    constexpr uint INK_QB = 8u;
    constexpr uint INK_BLK = 64u;

    const uint h = tg.x;
    const uint q0 = tg.y * INK_QB;
    if (h >= p.heads || q0 >= p.rows) return;

    const uint qn = min(INK_QB, p.rows - q0);
    const uint g = h / (p.heads / p.kv_heads);

    threadgroup float q_tg[INK_QB * INK_D];
    threadgroup float r_tg[INK_QB * 16u];
    threadgroup float s[INK_QB * INK_BLK];
    threadgroup float rescale_diag[64u];
    threadgroup half kv_odd[8u * INK_D];

    for (uint i = tid; i < INK_QB * INK_D; i += 256u) {
        const uint qi = i / INK_D;
        const uint d = i % INK_D;
        q_tg[i] = (qi < qn) ? q_ready[(ulong(q0 + qi) * p.heads + h) * INK_D + d] : 0.0f;
    }
    if (tid < INK_QB * 16u) {
        const uint qi = tid >> 4;
        const uint d = tid & 15u;
        r_tg[tid] = (qi < qn) ? r_ready[(ulong(q0 + qi) * p.heads + h) * 16u + d] : 0.0f;
    }
    if (tid < 64u) rescale_diag[tid] = 0.0f;

    simdgroup_float8x8 o[2];
    o[0] = simdgroup_float8x8(0.0f);
    o[1] = simdgroup_float8x8(0.0f);

    // Initialize online softmax with the zero-value sink logit so exp(s)/(exp(sink) + sum exp(s)) is exact.
    float m_run = (sg < qn) ? sink[ulong(q0 + sg) * p.heads + h] : 0.0f;
    float z_run = 1.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Keep this simdgroup's 16-float relative query vector in 4 float4 registers
    threadgroup const float4 *r_tg4 = (threadgroup const float4 *)(r_tg + sg * 16u);
    const float4 r0 = r_tg4[0];
    const float4 r1 = r_tg4[1];
    const float4 r2 = r_tg4[2];
    const float4 r3 = r_tg4[3];

    device const half *k = k_cache + ulong(g) * p.cap * INK_D;
    device const half *v = v_cache + ulong(g) * p.cap * INK_D;
    device const half4 *k4 = (device const half4 *)k;
    device const half4 *v4 = (device const half4 *)v;

    const uint first_pos = p.pos0 + q0;
    const uint last_pos = p.pos0 + q0 + qn - 1u;
    const uint j_min = (!INK_FULL && (first_pos + 1u > p.window)) ? (first_pos + 1u - p.window) : 0u;
    const uint j_end = last_pos + 1u;

    for (uint t0 = j_min; t0 < j_end; ) {
        const uint phys0 = INK_FULL ? t0 : (t0 % p.cap);
        const uint contig = INK_FULL ? (j_end - t0) : min(j_end - t0, p.cap - phys0);
        const uint used = min(INK_BLK, contig);
        const uint tiles = used >> 3;
        const uint odd = used & 7u;
        const uint odd_at = tiles * 8u;

        // 1. Q * K^T: simdgroup sg scores tile sg (8 KV tokens)
        if (sg < tiles) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            device const half *kt_ptr = k + ulong(phys0 + sg * 8u) * INK_D;
            for (uint d = 0u; d < INK_D; d += 8u) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, kt_ptr + d, INK_D, ulong2(0), true);
                simdgroup_float8x8 qt;
                simdgroup_load(qt, q_tg + d, INK_D);
                simdgroup_multiply_accumulate(acc, qt, kt, acc);
            }
            simdgroup_store(acc, s + sg * 8u, INK_BLK);
        }
        if (odd > 0u) {
            const float4 qv = ((threadgroup const float4 *)(q_tg + sg * INK_D))[lane];
            for (uint t = 0u; t < odd; t++) {
                const float4 kv = float4(k4[ulong(phys0 + odd_at + t) * 32u + lane]);
                const float dp = simd_sum(dot(qv, kv));
                if (lane == 0u) s[sg * INK_BLK + odd_at + t] = dp;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Relative bias + causal/window mask + online softmax (sg owns query row sg)
        const uint q_pos = p.pos0 + q0 + sg;
        const uint row_min_tok = (!INK_FULL && (q_pos + 1u > p.window)) ? (q_pos + 1u - p.window) : 0u;
        const uint tok0 = t0 + lane;
        const uint tok1 = t0 + lane + 32u;
        const bool v0 = (sg < qn) && (lane < used) && (tok0 >= row_min_tok) && (tok0 <= q_pos);
        const bool v1 = (sg < qn) && (lane + 32u < used) && (tok1 >= row_min_tok) && (tok1 <= q_pos);
        const bool tile_has_bias = (first_pos < t0 + used + p.rel_extent);

        float sc0 = -FLT_MAX;
        if (v0) {
            sc0 = s[sg * INK_BLK + lane] * p.scale;
            if (tile_has_bias) {
                const uint d0 = q_pos - tok0;
                if (d0 < p.rel_extent) {
                    device const float4 *rb0 = rel_bias4 + ulong(d0) * 4u;
                    sc0 += dot(r0, rb0[0]) + dot(r1, rb0[1]) + dot(r2, rb0[2]) + dot(r3, rb0[3]);
                }
            }
        }
        float sc1 = -FLT_MAX;
        if (v1) {
            sc1 = s[sg * INK_BLK + lane + 32u] * p.scale;
            if (tile_has_bias) {
                const uint d1 = q_pos - tok1;
                if (d1 < p.rel_extent) {
                    device const float4 *rb1 = rel_bias4 + ulong(d1) * 4u;
                    sc1 += dot(r0, rb1[0]) + dot(r1, rb1[1]) + dot(r2, rb1[2]) + dot(r3, rb1[3]);
                }
            }
        }

        const float blk_max = simd_max(max(sc0, sc1));
        const float old_m = m_run;
        const float new_m = max(old_m, blk_max);
        const float f = precise::exp(old_m - new_m);
        const float w0 = v0 ? precise::exp(sc0 - new_m) : 0.0f;
        const float w1 = v1 ? precise::exp(sc1 - new_m) : 0.0f;
        const float wsum = simd_sum(w0 + w1);
        m_run = new_m;
        z_run = z_run * f + wsum;
        s[sg * INK_BLK + lane] = w0;
        s[sg * INK_BLK + lane + 32u] = w1;
        if (lane == 0u) rescale_diag[sg * 8u + sg] = f;

        // Stage odd V rows into kv_odd concurrently before barrier (1 half4 per thread)
        if (odd > 0u) {
            const uint row_v = tid >> 5;
            const uint col4 = tid & 31u;
            ((threadgroup half4 *)kv_odd)[tid] = (row_v < odd)
                ? v4[ulong(phys0 + odd_at + row_v) * 32u + col4]
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale output and multiply W * V (simdgroup sg owns 16 output columns)
        if (t0 > j_min) {
            simdgroup_float8x8 fmat;
            simdgroup_load(fmat, rescale_diag, 8u);
            simdgroup_multiply(o[0], fmat, o[0]);
            simdgroup_multiply(o[1], fmat, o[1]);
        }
        for (uint t = 0u; t < tiles; t++) {
            simdgroup_float8x8 w;
            simdgroup_load(w, s + t * 8u, INK_BLK);
            device const half *vt_ptr = v + ulong(phys0 + t * 8u) * INK_D + sg * 16u;
            simdgroup_half8x8 vt0, vt1;
            simdgroup_load(vt0, vt_ptr, INK_D);
            simdgroup_multiply_accumulate(o[0], w, vt0, o[0]);
            simdgroup_load(vt1, vt_ptr + 8u, INK_D);
            simdgroup_multiply_accumulate(o[1], w, vt1, o[1]);
        }
        if (odd > 0u) {
            simdgroup_float8x8 w_odd;
            simdgroup_load(w_odd, s + odd_at, INK_BLK);
            simdgroup_half8x8 vt0, vt1;
            simdgroup_load(vt0, kv_odd + sg * 16u, INK_D);
            simdgroup_multiply_accumulate(o[0], w_odd, vt0, o[0]);
            simdgroup_load(vt1, kv_odd + sg * 16u + 8u, INK_D);
            simdgroup_multiply_accumulate(o[1], w_odd, vt1, o[1]);
        }

        t0 += used;
        if (t0 < j_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Store o into q_tg, normalize by 1/z_run, fuse sigmoid(gate), write out
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) rescale_diag[sg * 8u + sg] = (z_run > 0.0f) ? (1.0f / z_run) : 0.0f;
    simdgroup_store(o[0], q_tg + sg * 16u, INK_D);
    simdgroup_store(o[1], q_tg + sg * 16u + 8u, INK_D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < qn * INK_D; i += 256u) {
        const uint qi = i / INK_D;
        const uint d = i % INK_D;
        const ulong h_abs = ulong(q0 + qi) * p.heads + h;
        const float gv = gate[h_abs * INK_D + d];
        const float sig = 1.0f / (1.0f + precise::exp(-gv));
        out[h_abs * INK_D + d] = q_tg[i] * rescale_diag[qi * 8u + qi] * sig;
    }
}

template [[host_name("ink_attn_prefill_win")]]
kernel void ink_attn_prefill<false>(
    device const float *, device const float *, device const float4 *,
    device const half *, device const half *, device const float *, device const float *,
    device float *, constant InkAttnPrefillParams &, uint2, uint, uint, uint);
template [[host_name("ink_attn_prefill_full")]]
kernel void ink_attn_prefill<true>(
    device const float *, device const float *, device const float4 *,
    device const half *, device const half *, device const float *, device const float *,
    device float *, constant InkAttnPrefillParams &, uint2, uint, uint, uint);

// ---------- Small-batch (rows = 2..8): GQA-shared split-KV (r=2..3) & fused-QR MMA-8 (r=4..8) ----------

struct InkAttnSbParams {
    uint rows;
    uint heads;
    uint kv_heads;
    uint cap;
    uint pos0;
    uint window;
    uint rel_extent;
    uint n_parts;
    uint log_scale_floor;
    float scale;
    float qk_clip;
    float rel_clip_thresh;
    float log_scale_alpha;
};

struct InkAttnMergeSbParams {
    uint rows;
    uint heads;
    uint n_parts;
};

static inline void ink_online_update(
    float sa, InkHalf8 va,
    thread float4 &acc0, thread float4 &acc1, thread float &m, thread float &z)
{
    if (sa > m) {
        const float f = (z > 0.0f) ? exp2(m - sa) : 0.0f;
        z *= f;
        acc0 *= f;
        acc1 *= f;
        m = sa;
    }
    const float wa = exp2(sa - m);
    z += wa;
    acc0 = fma(wa, float4(va.lo), acc0);
    acc1 = fma(wa, float4(va.hi), acc1);
}

static inline void ink_hw_merge_store(
    float4 acc0, float4 acc1, float m, float z,
    uint sub, uint d8, ulong part_row,
    device float4 *part_o, device float2 *part_ms)
{
    constexpr float INK_LN2 = 0.6931471805599453f;
    const float m_other = simd_shuffle_xor(m, 16);
    const float z_other = simd_shuffle_xor(z, 16);
    const float top = max(m, m_other);
    const float f0 = (z > 0.0f) ? exp2(m - top) : 0.0f;
    const float f1 = (z_other > 0.0f) ? exp2(m_other - top) : 0.0f;
    {
        const float4 a0_other = simd_shuffle_xor(acc0, 16);
        if (sub == 0u) part_o[part_row * 32u + d8 * 2u] = acc0 * f0 + a0_other * f1;
    }
    {
        const float4 a1_other = simd_shuffle_xor(acc1, 16);
        if (sub == 0u) {
            part_o[part_row * 32u + d8 * 2u + 1u] = acc1 * f0 + a1_other * f1;
            if (d8 == 0u) {
                const float z_tot = z * f0 + z_other * f1;
                part_ms[part_row] = (z_tot > 0.0f) ? float2(top * INK_LN2, z_tot) : float2(-FLT_MAX, 0.0f);
            }
        }
    }
}

// GQA-shared split-KV streaming attention for rows = 2..3 (head_dim = 128, rel_dim = 16).
// All query heads sharing KV head g and all row-pairs share K/V in L1 cache with 128-bit InkHalf8 loads,
// fused Q/R clip+tau, and split-KV parallelism across n_parts (merged by ink_attn_merge_sb).
// Grid: (kv_heads * n_hgroups, 1, n_parts). Threads: (max_h * n_pairs * 32, 1, 1).
template <bool INK_FULL>
kernel void ink_attn_sb(
    device const float4 *q [[buffer(0)]],
    device const float4 *q_clip [[buffer(1)]],
    device const float *r [[buffer(2)]],
    device const float *rel_clip [[buffer(3)]],
    device const float *rel_bias [[buffer(4)]],
    device const InkHalf8 *k_cache [[buffer(5)]],
    device const InkHalf8 *v_cache [[buffer(6)]],
    device float4 *part_o [[buffer(7)]],
    device float2 *part_ms [[buffer(8)]],
    constant InkAttnSbParams &p [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint INK_D8 = 16u;
    constexpr float INK_LOG2E = 1.4426950408889634f;

    const uint R = p.heads / p.kv_heads;
    const uint n_pairs = (p.rows + 1u) >> 1;
    const uint max_h = min(R, 16u / n_pairs);
    const uint n_hgroups = (R + max_h - 1u) / max_h;
    const uint g = tg.x / n_hgroups;
    const uint hg = tg.x % n_hgroups;
    const uint part = tg.z;
    const uint sg_h = sg / n_pairs;
    const uint sg_p = sg % n_pairs;
    const uint h_rel = hg * max_h + sg_h;
    if (g >= p.kv_heads || part >= p.n_parts || h_rel >= R || sg_p >= n_pairs) return;

    const uint h = g * R + h_rel;
    const uint rA = sg_p * 2u;
    const uint rB = rA + 1u;
    const bool hasB = (rB < p.rows);

    const uint first_pos = p.pos0;
    const uint last_pos = p.pos0 + p.rows - 1u;
    const uint j_min = (!INK_FULL && (first_pos + 1u > p.window)) ? (first_pos + 1u - p.window) : 0u;
    const uint j_end = last_pos + 1u;
    const uint total_cells = j_end - j_min;
    const uint chunk = (total_cells + p.n_parts - 1u) / p.n_parts;
    const uint c_start = j_min + part * chunk;
    const uint c_end = min(j_end, c_start + chunk);

    const uint posA = p.pos0 + rA;
    const uint minA = (!INK_FULL && (posA + 1u > p.window)) ? (posA + 1u - p.window) : 0u;
    const uint posB = hasB ? (p.pos0 + rB) : posA;
    const uint minB = hasB ? ((!INK_FULL && (posB + 1u > p.window)) ? (posB + 1u - p.window) : 0u) : minA;

    const ulong part_rowA = (ulong(rA) * p.n_parts + part) * p.heads + h;
    const ulong part_rowB = (ulong(rB) * p.n_parts + part) * p.heads + h;

    if (c_start >= c_end || c_start > posB || c_end <= minA) {
        part_o[part_rowA * 32u + lane] = float4(0.0f);
        if (lane == 0u) part_ms[part_rowA] = float2(-FLT_MAX, 0.0f);
        if (hasB) {
            part_o[part_rowB * 32u + lane] = float4(0.0f);
            if (lane == 0u) part_ms[part_rowB] = float2(-FLT_MAX, 0.0f);
        }
        return;
    }

    const uint sub = lane >> 4;
    const uint d8 = lane & 15u;

    const float tauA = ink_tau(posA, INK_FULL ? 1u : 0u, p.log_scale_floor, p.log_scale_alpha);
    const ulong qc_base = ulong(h) * 32u + d8 * 2u;
    const float4 qc0 = q_clip[qc_base];
    const float4 qc1 = q_clip[qc_base + 1u];

    const ulong qA_base = (ulong(rA) * p.heads + h) * 32u + d8 * 2u;
    const float4 qAv0 = q[qA_base] * qc0;
    const float4 qAv1 = q[qA_base + 1u] * qc1;
    const float qAn = sqrt(ink_hsum16(dot(qAv0, qAv0) + dot(qAv1, qAv1)));
    const float qAsc = ((qAn > p.qk_clip) ? (p.qk_clip / qAn) : 1.0f) * tauA * (p.scale * INK_LOG2E);
    const float4 qA0 = qAv0 * qAsc;
    const float4 qA1 = qAv1 * qAsc;

    const float rc = rel_clip[ulong(h) * 16u + d8];
    const float rAv = r[(ulong(rA) * p.heads + h) * 16u + d8] * rc;
    const float rAn = sqrt(ink_hsum16(rAv * rAv));
    const float rA_reg = rAv * (((rAn > p.rel_clip_thresh) ? (p.rel_clip_thresh / rAn) : 1.0f) * tauA * INK_LOG2E);

    float4 qB0 = float4(0.0f), qB1 = float4(0.0f);
    float rB_reg = 0.0f;
    if (hasB) {
        const float tauB = ink_tau(posB, INK_FULL ? 1u : 0u, p.log_scale_floor, p.log_scale_alpha);
        const ulong qB_base = (ulong(rB) * p.heads + h) * 32u + d8 * 2u;
        const float4 qBv0 = q[qB_base] * qc0;
        const float4 qBv1 = q[qB_base + 1u] * qc1;
        const float qBn = sqrt(ink_hsum16(dot(qBv0, qBv0) + dot(qBv1, qBv1)));
        const float qBsc = ((qBn > p.qk_clip) ? (p.qk_clip / qBn) : 1.0f) * tauB * (p.scale * INK_LOG2E);
        qB0 = qBv0 * qBsc;
        qB1 = qBv1 * qBsc;

        const float rBv = r[(ulong(rB) * p.heads + h) * 16u + d8] * rc;
        const float rBn = sqrt(ink_hsum16(rBv * rBv));
        rB_reg = rBv * (((rBn > p.rel_clip_thresh) ? (p.rel_clip_thresh / rBn) : 1.0f) * tauB * INK_LOG2E);
    }

    device const InkHalf8 *k8 = k_cache + ulong(g) * p.cap * INK_D8;
    device const InkHalf8 *v8 = v_cache + ulong(g) * p.cap * INK_D8;

    float4 accA0 = float4(0.0f), accA1 = float4(0.0f);
    float mA = -FLT_MAX, zA = 0.0f;
    float4 accB0 = float4(0.0f), accB1 = float4(0.0f);
    float mB = -FLT_MAX, zB = 0.0f;

    const uint int_start = clamp(minB, c_start, c_end);
    const uint int_end   = clamp(posA + 1u, int_start, c_end);

    const uint lb_s = max(c_start, minA);
    const uint lb_e = min(int_start, posA + 1u);
    for (uint j = lb_s; j < lb_e; j++) {
        const uint phys = INK_FULL ? j : (j % p.cap);
        const InkHalf8 ka = k8[phys * INK_D8 + d8];
        const uint da = posA - j;
        float pa = dot(qA0, float4(ka.lo)) + dot(qA1, float4(ka.hi));
        if (da < p.rel_extent) pa = fma(rA_reg, rel_bias[da * 16u + d8], pa);
        const float sa = ink_hsum16(pa);
        const InkHalf8 va = v8[phys * INK_D8 + d8];
        if (sub == 0u) ink_online_update(sa, va, accA0, accA1, mA, zA);
    }

    if (int_start < int_end) {
        const uint near_start = (posA + 1u > p.rel_extent) ? (posA + 1u - p.rel_extent) : 0u;
        const uint split = clamp(near_start, int_start, int_end);

        if (int_start < split) {
            uint cur = int_start;
            while (cur < split) {
                const uint phys0 = INK_FULL ? cur : (cur % p.cap);
                const uint seg_len = INK_FULL ? (split - cur) : min(split - cur, p.cap - phys0);
                uint off = phys0 * INK_D8 + lane;
                uint i = 0u;
                for (; i + 1u < seg_len; i += 2u) {
                    const InkHalf8 ka = k8[off];
                    const float4 klo = float4(ka.lo), khi = float4(ka.hi);
                    const float saA = ink_hsum16(dot(qA0, klo) + dot(qA1, khi));
                    const float saB = hasB ? ink_hsum16(dot(qB0, klo) + dot(qB1, khi)) : 0.0f;
                    const InkHalf8 va = v8[off];
                    ink_online_update(saA, va, accA0, accA1, mA, zA);
                    if (hasB) ink_online_update(saB, va, accB0, accB1, mB, zB);
                    off += 32u;
                }
                if (i < seg_len) {
                    const uint off1 = (phys0 + i) * INK_D8 + d8;
                    const InkHalf8 ka = k8[off1];
                    const float4 klo = float4(ka.lo), khi = float4(ka.hi);
                    const float saA = ink_hsum16(dot(qA0, klo) + dot(qA1, khi));
                    const float saB = hasB ? ink_hsum16(dot(qB0, klo) + dot(qB1, khi)) : 0.0f;
                    const InkHalf8 va = v8[off1];
                    if (sub == 0u) {
                        ink_online_update(saA, va, accA0, accA1, mA, zA);
                        if (hasB) ink_online_update(saB, va, accB0, accB1, mB, zB);
                    }
                }
                cur += seg_len;
            }
        }

        if (split < int_end) {
            uint cur = split;
            while (cur < int_end) {
                const uint phys0 = INK_FULL ? cur : (cur % p.cap);
                const uint seg_len = INK_FULL ? (int_end - cur) : min(int_end - cur, p.cap - phys0);
                uint off = phys0 * INK_D8 + lane;
                uint dA = posA - cur;
                uint i = 0u;
                for (; i + 1u < seg_len; i += 2u) {
                    const InkHalf8 ka = k8[off];
                    const float4 klo = float4(ka.lo), khi = float4(ka.hi);
                    const uint da = dA - sub;
                    const float paA = fma(rA_reg, rel_bias[da * 16u + d8], dot(qA0, klo) + dot(qA1, khi));
                    const float saA = ink_hsum16(paA);
                    float saB = 0.0f;
                    if (hasB) {
                        const uint db = da + 1u;
                        float paB = dot(qB0, klo) + dot(qB1, khi);
                        if (db < p.rel_extent) paB = fma(rB_reg, rel_bias[db * 16u + d8], paB);
                        saB = ink_hsum16(paB);
                    }
                    const InkHalf8 va = v8[off];
                    ink_online_update(saA, va, accA0, accA1, mA, zA);
                    if (hasB) ink_online_update(saB, va, accB0, accB1, mB, zB);
                    off += 32u;
                    dA -= 2u;
                }
                if (i < seg_len) {
                    const uint off1 = (phys0 + i) * INK_D8 + d8;
                    const InkHalf8 ka = k8[off1];
                    const float4 klo = float4(ka.lo), khi = float4(ka.hi);
                    const float paA = fma(rA_reg, rel_bias[dA * 16u + d8], dot(qA0, klo) + dot(qA1, khi));
                    const float saA = ink_hsum16(paA);
                    float saB = 0.0f;
                    if (hasB) {
                        const uint db = dA + 1u;
                        float paB = dot(qB0, klo) + dot(qB1, khi);
                        if (db < p.rel_extent) paB = fma(rB_reg, rel_bias[db * 16u + d8], paB);
                        saB = ink_hsum16(paB);
                    }
                    const InkHalf8 va = v8[off1];
                    if (sub == 0u) {
                        ink_online_update(saA, va, accA0, accA1, mA, zA);
                        if (hasB) ink_online_update(saB, va, accB0, accB1, mB, zB);
                    }
                }
                cur += seg_len;
            }
        }
    }

    if (hasB) {
        const uint rb_s = max(int_end, minB);
        const uint rb_e = min(c_end, posB + 1u);
        for (uint j = rb_s; j < rb_e; j++) {
            const uint phys = INK_FULL ? j : (j % p.cap);
            const InkHalf8 ka = k8[phys * INK_D8 + d8];
            const uint db = posB - j;
            float paB = dot(qB0, float4(ka.lo)) + dot(qB1, float4(ka.hi));
            if (db < p.rel_extent) paB = fma(rB_reg, rel_bias[db * 16u + d8], paB);
            const float saB = ink_hsum16(paB);
            const InkHalf8 va = v8[phys * INK_D8 + d8];
            if (sub == 0u) ink_online_update(saB, va, accB0, accB1, mB, zB);
        }
    }

    ink_hw_merge_store(accA0, accA1, mA, zA, sub, d8, part_rowA, part_o, part_ms);
    if (hasB) {
        ink_hw_merge_store(accB0, accB1, mB, zB, sub, d8, part_rowB, part_o, part_ms);
    }
}

template [[host_name("ink_attn_sb_win")]]
kernel void ink_attn_sb<false>(
    device const float4 *, device const float4 *, device const float *, device const float *,
    device const float *, device const InkHalf8 *, device const InkHalf8 *,
    device float4 *, device float2 *, constant InkAttnSbParams &, uint3, uint, uint);
template [[host_name("ink_attn_sb_full")]]
kernel void ink_attn_sb<true>(
    device const float4 *, device const float4 *, device const float *, device const float *,
    device const float *, device const InkHalf8 *, device const InkHalf8 *,
    device float4 *, device float2 *, constant InkAttnSbParams &, uint3, uint, uint);

// Fused Q/R clip+tau + MMA-8 attention for rows = 4..8 (single dispatch, skips prep_qr & merge).
// Grid: (heads, 1, 1). Threads: (256, 1, 1) (8 simdgroups).
template <bool INK_FULL>
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_attn_sb_mma(
    device const float4 *q [[buffer(0)]],
    device const float4 *q_clip [[buffer(1)]],
    device const float4 *r [[buffer(2)]],
    device const float4 *rel_clip [[buffer(3)]],
    device const float4 *rel_bias4 [[buffer(4)]],
    device const half *k_cache [[buffer(5)]],
    device const half *v_cache [[buffer(6)]],
    device const float *sink [[buffer(7)]],
    device const float *gate [[buffer(8)]],
    device float *out [[buffer(9)]],
    constant InkAttnSbParams &p [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint INK_D = 128u;
    constexpr uint INK_QB = 8u;
    constexpr uint INK_BLK = 64u;

    const uint h = tg;
    if (h >= p.heads) return;

    const uint qn = p.rows;
    const uint g = h / (p.heads / p.kv_heads);

    threadgroup float q_tg[INK_QB * INK_D];
    threadgroup float r_tg[INK_QB * 16u];
    threadgroup float s[INK_QB * INK_BLK];
    threadgroup float rescale_diag[64u];
    threadgroup half kv_odd[8u * INK_D];

    if (tid < 64u) rescale_diag[tid] = 0.0f;

    if (sg < qn) {
        const float tau = ink_tau(p.pos0 + sg, INK_FULL ? 1u : 0u, p.log_scale_floor, p.log_scale_alpha);
        const ulong q_off = (ulong(sg) * p.heads + h) * 32u + lane;
        const float4 qv = q[q_off] * q_clip[ulong(h) * 32u + lane];
        const float qnrm = sqrt(simd_sum(dot(qv, qv)));
        const float qsc = ((qnrm > p.qk_clip) ? (p.qk_clip / qnrm) : 1.0f) * tau;
        ((threadgroup float4 *)q_tg)[sg * 32u + lane] = qv * qsc;

        float4 rv = float4(0.0f);
        if (lane < 4u) {
            const ulong r_off = (ulong(sg) * p.heads + h) * 4u + lane;
            rv = r[r_off] * rel_clip[ulong(h) * 4u + lane];
        }
        const float rnrm = sqrt(simd_sum(dot(rv, rv)));
        if (lane < 4u) {
            const float rsc = ((rnrm > p.rel_clip_thresh) ? (p.rel_clip_thresh / rnrm) : 1.0f) * tau;
            ((threadgroup float4 *)r_tg)[sg * 4u + lane] = rv * rsc;
        }
    } else {
        ((threadgroup float4 *)q_tg)[sg * 32u + lane] = float4(0.0f);
        if (lane < 4u) ((threadgroup float4 *)r_tg)[sg * 4u + lane] = float4(0.0f);
    }

    simdgroup_float8x8 o[2];
    o[0] = simdgroup_float8x8(0.0f);
    o[1] = simdgroup_float8x8(0.0f);
    float m_run = (sg < qn) ? sink[ulong(sg) * p.heads + h] : 0.0f;
    float z_run = 1.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const float4 *r_tg4 = (threadgroup const float4 *)(r_tg + sg * 16u);
    const float4 r0 = r_tg4[0];
    const float4 r1 = r_tg4[1];
    const float4 r2 = r_tg4[2];
    const float4 r3 = r_tg4[3];

    device const half *k = k_cache + ulong(g) * p.cap * INK_D;
    device const half *v = v_cache + ulong(g) * p.cap * INK_D;
    device const half4 *k4 = (device const half4 *)k;
    device const half4 *v4 = (device const half4 *)v;

    const uint first_pos = p.pos0;
    const uint last_pos = p.pos0 + qn - 1u;
    const uint j_min = (!INK_FULL && (first_pos + 1u > p.window)) ? (first_pos + 1u - p.window) : 0u;
    const uint j_end = last_pos + 1u;

    for (uint t0 = j_min; t0 < j_end; ) {
        const uint phys0 = INK_FULL ? t0 : (t0 % p.cap);
        const uint contig = INK_FULL ? (j_end - t0) : min(j_end - t0, p.cap - phys0);
        const uint used = min(INK_BLK, contig);
        const uint tiles = used >> 3;
        const uint odd = used & 7u;
        const uint odd_at = tiles * 8u;

        if (sg < tiles) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            device const half *kt_ptr = k + ulong(phys0 + sg * 8u) * INK_D;
            for (uint d = 0u; d < INK_D; d += 8u) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, kt_ptr + d, INK_D, ulong2(0), true);
                simdgroup_float8x8 qt;
                simdgroup_load(qt, q_tg + d, INK_D);
                simdgroup_multiply_accumulate(acc, qt, kt, acc);
            }
            simdgroup_store(acc, s + sg * 8u, INK_BLK);
        }
        if (odd > 0u) {
            const float4 qv = ((threadgroup const float4 *)(q_tg + sg * INK_D))[lane];
            for (uint t = 0u; t < odd; t++) {
                const float4 kv = float4(k4[ulong(phys0 + odd_at + t) * 32u + lane]);
                const float dp = simd_sum(dot(qv, kv));
                if (lane == 0u) s[sg * INK_BLK + odd_at + t] = dp;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint q_pos = p.pos0 + sg;
        const uint row_min_tok = (!INK_FULL && (q_pos + 1u > p.window)) ? (q_pos + 1u - p.window) : 0u;
        const uint tok0 = t0 + lane;
        const uint tok1 = t0 + lane + 32u;
        const bool v0 = (sg < qn) && (lane < used) && (tok0 >= row_min_tok) && (tok0 <= q_pos);
        const bool v1 = (sg < qn) && (lane + 32u < used) && (tok1 >= row_min_tok) && (tok1 <= q_pos);
        const bool tile_has_bias = (first_pos < t0 + used + p.rel_extent);

        float sc0 = -FLT_MAX;
        if (v0) {
            sc0 = s[sg * INK_BLK + lane] * p.scale;
            if (tile_has_bias) {
                const uint d0 = q_pos - tok0;
                if (d0 < p.rel_extent) {
                    device const float4 *rb0 = rel_bias4 + ulong(d0) * 4u;
                    sc0 += dot(r0, rb0[0]) + dot(r1, rb0[1]) + dot(r2, rb0[2]) + dot(r3, rb0[3]);
                }
            }
        }
        float sc1 = -FLT_MAX;
        if (v1) {
            sc1 = s[sg * INK_BLK + lane + 32u] * p.scale;
            if (tile_has_bias) {
                const uint d1 = q_pos - tok1;
                if (d1 < p.rel_extent) {
                    device const float4 *rb1 = rel_bias4 + ulong(d1) * 4u;
                    sc1 += dot(r0, rb1[0]) + dot(r1, rb1[1]) + dot(r2, rb1[2]) + dot(r3, rb1[3]);
                }
            }
        }

        const float blk_max = simd_max(max(sc0, sc1));
        const float old_m = m_run;
        const float new_m = max(old_m, blk_max);
        const float f = precise::exp(old_m - new_m);
        const float w0 = v0 ? precise::exp(sc0 - new_m) : 0.0f;
        const float w1 = v1 ? precise::exp(sc1 - new_m) : 0.0f;
        m_run = new_m;
        z_run = z_run * f + simd_sum(w0 + w1);
        s[sg * INK_BLK + lane] = w0;
        s[sg * INK_BLK + lane + 32u] = w1;
        if (lane == 0u) rescale_diag[sg * 8u + sg] = f;

        if (odd > 0u) {
            const uint row_v = tid >> 5;
            const uint col4 = tid & 31u;
            ((threadgroup half4 *)kv_odd)[tid] = (row_v < odd)
                ? v4[ulong(phys0 + odd_at + row_v) * 32u + col4]
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t0 > j_min) {
            simdgroup_float8x8 fmat;
            simdgroup_load(fmat, rescale_diag, 8u);
            simdgroup_multiply(o[0], fmat, o[0]);
            simdgroup_multiply(o[1], fmat, o[1]);
        }
        for (uint t = 0u; t < tiles; t++) {
            simdgroup_float8x8 w;
            simdgroup_load(w, s + t * 8u, INK_BLK);
            device const half *vt_ptr = v + ulong(phys0 + t * 8u) * INK_D + sg * 16u;
            simdgroup_half8x8 vt0, vt1;
            simdgroup_load(vt0, vt_ptr, INK_D);
            simdgroup_multiply_accumulate(o[0], w, vt0, o[0]);
            simdgroup_load(vt1, vt_ptr + 8u, INK_D);
            simdgroup_multiply_accumulate(o[1], w, vt1, o[1]);
        }
        if (odd > 0u) {
            simdgroup_float8x8 w_odd;
            simdgroup_load(w_odd, s + odd_at, INK_BLK);
            simdgroup_half8x8 vt0, vt1;
            simdgroup_load(vt0, kv_odd + sg * 16u, INK_D);
            simdgroup_multiply_accumulate(o[0], w_odd, vt0, o[0]);
            simdgroup_load(vt1, kv_odd + sg * 16u + 8u, INK_D);
            simdgroup_multiply_accumulate(o[1], w_odd, vt1, o[1]);
        }

        t0 += used;
        if (t0 < j_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) rescale_diag[sg * 8u + sg] = (z_run > 0.0f) ? (1.0f / z_run) : 0.0f;
    simdgroup_store(o[0], q_tg + sg * 16u, INK_D);
    simdgroup_store(o[1], q_tg + sg * 16u + 8u, INK_D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < qn * INK_D; i += 256u) {
        const uint qi = i / INK_D;
        const uint d = i % INK_D;
        const ulong h_abs = ulong(qi) * p.heads + h;
        const float gv = gate[h_abs * INK_D + d];
        const float sig = 1.0f / (1.0f + precise::exp(-gv));
        out[h_abs * INK_D + d] = q_tg[i] * rescale_diag[qi * 8u + qi] * sig;
    }
}

template [[host_name("ink_attn_sb_mma_win")]]
kernel void ink_attn_sb_mma<false>(
    device const float4 *, device const float4 *, device const float4 *, device const float4 *,
    device const float4 *, device const half *, device const half *,
    device const float *, device const float *, device float *,
    constant InkAttnSbParams &, uint, uint, uint, uint);
template [[host_name("ink_attn_sb_mma_full")]]
kernel void ink_attn_sb_mma<true>(
    device const float4 *, device const float4 *, device const float4 *, device const float4 *,
    device const float4 *, device const half *, device const half *,
    device const float *, device const float *, device float *,
    constant InkAttnSbParams &, uint, uint, uint, uint);

// Multi-row merge of split-KV partial outputs for 2..8 rows, applying sink logit and fused sigmoid(gate).
// Grid: (ceil(heads / 4), rows, 1). Threads: (128, 1, 1) (4 simdgroups, 1 head per simdgroup).
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_attn_merge_sb(
    device const float4 *part_o [[buffer(0)]],
    device const float2 *part_ms [[buffer(1)]],
    device const float *sink [[buffer(2)]],
    device const float4 *gate [[buffer(3)]],
    device float4 *out [[buffer(4)]],
    constant InkAttnMergeSbParams &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint INK_D4 = 32u;
    const uint h = tg.x * 4u + sg;
    const uint row = tg.y;
    if (h >= p.heads || row >= p.rows) return;

    const ulong rh = ulong(row) * p.heads + h;
    const ulong base_row_part = ulong(row) * p.n_parts;
    const float sink_val = sink[rh];
    float top = sink_val;
    for (uint i = 0u; i < p.n_parts; i++) {
        const float2 mz = part_ms[(base_row_part + i) * p.heads + h];
        if (mz.y > 0.0f) top = max(top, mz.x);
    }

    float4 o = float4(0.0f);
    float z = precise::exp(sink_val - top);
    for (uint i = 0u; i < p.n_parts; i++) {
        const ulong pr = (base_row_part + i) * p.heads + h;
        const float2 mz = part_ms[pr];
        if (mz.y > 0.0f) {
            const float f = precise::exp(mz.x - top);
            o += f * part_o[pr * INK_D4 + lane];
            z += f * mz.y;
        }
    }

    const float4 att = (z > 0.0f) ? (o / z) : float4(0.0f);
    const float4 gv = gate[rh * INK_D4 + lane];
    const float4 sig = 1.0f / (1.0f + precise::exp(-gv));
    out[rh * INK_D4 + lane] = att * sig;
}
