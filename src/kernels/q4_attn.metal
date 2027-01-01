// Qwen4 kernels: q4_attn
// Ported formulas from llama.cpp (llama.cpp/src/models/qwen4exp.cpp, llama.cpp/kernels/rope.metal, llama.cpp/kernels/fa_aux.metal).

struct Q4NormRopeParams {
    uint rows;
    uint heads;
    uint dim;
    uint in_head_stride;
    uint rope_dim;
    uint pos0;
    float eps;
};

struct Q4PrepKvParams {
    uint rows;
    uint kv_heads;
    uint head_dim;
    uint cap;
    uint rope_dim;
    uint pos0;
    float eps;
};

struct Q4IdxStoreParams {
    uint rows;
    uint index_dim;
    uint pos0;
};

struct Q4IdxPoolParams {
    uint b_start;
    uint b_end;
    uint index_dim;
    uint rope_dim;
    float eps;
};

static inline float2 q4_rot_pair(float a, float b, float f, uint pos) {
    float theta = float(pos) * f;
    float c = precise::cos(theta);
    float s = precise::sin(theta);
    return float2(a * c - b * s, a * s + b * c);
}

static inline float q4_tg_sum(float val, threadgroup float *part, uint nt, uint sg, uint lane) {
    float s = simd_sum(val);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = lane < (nt + 31u) / 32u ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return part[0];
}

// RMSNorm + partial split RoPE for Q (from q_full with stride 2*head_dim) or index_q (stride index_dim).
// Grid: (heads, rows, 1). Threads: min(dim, 256), where dim <= 256 and rope_dim <= 256.
kernel void q4_norm_rope(
    device const float *src [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *inv_freq [[buffer(2)]],
    device float *dst [[buffer(3)]],
    constant Q4NormRopeParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 nt [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    threadgroup float rot_buf[256];

    const uint h = tg.x;
    const uint r = tg.y;
    if (h >= p.heads || r >= p.rows) return;

    const ulong src_base = (ulong(r) * p.heads + h) * p.in_head_stride;
    const ulong dst_base = (ulong(r) * p.heads + h) * p.dim;

    float sq = 0.0f;
    float x_reg = 0.0f;
    if (tid < p.dim) {
        x_reg = src[src_base + tid];
        sq = x_reg * x_reg;
    }
    const float sum = q4_tg_sum(sq, part, nt.x, sg, lane);
    const float inv = rsqrt(sum / float(p.dim) + p.eps);

    if (tid < p.dim) {
        const float y = x_reg * inv * w[tid];
        if (tid < p.rope_dim) {
            rot_buf[tid] = y;
        } else {
            dst[dst_base + tid] = y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_r = p.rope_dim / 2u;
    if (tid < half_r) {
        const float2 rot = q4_rot_pair(rot_buf[tid], rot_buf[tid + half_r], inv_freq[tid], p.pos0 + r);
        dst[dst_base + tid] = rot.x;
        dst[dst_base + tid + half_r] = rot.y;
    }
}

// K RMSNorm + partial split RoPE + store K and V into f16 cache [kv_heads][cap][head_dim].
// Grid: (kv_heads, rows, 1). Threads: head_dim (256).
kernel void q4_prep_kv(
    device const float *k [[buffer(0)]],
    device const float *v [[buffer(1)]],
    device const float *k_norm [[buffer(2)]],
    device const float *inv_freq [[buffer(3)]],
    device half *k_cache [[buffer(4)]],
    device half *v_cache [[buffer(5)]],
    constant Q4PrepKvParams &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 nt [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    threadgroup float rot_buf[256];

    const uint g = tg.x;
    const uint r = tg.y;
    if (g >= p.kv_heads || r >= p.rows) return;

    const ulong src_base = (ulong(r) * p.kv_heads + g) * p.head_dim;
    const uint pos = p.pos0 + r;
    const ulong dst_base = (ulong(g) * p.cap + pos) * p.head_dim;

    float sq = 0.0f;
    float k_reg = 0.0f;
    if (tid < p.head_dim) {
        k_reg = k[src_base + tid];
        sq = k_reg * k_reg;
        v_cache[dst_base + tid] = half(v[src_base + tid]);
    }
    const float sum = q4_tg_sum(sq, part, nt.x, sg, lane);
    const float inv = rsqrt(sum / float(p.head_dim) + p.eps);

    if (tid < p.head_dim) {
        const float y = k_reg * inv * k_norm[tid];
        if (tid < p.rope_dim) {
            rot_buf[tid] = y;
        } else {
            k_cache[dst_base + tid] = half(y);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_r = p.rope_dim / 2u;
    if (tid < half_r) {
        const float2 rot = q4_rot_pair(rot_buf[tid], rot_buf[tid + half_r], inv_freq[tid], pos);
        k_cache[dst_base + tid] = half(rot.x);
        k_cache[dst_base + tid + half_r] = half(rot.y);
    }
}

// Store raw index_k [rows, index_dim] into idx_k_raw [cap, index_dim] starting at pos0.
// Grid: (ceil(index_dim/4 / 32), rows, 1). Threads: (32, 1, 1).
kernel void q4_idx_k_store(
    device const float4 *src [[buffer(0)]],
    device float4 *dst [[buffer(1)]],
    constant Q4IdxStoreParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d4 = p.index_dim / 4u;
    if (gid.x >= d4 || gid.y >= p.rows) return;
    const ulong s_off = ulong(gid.y) * d4 + gid.x;
    const ulong d_off = ulong(p.pos0 + gid.y) * d4 + gid.x;
    dst[d_off] = src[s_off];
}

// Pool blocks b in [b_start, b_end): mean of 4 raw index keys -> RMSNorm -> partial split RoPE at pos 4*b.
// Grid: (b_end - b_start, 1, 1). Threads: index_dim (128).
kernel void q4_idx_k_pool(
    device const float *idx_k_raw [[buffer(0)]],
    device const float *idx_k_norm [[buffer(1)]],
    device const float *inv_freq [[buffer(2)]],
    device float *pooled [[buffer(3)]],
    constant Q4IdxPoolParams &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    threadgroup float rot_buf[256];

    const uint b = p.b_start + tg;
    if (b >= p.b_end) return;

    const ulong base0 = ulong(b * 4u) * p.index_dim;
    float mean_val = 0.0f;
    float sq = 0.0f;
    if (tid < p.index_dim) {
        const float x0 = idx_k_raw[base0 + tid];
        const float x1 = idx_k_raw[base0 + p.index_dim + tid];
        const float x2 = idx_k_raw[base0 + 2u * p.index_dim + tid];
        const float x3 = idx_k_raw[base0 + 3u * p.index_dim + tid];
        mean_val = 0.25f * ((x0 + x1) + (x2 + x3));
        sq = mean_val * mean_val;
    }
    const float sum = q4_tg_sum(sq, part, nt, sg, lane);
    const float inv = rsqrt(sum / float(p.index_dim) + p.eps);

    const ulong dst_base = ulong(b) * p.index_dim;
    if (tid < p.index_dim) {
        const float y = mean_val * inv * idx_k_norm[tid];
        if (tid < p.rope_dim) {
            rot_buf[tid] = y;
        } else {
            pooled[dst_base + tid] = y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_r = p.rope_dim / 2u;
    if (tid < half_r) {
        const float2 rot = q4_rot_pair(rot_buf[tid], rot_buf[tid + half_r], inv_freq[tid], b * 4u);
        pooled[dst_base + tid] = rot.x;
        pooled[dst_base + tid + half_r] = rot.y;
    }
}

struct Q4NormRopeMParams {
    uint rows;
    uint heads;
    uint dim;
    uint in_head_stride;
    uint rope_dim;
    uint pos0;
    float eps;
    uint s0;
    uint s1;
    uint s2;
    uint s3;
};

struct Q4PrepKvMParams {
    uint rows;
    uint kv_heads;
    uint head_dim;
    uint cap;
    uint rope_dim;
    uint pos0;
    float eps;
    uint s0;
    uint s1;
    uint s2;
    uint s3;
};

struct Q4IdxPoolMParams {
    uint b_start;
    uint b_end;
    uint index_dim;
    uint rope_dim;
    float eps;
    uint s0;
    uint s1;
    uint s2;
    uint s3;
};

// Interleaved M-RoPE (GGML_ROPE_TYPE_IMROPE) pair -> position dimension.
static inline uint q4_mrope_pos(const device int *p4, uint pair, uint s0, uint s1, uint s2, uint s3) {
    const uint total = s0 + s1 + s2 + s3;
    if (total == 0u) return uint(p4[0]);
    const uint sector = pair % total;
    uint dim = 3u;
    if (sector % 3u == 0u && sector < 3u * s0) {
        dim = 0u;
    } else if (sector % 3u == 1u && sector < 3u * s1) {
        dim = 1u;
    } else if (sector % 3u == 2u && sector < 3u * s2) {
        dim = 2u;
    }
    return uint(p4[dim]);
}

// M-RoPE variant of q4_norm_rope: buffers 0..3 and params 4 as q4_norm_rope, plus
// buffer 5 = [rows, 4] i32 positions.
kernel void q4_norm_rope_mrope(
    device const float *src [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *inv_freq [[buffer(2)]],
    device float *dst [[buffer(3)]],
    constant Q4NormRopeMParams &p [[buffer(4)]],
    device const int *pos4 [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 nt [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    threadgroup float rot_buf[256];

    const uint h = tg.x;
    const uint r = tg.y;
    if (h >= p.heads || r >= p.rows) return;

    const ulong src_base = (ulong(r) * p.heads + h) * p.in_head_stride;
    const ulong dst_base = (ulong(r) * p.heads + h) * p.dim;

    float sq = 0.0f;
    float x_reg = 0.0f;
    if (tid < p.dim) {
        x_reg = src[src_base + tid];
        sq = x_reg * x_reg;
    }
    const float sum = q4_tg_sum(sq, part, nt.x, sg, lane);
    const float inv = rsqrt(sum / float(p.dim) + p.eps);

    if (tid < p.dim) {
        const float y = x_reg * inv * w[tid];
        if (tid < p.rope_dim) {
            rot_buf[tid] = y;
        } else {
            dst[dst_base + tid] = y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_r = p.rope_dim / 2u;
    if (tid < half_r) {
        const uint mpos = q4_mrope_pos(pos4 + ulong(r) * ulong(4), tid, p.s0, p.s1, p.s2, p.s3);
        const float2 rot = q4_rot_pair(rot_buf[tid], rot_buf[tid + half_r], inv_freq[tid], mpos);
        dst[dst_base + tid] = rot.x;
        dst[dst_base + tid + half_r] = rot.y;
    }
}

// M-RoPE variant of q4_prep_kv: extra buffer 7 = [rows, 4] i32 positions.
kernel void q4_prep_kv_mrope(
    device const float *k [[buffer(0)]],
    device const float *v [[buffer(1)]],
    device const float *k_norm [[buffer(2)]],
    device const float *inv_freq [[buffer(3)]],
    device half *k_cache [[buffer(4)]],
    device half *v_cache [[buffer(5)]],
    constant Q4PrepKvMParams &p [[buffer(6)]],
    device const int *pos4 [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 nt [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    threadgroup float rot_buf[256];

    const uint g = tg.x;
    const uint r = tg.y;
    if (g >= p.kv_heads || r >= p.rows) return;

    const ulong src_base = (ulong(r) * p.kv_heads + g) * p.head_dim;
    const uint pos = p.pos0 + r;
    const ulong dst_base = (ulong(g) * p.cap + pos) * p.head_dim;

    float sq = 0.0f;
    float k_reg = 0.0f;
    if (tid < p.head_dim) {
        k_reg = k[src_base + tid];
        sq = k_reg * k_reg;
        v_cache[dst_base + tid] = half(v[src_base + tid]);
    }
    const float sum = q4_tg_sum(sq, part, nt.x, sg, lane);
    const float inv = rsqrt(sum / float(p.head_dim) + p.eps);

    if (tid < p.head_dim) {
        const float y = k_reg * inv * k_norm[tid];
        if (tid < p.rope_dim) {
            rot_buf[tid] = y;
        } else {
            k_cache[dst_base + tid] = half(y);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_r = p.rope_dim / 2u;
    if (tid < half_r) {
        const uint mpos = q4_mrope_pos(pos4 + ulong(r) * ulong(4), tid, p.s0, p.s1, p.s2, p.s3);
        const float2 rot = q4_rot_pair(rot_buf[tid], rot_buf[tid + half_r], inv_freq[tid], mpos);
        k_cache[dst_base + tid] = half(rot.x);
        k_cache[dst_base + tid + half_r] = half(rot.y);
    }
}

// M-RoPE variant of q4_idx_k_pool: buffer 5 = [b_end - b_start, 4] i32 pool positions.
kernel void q4_idx_k_pool_mrope(
    device const float *idx_k_raw [[buffer(0)]],
    device const float *idx_k_norm [[buffer(1)]],
    device const float *inv_freq [[buffer(2)]],
    device float *pooled [[buffer(3)]],
    constant Q4IdxPoolMParams &p [[buffer(4)]],
    device const int *pool_pos [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    threadgroup float rot_buf[256];

    const uint b = p.b_start + tg;
    if (b >= p.b_end) return;

    const ulong base0 = ulong(b * 4u) * p.index_dim;
    float mean_val = 0.0f;
    float sq = 0.0f;
    if (tid < p.index_dim) {
        const float x0 = idx_k_raw[base0 + tid];
        const float x1 = idx_k_raw[base0 + p.index_dim + tid];
        const float x2 = idx_k_raw[base0 + 2u * p.index_dim + tid];
        const float x3 = idx_k_raw[base0 + 3u * p.index_dim + tid];
        mean_val = 0.25f * ((x0 + x1) + (x2 + x3));
        sq = mean_val * mean_val;
    }
    const float sum = q4_tg_sum(sq, part, nt, sg, lane);
    const float inv = rsqrt(sum / float(p.index_dim) + p.eps);

    const ulong dst_base = ulong(b) * p.index_dim;
    if (tid < p.index_dim) {
        const float y = mean_val * inv * idx_k_norm[tid];
        if (tid < p.rope_dim) {
            rot_buf[tid] = y;
        } else {
            pooled[dst_base + tid] = y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_r = p.rope_dim / 2u;
    if (tid < half_r) {
        const uint mpos = q4_mrope_pos(pool_pos + ulong(b - p.b_start) * ulong(4), tid, p.s0, p.s1, p.s2, p.s3);
        const float2 rot = q4_rot_pair(rot_buf[tid], rot_buf[tid + half_r], inv_freq[tid], mpos);
        pooled[dst_base + tid] = rot.x;
        pooled[dst_base + tid + half_r] = rot.y;
    }
}

struct Q4AttnVecParams {
    uint rows;
    uint heads;
    uint kv_heads;
    uint cap;
    uint pos0;
    uint n_parts;
    uint top_blocks;
    float scale;
};

struct Q4AttnMergeParams {
    uint rows;
    uint heads;
    uint n_parts;
};

struct Q4AttnPrefillParams {
    uint rows;
    uint heads;
    uint kv_heads;
    uint cap;
    uint pos0;
    float scale;
};

// Unified simdgroup_matrix attention kernel (head_dim = 256, 128 threads = 4 simdgroups, 16 cells/iter).
// Handles up to 8 query heads per threadgroup (all R heads when R <= 8, or tiled by 8 when R > 8).
// Q4_FULL8: true when rh == 8 (reads q_ready directly without TG staging).
// Q4_SPARSE: false = dense causal [0..pos]; true = sel_blocks[row] (4 cells/block) + unfinished tail.
// Q4_DIRECT_OUT: false = split-KV to part_o/part_ms; true = normalize + sigmoid(gate) directly to out.
template <bool Q4_FULL8, bool Q4_SPARSE, bool Q4_DIRECT_OUT>
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_attn_vec(
    device const float *q_ready [[buffer(0)]],
    device const half *k_cache [[buffer(1)]],
    device const half *v_cache [[buffer(2)]],
    device const float *q_full [[buffer(3)]],
    device const uint *sel_blocks [[buffer(4)]],
    device float *out_or_part [[buffer(5)]],
    device float2 *part_ms [[buffer(6)]],
    constant Q4AttnVecParams &p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint Q4_D = 256u;
    constexpr uint Q4_D4 = 64u;

    const uint R = p.heads / p.kv_heads;
    const uint n_hgroups = (R + 7u) / 8u;
    const uint g = tg.x / n_hgroups;
    const uint hg = tg.x % n_hgroups;
    const uint r = tg.y;
    const uint part = tg.z;
    if (g >= p.kv_heads || r >= p.rows || part >= p.n_parts) return;

    const uint h0 = g * R + hg * 8u;
    const uint rh = Q4_FULL8 ? 8u : min(8u, R - hg * 8u);
    const uint pos = p.pos0 + r;

    uint n_kept_blocks = 0u;
    uint tail_start = 0u;
    uint total_cells = pos + 1u;
    if (Q4_SPARSE) {
        const uint n_vis_blocks = (pos + 1u) / 4u;
        n_kept_blocks = min(n_vis_blocks, p.top_blocks);
        tail_start = n_vis_blocks * 4u;
        const uint tail_len = (pos + 1u) & 3u;
        total_cells = n_kept_blocks * 4u + tail_len;
    }

    const uint chunk = (((total_cells + p.n_parts - 1u) / p.n_parts) + 15u) & ~15u;
    const uint part_start = part * chunk;
    const uint part_end = min(total_cells, part_start + chunk);
    const uint count = (part_start < part_end) ? (part_end - part_start) : 0u;

    if (count == 0u) {
        if (!Q4_DIRECT_OUT) {
            const ulong part_row_base = (ulong(part) * p.rows + r) * p.heads + h0;
            for (uint i = tid; i < rh * Q4_D; i += 128u) {
                out_or_part[(part_row_base + i / Q4_D) * Q4_D + (i % Q4_D)] = 0.0f;
            }
            if (tid < rh) {
                part_ms[part_row_base + tid] = float2(-FLT_MAX, 0.0f);
            }
        }
        return;
    }

    threadgroup half kv_buf[16u * Q4_D];
    threadgroup float s_part[4u * 64u];
    threadgroup float s_w[8u * 16u];
    threadgroup float rescale_diag[64u];
    threadgroup int cell_ids[16u];
    threadgroup float q_tg[Q4_FULL8 ? 1u : 8u * Q4_D];

    device const float *q_ptr = q_ready + (ulong(r) * p.heads + h0) * Q4_D;
    if (!Q4_FULL8) {
        for (uint i = tid; i < 8u * Q4_D; i += 128u) {
            const uint qi = i / Q4_D;
            q_tg[i] = (qi < rh) ? q_ptr[i] : 0.0f;
        }
    }
    if (tid < 64u) rescale_diag[tid] = 0.0f;

    device const half4 *k4 = (device const half4 *)(k_cache + ulong(g) * p.cap * Q4_D);
    device const half4 *v4 = (device const half4 *)(v_cache + ulong(g) * p.cap * Q4_D);
    device const uint *row_sel = sel_blocks + ulong(r) * p.top_blocks;
    threadgroup half4 *kv_buf4 = (threadgroup half4 *)kv_buf;

    simdgroup_float8x8 o[8];
    for (uint j = 0u; j < 8u; j++) o[j] = simdgroup_float8x8(0.0f);

    const uint row_i = tid >> 4;
    const uint cell_c = tid & 15u;
    float m_run = -FLT_MAX;
    float z_run = 0.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = 0u; t0 < count; t0 += 16u) {
        if (tid < 16u) {
            if (t0 + tid >= count) {
                cell_ids[tid] = -1;
            } else {
                const uint idx = part_start + t0 + tid;
                if (Q4_SPARSE) {
                    if (idx < n_kept_blocks * 4u) {
                        cell_ids[tid] = int(row_sel[idx >> 2] * 4u + (idx & 3u));
                    } else {
                        cell_ids[tid] = int(tail_start + (idx - n_kept_blocks * 4u));
                    }
                } else {
                    cell_ids[tid] = int(idx);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. Coalesced load of 16 K rows into kv_buf (4 rows per simdgroup)
        for (uint k = 0u; k < 4u; k++) {
            const uint c_slot = sg * 4u + k;
            const int cell = cell_ids[c_slot];
            if (cell >= 0) {
                const ulong c_off = ulong(cell) * Q4_D4;
                kv_buf4[c_slot * Q4_D4 + lane] = k4[c_off + lane];
                kv_buf4[c_slot * Q4_D4 + 32u + lane] = k4[c_off + 32u + lane];
            } else {
                kv_buf4[c_slot * Q4_D4 + lane] = half4(0.0h);
                kv_buf4[c_slot * Q4_D4 + 32u + lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Q * K^T (8 x 16) split across 4 simdgroups (2 N-tiles x 2 D-halves)
        {
            const uint tile_n = sg >> 1;
            const uint d_half = (sg & 1u) * 128u;
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            for (uint d = d_half; d < d_half + 128u; d += 8u) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, kv_buf + tile_n * 8u * Q4_D + d, Q4_D, ulong2(0), true);
                simdgroup_float8x8 qt;
                if (Q4_FULL8) {
                    simdgroup_load(qt, q_ptr + d, Q4_D);
                } else {
                    simdgroup_load(qt, q_tg + d, Q4_D);
                }
                simdgroup_multiply_accumulate(acc, qt, kt, acc);
            }
            simdgroup_store(acc, s_part + sg * 64u, 8u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Load 16 V rows into kv_buf AND compute online softmax concurrently
        for (uint k = 0u; k < 4u; k++) {
            const uint c_slot = sg * 4u + k;
            const int cell = cell_ids[c_slot];
            if (cell >= 0) {
                const ulong c_off = ulong(cell) * Q4_D4;
                kv_buf4[c_slot * Q4_D4 + lane] = v4[c_off + lane];
                kv_buf4[c_slot * Q4_D4 + 32u + lane] = v4[c_off + 32u + lane];
            } else {
                kv_buf4[c_slot * Q4_D4 + lane] = half4(0.0h);
                kv_buf4[c_slot * Q4_D4 + 32u + lane] = half4(0.0h);
            }
        }
        {
            const uint tile = cell_c >> 3;
            const uint col = cell_c & 7u;
            const float raw_s = s_part[(tile * 2u) * 64u + row_i * 8u + col]
                              + s_part[(tile * 2u + 1u) * 64u + row_i * 8u + col];
            const bool valid = cell_ids[cell_c] >= 0;
            const float sc = valid ? (raw_s * p.scale) : -FLT_MAX;
            float rmax = sc;
            rmax = max(rmax, simd_shuffle_xor(rmax, 8));
            rmax = max(rmax, simd_shuffle_xor(rmax, 4));
            rmax = max(rmax, simd_shuffle_xor(rmax, 2));
            rmax = max(rmax, simd_shuffle_xor(rmax, 1));
            const float old_m = m_run;
            const float new_m = max(old_m, rmax);
            const float f = (z_run > 0.0f) ? precise::exp(old_m - new_m) : 0.0f;
            const float w = valid ? precise::exp(sc - new_m) : 0.0f;
            float wsum = w;
            wsum += simd_shuffle_xor(wsum, 8);
            wsum += simd_shuffle_xor(wsum, 4);
            wsum += simd_shuffle_xor(wsum, 2);
            wsum += simd_shuffle_xor(wsum, 1);
            m_run = new_m;
            z_run = z_run * f + wsum;
            s_w[row_i * 16u + cell_c] = w;
            if (cell_c == 0u) rescale_diag[row_i * 8u + row_i] = f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale running output and multiply W * V (each simdgroup owns 64 output columns)
        if (t0 > 0u) {
            simdgroup_float8x8 fmat;
            simdgroup_load(fmat, rescale_diag, 8u);
            for (uint j = 0u; j < 8u; j++) {
                simdgroup_multiply(o[j], fmat, o[j]);
            }
        }
        simdgroup_float8x8 w0, w1;
        simdgroup_load(w0, s_w, 16u);
        simdgroup_load(w1, s_w + 8u, 16u);
        for (uint j = 0u; j < 8u; j++) {
            const uint col = sg * 64u + j * 8u;
            simdgroup_half8x8 vt0, vt1;
            simdgroup_load(vt0, kv_buf + col, Q4_D);
            simdgroup_multiply_accumulate(o[j], w0, vt0, o[j]);
            simdgroup_load(vt1, kv_buf + 8u * Q4_D + col, Q4_D);
            simdgroup_multiply_accumulate(o[j], w1, vt1, o[j]);
        }
        if (t0 + 16u < count) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 5. Epilogue
    if (Q4_DIRECT_OUT) {
        if (cell_c == 0u) {
            rescale_diag[row_i * 8u + row_i] = (z_run > 0.0f) ? (1.0f / z_run) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 invz;
        simdgroup_load(invz, rescale_diag, 8u);
        threadgroup float *out_tg = (threadgroup float *)kv_buf;
        for (uint j = 0u; j < 8u; j++) {
            simdgroup_multiply(o[j], invz, o[j]);
            simdgroup_store(o[j], out_tg + sg * 64u + j * 8u, Q4_D);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < rh * Q4_D; i += 128u) {
            const uint hi = i / Q4_D;
            const uint d = i % Q4_D;
            const ulong h_abs = ulong(r) * p.heads + h0 + hi;
            const float gate = q_full[(h_abs * 2u + 1u) * Q4_D + d];
            const float sig = 1.0f / (1.0f + precise::exp(-gate));
            out_or_part[h_abs * Q4_D + d] = out_tg[hi * Q4_D + d] * sig;
        }
    } else {
        const ulong part_row_base = (ulong(part) * p.rows + r) * p.heads + h0;
        if (Q4_FULL8) {
            device float *dst_ptr = out_or_part + part_row_base * Q4_D;
            for (uint j = 0u; j < 8u; j++) {
                simdgroup_store(o[j], dst_ptr + sg * 64u + j * 8u, Q4_D);
            }
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float *out_tg = (threadgroup float *)kv_buf;
            for (uint j = 0u; j < 8u; j++) {
                simdgroup_store(o[j], out_tg + sg * 64u + j * 8u, Q4_D);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < rh * Q4_D; i += 128u) {
                const uint hi = i / Q4_D;
                const uint d = i % Q4_D;
                out_or_part[(part_row_base + hi) * Q4_D + d] = out_tg[hi * Q4_D + d];
            }
        }
        if (cell_c == 0u && row_i < rh) {
            part_ms[part_row_base + row_i] = float2(m_run, z_run);
        }
    }
}

#define Q4_ATTN_VEC_INST(NAME, F8, SP, DO) \
    template [[host_name(NAME)]] \
    kernel void q4_attn_vec<F8, SP, DO>( \
        device const float *, device const half *, device const half *, \
        device const float *, device const uint *, device float *, device float2 *, \
        constant Q4AttnVecParams &, uint3, uint, uint, uint);
Q4_ATTN_VEC_INST("q4_attn_vec_f8_sparse_dir",   true,  true,  true)
Q4_ATTN_VEC_INST("q4_attn_vec_gen_sparse_dir",  false, true,  true)
#undef Q4_ATTN_VEC_INST

// Merge split-KV partial outputs, normalize, and fuse sigmoid gate from q_full.
// Grid: (heads, rows, 1). Threads: (64, 1, 1) (each thread processes float4 of head_dim=256).
kernel void q4_attn_merge(
    device const float4 *part_o [[buffer(0)]],
    device const float2 *part_ms [[buffer(1)]],
    device const float4 *q_full [[buffer(2)]],
    device float4 *out [[buffer(3)]],
    constant Q4AttnMergeParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint col [[thread_index_in_threadgroup]])
{
    constexpr uint Q4_D4 = 64u;
    const uint h = tg.x;
    const uint r = tg.y;
    if (h >= p.heads || r >= p.rows || col >= Q4_D4) return;

    const ulong stride = ulong(p.rows) * p.heads;
    const ulong row_id = ulong(r) * p.heads + h;

    float top = -FLT_MAX;
    for (uint i = 0u; i < p.n_parts; i++) {
        const float2 mz = part_ms[ulong(i) * stride + row_id];
        if (mz.y > 0.0f) top = max(top, mz.x);
    }
    float4 o = float4(0.0f);
    float z = 0.0f;
    for (uint i = 0u; i < p.n_parts; i++) {
        const float2 mz = part_ms[ulong(i) * stride + row_id];
        if (mz.y > 0.0f) {
            const float f = precise::exp(mz.x - top);
            o += f * part_o[(ulong(i) * stride + row_id) * Q4_D4 + col];
            z += f * mz.y;
        }
    }
    const float4 att = (z > 0.0f) ? (o / z) : float4(0.0f);
    const float4 gate = q_full[(row_id * 2u + 1u) * Q4_D4 + col];
    const float4 sig = 1.0f / (1.0f + precise::exp(-gate));
    out[row_id * Q4_D4 + col] = att * sig;
}

// Dense causal FlashAttention for prefill (1 query head x 8 query rows per TG, head_dim = 256).
// Fuses sigmoid(gate) from q_full into output store.
// Grid: (heads, ceil(rows / 8), 1). Threads: (256, 1, 1) (8 simdgroups).
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_attn_dense_prefill(
    device const float *q_ready [[buffer(0)]],
    device const half *k_cache [[buffer(1)]],
    device const half *v_cache [[buffer(2)]],
    device const float *q_full [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Q4AttnPrefillParams &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint Q4_D = 256u;
    constexpr uint Q4_QB = 8u;
    constexpr uint Q4_BLK = 64u;

    const uint h = tg.x;
    const uint q0 = tg.y * Q4_QB;
    if (h >= p.heads || q0 >= p.rows) return;

    const uint qn = min(Q4_QB, p.rows - q0);
    const uint g = h / (p.heads / p.kv_heads);

    threadgroup float q_tg[Q4_QB * Q4_D];
    threadgroup float s[Q4_QB * Q4_BLK];
    threadgroup float rescale_diag[64u];

    for (uint i = tid; i < Q4_QB * Q4_D; i += 256u) {
        const uint qi = i / Q4_D;
        const uint d = i % Q4_D;
        q_tg[i] = (qi < qn) ? q_ready[(ulong(q0 + qi) * p.heads + h) * Q4_D + d] : 0.0f;
    }
    if (tid < 64u) rescale_diag[tid] = 0.0f;

    simdgroup_float8x8 o[4];
    for (uint j = 0u; j < 4u; j++) o[j] = simdgroup_float8x8(0.0f);

    float m_run = -FLT_MAX;
    float z_run = 0.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half *k = k_cache + ulong(g) * p.cap * Q4_D;
    device const half *v = v_cache + ulong(g) * p.cap * Q4_D;

    const uint total_kv = p.pos0 + q0 + qn;
    const uint last = ((total_kv - 1u) / Q4_BLK) * Q4_BLK;
    const uint odd = total_kv & 7u;
    const uint odd_at = total_kv - odd - last;

    for (uint t0 = 0u; t0 <= last; t0 += Q4_BLK) {
        const uint used = min(Q4_BLK, total_kv - t0);
        const uint tiles = used >> 3;

        // 1. Q * K^T: simdgroup sg scores tile sg (8 KV tokens)
        if (sg < tiles) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            device const half *kt_ptr = k + ulong(t0 + sg * 8u) * Q4_D;
            for (uint d = 0u; d < Q4_D; d += 8u) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, kt_ptr + d, Q4_D, ulong2(0), true);
                simdgroup_float8x8 qt;
                simdgroup_load(qt, q_tg + d, Q4_D);
                simdgroup_multiply_accumulate(acc, qt, kt, acc);
            }
            simdgroup_store(acc, s + sg * 8u, Q4_BLK);
        }
        if (t0 == last && odd > 0u) {
            for (uint t = 0u; t < odd; t++) {
                float x = 0.0f;
                const ulong koff = ulong(last + odd_at + t) * Q4_D;
                for (uint d = lane; d < Q4_D; d += 32u) {
                    x += q_tg[sg * Q4_D + d] * float(k[koff + d]);
                }
                x = simd_sum(x);
                if (lane == 0u) s[sg * Q4_BLK + odd_at + t] = x;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Softmax: simdgroup sg owns query row sg across all 64 KV tokens (2 tokens per lane)
        const uint row_max_tok = p.pos0 + q0 + sg;
        const uint tok0 = t0 + lane;
        const uint tok1 = t0 + lane + 32u;
        const bool v0 = (sg < qn) && (tok0 <= row_max_tok);
        const bool v1 = (sg < qn) && (tok1 <= row_max_tok);
        const float sc0 = v0 ? (s[sg * Q4_BLK + lane] * p.scale) : -FLT_MAX;
        const float sc1 = v1 ? (s[sg * Q4_BLK + lane + 32u] * p.scale) : -FLT_MAX;
        const float blk_max = simd_max(max(sc0, sc1));
        const float old_m = m_run;
        const float new_m = max(old_m, blk_max);
        const float f = (z_run > 0.0f) ? precise::exp(old_m - new_m) : 0.0f;
        const float w0 = v0 ? precise::exp(sc0 - new_m) : 0.0f;
        const float w1 = v1 ? precise::exp(sc1 - new_m) : 0.0f;
        const float wsum = simd_sum(w0 + w1);
        m_run = new_m;
        z_run = z_run * f + wsum;
        s[sg * Q4_BLK + lane] = w0;
        s[sg * Q4_BLK + lane + 32u] = w1;
        if (lane == 0u) rescale_diag[sg * 8u + sg] = f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale output and multiply W * V (simdgroup sg owns 32 output columns)
        if (t0 > 0u) {
            simdgroup_float8x8 fmat;
            simdgroup_load(fmat, rescale_diag, 8u);
            for (uint j = 0u; j < 4u; j++) simdgroup_multiply(o[j], fmat, o[j]);
        }
        for (uint t = 0u; t < tiles; t++) {
            simdgroup_float8x8 w;
            simdgroup_load(w, s + t * 8u, Q4_BLK);
            device const half *vt_ptr = v + ulong(t0 + t * 8u) * Q4_D + sg * 32u;
            for (uint j = 0u; j < 4u; j++) {
                simdgroup_half8x8 vt;
                simdgroup_load(vt, vt_ptr + j * 8u, Q4_D);
                simdgroup_multiply_accumulate(o[j], w, vt, o[j]);
            }
        }
        if (t0 < last) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Store o into q_tg, add odd leftover V tokens, normalize by 1/z, fuse sigmoid(gate)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) rescale_diag[sg * 8u + sg] = (z_run > 0.0f) ? (1.0f / z_run) : 0.0f;
    for (uint j = 0u; j < 4u; j++) {
        simdgroup_store(o[j], q_tg + sg * 32u + j * 8u, Q4_D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint qi = 0u; qi < qn; qi++) {
        float x = q_tg[qi * Q4_D + tid];
        for (uint t = 0u; t < odd; t++) {
            x += s[qi * Q4_BLK + odd_at + t] * float(v[ulong(last + odd_at + t) * Q4_D + tid]);
        }
        const float invz = rescale_diag[qi * 8u + qi];
        const ulong h_abs = ulong(q0 + qi) * p.heads + h;
        const float gate = q_full[(h_abs * 2u + 1u) * Q4_D + tid];
        const float sig = 1.0f / (1.0f + precise::exp(-gate));
        out[h_abs * Q4_D + tid] = x * invz * sig;
    }
}

struct Q4IdxScoreParams {
    uint rows;
    uint index_heads;
    uint index_dim;
    uint n_pool;
    uint score_stride;
    uint pos0;
    float scale;
};

struct Q4AttnTopkParams {
    uint rows;
    uint score_stride;
    uint pos0;
    uint top_blocks;
};

// Score pooled keys [n_pool, index_dim] against idx_q_ready [rows, index_heads, index_dim].
// score[r, b] = sum_h max(dot(q[r, h], pooled[b]), 0) * scale for b < (pos0 + r + 1) / 4.
// Grid: (ceil(n_pool / 32), rows, 1). Threads: (128, 1, 1) (4 simdgroups, 8 blocks/sg).
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_idx_score_vec(
    device const float *idx_q [[buffer(0)]],
    device const float *pooled [[buffer(1)]],
    device float *scores [[buffer(2)]],
    constant Q4IdxScoreParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint r = tg.y;
    if (r >= p.rows) return;
    const uint n_vis = (p.pos0 + r + 1u) / 4u;
    const uint b_base = tg.x * 32u + sg * 8u;
    if (b_base >= n_vis || b_base >= p.n_pool) return;

    const uint b_end = min(min(b_base + 8u, n_vis), p.n_pool);
    device float *row_scores = scores + ulong(r) * p.score_stride;

    if (p.index_dim == 128u && p.index_heads == 4u) {
        device const float4 *q4 = (device const float4 *)(idx_q + ulong(r) * 512u);
        const float4 q0 = q4[lane];
        const float4 q1 = q4[32u + lane];
        const float4 q2 = q4[64u + lane];
        const float4 q3 = q4[96u + lane];
        device const float4 *p4 = (device const float4 *)pooled;
        uint b = b_base;
        for (; b + 1u < b_end; b += 2u) {
            const float4 ka = p4[ulong(b) * 32u + lane];
            const float4 kb = p4[ulong(b + 1u) * 32u + lane];
            const float sa0 = simd_sum(dot(q0, ka));
            const float sa1 = simd_sum(dot(q1, ka));
            const float sa2 = simd_sum(dot(q2, ka));
            const float sa3 = simd_sum(dot(q3, ka));
            const float sb0 = simd_sum(dot(q0, kb));
            const float sb1 = simd_sum(dot(q1, kb));
            const float sb2 = simd_sum(dot(q2, kb));
            const float sb3 = simd_sum(dot(q3, kb));
            if (lane == 0u) {
                row_scores[b]      = (max(sa0, 0.0f) + max(sa1, 0.0f) + max(sa2, 0.0f) + max(sa3, 0.0f)) * p.scale;
                row_scores[b + 1u] = (max(sb0, 0.0f) + max(sb1, 0.0f) + max(sb2, 0.0f) + max(sb3, 0.0f)) * p.scale;
            }
        }
        if (b < b_end) {
            const float4 k = p4[ulong(b) * 32u + lane];
            const float s0 = simd_sum(dot(q0, k));
            const float s1 = simd_sum(dot(q1, k));
            const float s2 = simd_sum(dot(q2, k));
            const float s3 = simd_sum(dot(q3, k));
            if (lane == 0u) {
                row_scores[b] = (max(s0, 0.0f) + max(s1, 0.0f) + max(s2, 0.0f) + max(s3, 0.0f)) * p.scale;
            }
        }
    } else {
        const uint d4 = p.index_dim / 4u;
        device const float4 *q4 = (device const float4 *)(idx_q + ulong(r) * p.index_heads * p.index_dim);
        device const float4 *p4 = (device const float4 *)pooled;
        for (uint b = b_base; b < b_end; b++) {
            float acc = 0.0f;
            for (uint h = 0u; h < p.index_heads; h++) {
                float s = 0.0f;
                for (uint i = lane; i < d4; i += 32u) {
                    s += dot(q4[h * d4 + i], p4[ulong(b) * d4 + i]);
                }
                s = simd_sum(s);
                acc += max(s, 0.0f);
            }
            if (lane == 0u) row_scores[b] = acc * p.scale;
        }
    }
}

// Tiled simdgroup_matrix indexer scoring for prefill (8 query rows x 32 pooled blocks per TG, index_dim=128).
// Grid: (ceil(n_pool / 32), ceil(rows / 8), 1). Threads: (128, 1, 1) (4 simdgroups, 8 blocks/sg).
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_idx_score_mat(
    device const float *idx_q [[buffer(0)]],
    device const float *pooled [[buffer(1)]],
    device float *scores [[buffer(2)]],
    constant Q4IdxScoreParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint Q4_ID = 128u;
    const uint q0 = tg.y * 8u;
    const uint b0 = tg.x * 32u;
    if (q0 >= p.rows || b0 >= p.n_pool) return;

    const uint qn = min(8u, p.rows - q0);
    const uint max_vis = (p.pos0 + q0 + qn) / 4u;
    if (b0 >= max_vis) return;

    threadgroup float sk[32u * Q4_ID];
    threadgroup float sq[8u * Q4_ID];
    threadgroup float s_tmp[4u * 64u];
    threadgroup float s_acc[4u * 64u];

    const uint bn = min(32u, min(p.n_pool, max_vis) - b0);
    // Load up to 32 pooled blocks into sk (4096 floats = 1024 float4s, 128 threads -> 8 float4s each)
    device const float4 *p4 = (device const float4 *)(pooled + ulong(b0) * Q4_ID);
    threadgroup float4 *sk4 = (threadgroup float4 *)sk;
    for (uint i = tid; i < 32u * 32u; i += 128u) {
        const uint bi = i >> 5;
        sk4[i] = (bi < bn) ? p4[i] : float4(0.0f);
    }
    for (uint i = tid; i < 4u * 64u; i += 128u) {
        s_acc[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint h = 0u; h < p.index_heads; h++) {
        // Load 8 query rows for head h into sq (1024 floats = 256 float4s)
        threadgroup float4 *sq4 = (threadgroup float4 *)sq;
        for (uint i = tid; i < 8u * 32u; i += 128u) {
            const uint qi = i >> 5;
            const uint d4 = i & 31u;
            if (qi < qn) {
                device const float4 *qr = (device const float4 *)(idx_q + (ulong(q0 + qi) * p.index_heads + h) * Q4_ID);
                sq4[i] = qr[d4];
            } else {
                sq4[i] = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
        for (uint d = 0u; d < Q4_ID; d += 8u) {
            simdgroup_float8x8 qt, kt;
            simdgroup_load(qt, sq + d, Q4_ID);
            simdgroup_load(kt, sk + sg * 8u * Q4_ID + d, Q4_ID, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, qt, kt, acc);
        }
        simdgroup_store(acc, s_tmp + sg * 64u, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = lane; k < 64u; k += 32u) {
            s_acc[sg * 64u + k] += max(s_tmp[sg * 64u + k], 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k = lane; k < 64u; k += 32u) {
        const uint qi = k >> 3;
        const uint bi = sg * 8u + (k & 7u);
        const uint b_abs = b0 + bi;
        if (qi < qn) {
            const uint n_vis = (p.pos0 + q0 + qi + 1u) / 4u;
            if (b_abs < n_vis && b_abs < p.n_pool) {
                scores[ulong(q0 + qi) * p.score_stride + b_abs] = s_acc[sg * 64u + k] * p.scale;
            }
        }
    }
}

static inline uint q4_float_to_ord(float x) {
    const uint u = (x == 0.0f) ? 0u : as_type<uint>(x);
    const uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static inline uint q4_tg_incl_sum_1024(uint val, threadgroup uint *sg_totals, uint sg, uint lane, uint n_sg) {
    const uint in_sg = simd_prefix_inclusive_sum(val);
    if (lane == 31u) sg_totals[sg] = in_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint s = (lane < n_sg) ? sg_totals[lane] : 0u;
        const uint ex = simd_prefix_exclusive_sum(s);
        if (lane < n_sg) sg_totals[lane] = ex;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint res = in_sg + sg_totals[sg];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// Exact Top-K selection: 512 threads (16 simdgroups), zero-atomic 4-bit simd_ballot radix select
// with early exit, ascending output order, ties break toward lower block index.
// Grid: (rows, 1, 1). Threads: (512, 1, 1).
[[max_total_threads_per_threadgroup(512)]]
kernel void q4_topk(
    device const float *scores [[buffer(0)]],
    device uint *sel_blocks [[buffer(1)]],
    constant Q4AttnTopkParams &p [[buffer(2)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint Q4_NT = 512u;
    constexpr uint Q4_NSG = 16u;

    if (r >= p.rows) return;

    const uint n_vis = (p.pos0 + r + 1u) / 4u;
    device uint *row_sel = sel_blocks + ulong(r) * p.top_blocks;

    if (n_vis <= p.top_blocks) {
        for (uint i = tid; i < n_vis; i += Q4_NT) {
            row_sel[i] = i;
        }
        return;
    }

    device const float *row_scores = scores + ulong(r) * p.score_stride;
    threadgroup uint sg_hist[Q4_NSG][16];
    threadgroup uint sg_totals[Q4_NSG];
    threadgroup uint tg_bucket;
    threadgroup uint tg_rem;
    threadgroup uint tg_done;

    uint prefix = 0u;
    uint rem = p.top_blocks;
    bool exact_ge = false;

    const uint n_iters = (n_vis + Q4_NT - 1u) / Q4_NT;

    for (int pass = 0; pass < 8; pass++) {
        const uint shift = uint((7 - pass) * 4);
        const uint prefix_shift = shift + 4u;
        const uint prefix_hi = (pass == 0) ? 0u : (prefix >> prefix_shift);

        uint c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
        uint c4 = 0u, c5 = 0u, c6 = 0u, c7 = 0u;
        uint c8 = 0u, c9 = 0u, c10 = 0u, c11 = 0u;
        uint c12 = 0u, c13 = 0u, c14 = 0u, c15 = 0u;

        for (uint it = 0u; it < n_iters; it++) {
            const uint i = it * Q4_NT + tid;
            bool match = false;
            uint nib = 16u;
            if (i < n_vis) {
                const uint k = q4_float_to_ord(row_scores[i]);
                match = (pass == 0) || ((k >> prefix_shift) == prefix_hi);
                if (match) nib = (k >> shift) & 15u;
            }
            if (simd_any(match)) {
                c0  += popcount((ulong)simd_ballot(nib == 0u));
                c1  += popcount((ulong)simd_ballot(nib == 1u));
                c2  += popcount((ulong)simd_ballot(nib == 2u));
                c3  += popcount((ulong)simd_ballot(nib == 3u));
                c4  += popcount((ulong)simd_ballot(nib == 4u));
                c5  += popcount((ulong)simd_ballot(nib == 5u));
                c6  += popcount((ulong)simd_ballot(nib == 6u));
                c7  += popcount((ulong)simd_ballot(nib == 7u));
                c8  += popcount((ulong)simd_ballot(nib == 8u));
                c9  += popcount((ulong)simd_ballot(nib == 9u));
                c10 += popcount((ulong)simd_ballot(nib == 10u));
                c11 += popcount((ulong)simd_ballot(nib == 11u));
                c12 += popcount((ulong)simd_ballot(nib == 12u));
                c13 += popcount((ulong)simd_ballot(nib == 13u));
                c14 += popcount((ulong)simd_ballot(nib == 14u));
                c15 += popcount((ulong)simd_ballot(nib == 15u));
            }
        }

        if (lane == 0u) {
            sg_hist[sg][0]  = c0;  sg_hist[sg][1]  = c1;  sg_hist[sg][2]  = c2;  sg_hist[sg][3]  = c3;
            sg_hist[sg][4]  = c4;  sg_hist[sg][5]  = c5;  sg_hist[sg][6]  = c6;  sg_hist[sg][7]  = c7;
            sg_hist[sg][8]  = c8;  sg_hist[sg][9]  = c9;  sg_hist[sg][10] = c10; sg_hist[sg][11] = c11;
            sg_hist[sg][12] = c12; sg_hist[sg][13] = c13; sg_hist[sg][14] = c14; sg_hist[sg][15] = c15;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const uint b_idx = 15u - (lane & 15u);
            uint h = 0u;
            if (lane < 16u) {
                for (uint s = 0u; s < Q4_NSG; s++) h += sg_hist[s][b_idx];
            }
            const uint incl = simd_prefix_inclusive_sum(h);
            const uint prev = incl - h;
            if (lane < 16u && incl >= rem && prev < rem) {
                tg_bucket = b_idx;
                tg_rem = rem - prev;
                tg_done = (incl == rem) ? 1u : 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prefix |= (tg_bucket << shift);
        rem = tg_rem;
        if (tg_done != 0u) {
            exact_ge = true;
            break;
        }
    }

    const uint thresh = prefix;
    const uint eq_need = rem;

    const uint q = n_vis / Q4_NT;
    const uint rem_n = n_vis % Q4_NT;
    const uint r0 = q * tid + min(tid, rem_n);
    const uint r1 = r0 + q + (tid < rem_n ? 1u : 0u);

    if (exact_ge) {
        uint my_out = 0u;
        for (uint i = r0; i < r1; i++) {
            if (q4_float_to_ord(row_scores[i]) >= thresh) my_out++;
        }
        uint w = q4_tg_incl_sum_1024(my_out, sg_totals, sg, lane, Q4_NSG) - my_out;
        for (uint i = r0; i < r1; i++) {
            if (q4_float_to_ord(row_scores[i]) >= thresh) row_sel[w++] = i;
        }
    } else {
        uint my_gt = 0u;
        uint my_eq = 0u;
        for (uint i = r0; i < r1; i++) {
            const uint k = q4_float_to_ord(row_scores[i]);
            if (k > thresh) my_gt++;
            else if (k == thresh) my_eq++;
        }
        const uint eq_before = q4_tg_incl_sum_1024(my_eq, sg_totals, sg, lane, Q4_NSG) - my_eq;
        const uint take_eq = (eq_before < eq_need) ? min(my_eq, eq_need - eq_before) : 0u;
        const uint my_out = my_gt + take_eq;
        uint w = q4_tg_incl_sum_1024(my_out, sg_totals, sg, lane, Q4_NSG) - my_out;
        uint eq_seen = 0u;
        for (uint i = r0; i < r1; i++) {
            const uint k = q4_float_to_ord(row_scores[i]);
            if (k > thresh) {
                row_sel[w++] = i;
            } else if (k == thresh && eq_seen < take_eq) {
                row_sel[w++] = i;
                eq_seen++;
            }
        }
    }
}

// Ultra-low-register, zero-barrier, zero-TG-memory streaming split-KV decode kernel (head_dim = 256).
// 1 simdgroup (32 lanes) per query head (up to 8 query heads per TG = 256 threads).
// All simdgroups in the TG walk the exact same KV cells in lockstep so K/V hit L1 cache (1 DRAM read).
// ~28 registers/thread -> maximum occupancy on Apple Silicon!
// Grid: (kv_heads * n_hgroups, 1, n_parts). Threads: (rh * 32, 1, 1).
template <bool Q4_SPARSE>
kernel void q4_attn_dec_sg1(
    device const float4 *q_ready [[buffer(0)]],
    device const half4 *k_cache [[buffer(1)]],
    device const half4 *v_cache [[buffer(2)]],
    device const uint *sel_blocks [[buffer(3)]],
    device float4 *part_o [[buffer(4)]],
    device float2 *part_ms [[buffer(5)]],
    constant Q4AttnVecParams &p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint Q4_D4 = 64u;
    constexpr float Q4_LOG2E = 1.4426950408889634f;
    constexpr float Q4_LN2   = 0.6931471805599453f;

    const uint R = p.heads / p.kv_heads;
    const uint n_hgroups = (R + 7u) / 8u;
    const uint g = tg.x / n_hgroups;
    const uint hg = tg.x % n_hgroups;
    const uint part = tg.z;
    if (g >= p.kv_heads || part >= p.n_parts) return;

    const uint h_rel = hg * 8u + sg;
    if (h_rel >= R) return;
    const uint h = g * R + h_rel;
    const uint pos = p.pos0;

    uint b_start = 0u, b_end = 0u;
    uint c_start = 0u, c_end = 0u;
    uint tail_start = 0u, tail_len = 0u;
    bool has_work = false;

    if (Q4_SPARSE) {
        const uint n_vis_blocks = (pos + 1u) / 4u;
        const uint n_kept_blocks = min(n_vis_blocks, p.top_blocks);
        tail_start = n_vis_blocks * 4u;
        tail_len = (pos + 1u) & 3u;
        const uint b_chunk = (n_kept_blocks + p.n_parts - 1u) / p.n_parts;
        b_start = part * b_chunk;
        b_end = min(n_kept_blocks, b_start + b_chunk);
        const bool do_tail = (part == p.n_parts - 1u) && (tail_len > 0u);
        has_work = (b_start < b_end) || do_tail;
    } else {
        const uint total_cells = pos + 1u;
        const uint c_chunk = (total_cells + p.n_parts - 1u) / p.n_parts;
        c_start = part * c_chunk;
        c_end = min(total_cells, c_start + c_chunk);
        has_work = (c_start < c_end);
    }

    const ulong part_row = ulong(part) * p.heads + h;
    if (!has_work) {
        part_o[part_row * Q4_D4 + lane] = float4(0.0f);
        part_o[part_row * Q4_D4 + 32u + lane] = float4(0.0f);
        if (lane == 0u) part_ms[part_row] = float2(-FLT_MAX, 0.0f);
        return;
    }

    const float q_scale = p.scale * Q4_LOG2E;
    const float4 q0 = q_ready[ulong(h) * Q4_D4 + lane] * q_scale;
    const float4 q1 = q_ready[ulong(h) * Q4_D4 + 32u + lane] * q_scale;

    device const half4 *k4 = k_cache + ulong(g) * p.cap * Q4_D4;
    device const half4 *v4 = v_cache + ulong(g) * p.cap * Q4_D4;

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float m = -FLT_MAX;
    float z = 0.0f;

    #define Q4_SG1_CELL(CELL_IDX) { \
        const ulong c_off = ulong(CELL_IDX) * Q4_D4; \
        const float4 kf0 = float4(k4[c_off + lane]); \
        const float4 kf1 = float4(k4[c_off + 32u + lane]); \
        const float s = simd_sum(dot(q0, kf0) + dot(q1, kf1)); \
        if (s > m) { \
            const float f = (z > 0.0f) ? exp2(m - s) : 0.0f; \
            z *= f; \
            acc0 *= f; \
            acc1 *= f; \
            m = s; \
        } \
        const float w = exp2(s - m); \
        z += w; \
        const float4 vf0 = float4(v4[c_off + lane]); \
        const float4 vf1 = float4(v4[c_off + 32u + lane]); \
        acc0 = fma(w, vf0, acc0); \
        acc1 = fma(w, vf1, acc1); \
    }

    if (Q4_SPARSE) {
        for (uint bi = b_start; bi < b_end; bi++) {
            const uint cell0 = sel_blocks[bi] * 4u;
            Q4_SG1_CELL(cell0 + 0u)
            Q4_SG1_CELL(cell0 + 1u)
            Q4_SG1_CELL(cell0 + 2u)
            Q4_SG1_CELL(cell0 + 3u)
        }
        if (part == p.n_parts - 1u) {
            for (uint t = 0u; t < tail_len; t++) {
                Q4_SG1_CELL(tail_start + t)
            }
        }
    } else {
        for (uint cell = c_start; cell < c_end; cell++) {
            Q4_SG1_CELL(cell)
        }
    }
    #undef Q4_SG1_CELL

    part_o[part_row * Q4_D4 + lane] = acc0;
    part_o[part_row * Q4_D4 + 32u + lane] = acc1;
    if (lane == 0u) {
        part_ms[part_row] = (z > 0.0f) ? float2(m * Q4_LN2, z) : float2(-FLT_MAX, 0.0f);
    }
}

template [[host_name("q4_attn_dec_sg1_dense")]]
kernel void q4_attn_dec_sg1<false>(
    device const float4 *, device const half4 *, device const half4 *,
    device const uint *, device float4 *, device float2 *,
    constant Q4AttnVecParams &, uint3, uint, uint);
template [[host_name("q4_attn_dec_sg1_sparse")]]
kernel void q4_attn_dec_sg1<true>(
    device const float4 *, device const half4 *, device const half4 *,
    device const uint *, device float4 *, device float2 *,
    constant Q4AttnVecParams &, uint3, uint, uint);
