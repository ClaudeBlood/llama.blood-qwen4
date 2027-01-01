// Qwen4 / Qwen3-VL vision encoder (ViT) Metal kernels.
// Formulas ported from llama.cpp (tools/mtmd/models/qwen3vl.cpp, mtmd-graph.cpp, ggml-cpu/ops.cpp, MIT).

static inline float q4v_load_elem(device const void *ptr, uint idx, uint ggml_type) {
    if (ggml_type == 0u) {
        return ((device const float *)ptr)[idx];
    } else if (ggml_type == 1u) {
        return float(((device const half *)ptr)[idx]);
    } else {
        uint u = uint(((device const ushort *)ptr)[idx]);
        return as_type<float>(u << 16);
    }
}

struct Q4vPatchParams {
    uint patch_size;
    uint nx;
    uint ny;
    uint n_embd;
    uint n_pos_per_side;
    uint type_w0;
    uint type_w1;
    uint type_pos;
};

// Temporal-merged Conv2D patch embedding (patch_embd_0 + patch_embd_1) + bias +
// align_corners bilinear interpolated absolute position embedding, written in 2x2 merge-block order.
kernel void q4v_patch_embed_pos(
    device const float  *pixels [[buffer(0)]],
    device const uchar  *w0     [[buffer(1)]],
    device const uchar  *w1     [[buffer(2)]],
    device const float  *bias   [[buffer(3)]],
    device const uchar  *pos    [[buffer(4)]],
    device float        *out    [[buffer(5)]],
    constant Q4vPatchParams &P  [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint o = gid.x;
    uint row = gid.y;
    uint n_patches = P.nx * P.ny * 4u;
    if (o >= P.n_embd || row >= n_patches) return;

    // Decode 2x2 spatial merge block order: ((ty * nx + tx) * 2 + dy) * 2 + dx
    uint dx = row & 1u;
    uint dy = (row >> 1u) & 1u;
    uint block = row >> 2u;
    uint tx = block % P.nx;
    uint ty = block / P.nx;
    uint gx = tx * 2u + dx;
    uint gy = ty * 2u + dy;

    uint p = P.patch_size;
    uint gw = P.nx * 2u;
    uint gh = P.ny * 2u;
    uint W = gw * p;
    uint H = gh * p;
    uint k_dim = p * p * 3u;
    uint w_base = o * k_dim;

    float acc = bias[o];
    for (uint c = 0u; c < 3u; c++) {
        uint c_pix = c * H * W;
        uint c_w = w_base + c * p * p;
        for (uint py = 0u; py < p; py++) {
            uint pix_row = c_pix + (gy * p + py) * W + gx * p;
            uint w_row = c_w + py * p;
            for (uint px = 0u; px < p; px++) {
                float x = pixels[pix_row + px];
                float kv = q4v_load_elem(w0, w_row + px, P.type_w0)
                         + q4v_load_elem(w1, w_row + px, P.type_w1);
                acc += x * kv;
            }
        }
    }

    // Bilinear align_corners interpolation of learned position embedding.
    uint side = P.n_pos_per_side;
    float pe = 0.0f;
    if (gw == side && gh == side) {
        pe = q4v_load_elem(pos, (gy * side + gx) * P.n_embd + o, P.type_pos);
    } else {
        float sx = (gw > 1u) ? (float(gx) * float(side - 1u) / float(gw - 1u)) : 0.0f;
        float sy = (gh > 1u) ? (float(gy) * float(side - 1u) / float(gh - 1u)) : 0.0f;
        uint x0 = min(uint(sx), side - 1u);
        uint x1 = min(x0 + 1u, side - 1u);
        uint y0 = min(uint(sy), side - 1u);
        uint y1 = min(y0 + 1u, side - 1u);
        float fx = sx - float(x0);
        float fy = sy - float(y0);
        float v00 = q4v_load_elem(pos, (y0 * side + x0) * P.n_embd + o, P.type_pos);
        float v01 = q4v_load_elem(pos, (y0 * side + x1) * P.n_embd + o, P.type_pos);
        float v10 = q4v_load_elem(pos, (y1 * side + x0) * P.n_embd + o, P.type_pos);
        float v11 = q4v_load_elem(pos, (y1 * side + x1) * P.n_embd + o, P.type_pos);
        float top = v00 * (1.0f - fx) + v01 * fx;
        float bot = v10 * (1.0f - fx) + v11 * fx;
        pe = top * (1.0f - fy) + bot * fy;
    }
    out[row * P.n_embd + o] = acc + pe;
}

struct Q4vLnParams {
    uint n_rows;
    uint dim;
    float eps;
    uint pad;
};

// Standard LayerNorm with weight and bias: (x - mean) * rsqrt(var + eps) * w + b.
kernel void q4v_layernorm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float       *y [[buffer(3)]],
    constant Q4vLnParams &P [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= P.n_rows) return;
    uint base = row * P.dim;
    threadgroup float sbuf[8];

    float sum = 0.0f;
    for (uint i = lid; i < P.dim; i += 256u) {
        sum += x[base + i];
    }
    sum = simd_sum(sum);
    if (lane == 0u) sbuf[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? sbuf[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) sbuf[0] = t / float(P.dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sbuf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vsum = 0.0f;
    for (uint i = lid; i < P.dim; i += 256u) {
        float d = x[base + i] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if (lane == 0u) sbuf[sg] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? sbuf[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) sbuf[0] = rsqrt(t / float(P.dim) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];

    for (uint i = lid; i < P.dim; i += 256u) {
        y[base + i] = (x[base + i] - mean) * inv * w[i] + b[i];
    }
}

struct Q4vGemmParams {
    uint n_rows;
    uint n_in;
    uint n_out;
    uint flags; // bit 0: GELU (tanh approx), bit 1: add residual buffer
};

static inline float q4v_gelu(float x) {
    float u = 0.7978845608f * (x + 0.044715f * x * x * x);
    u = clamp(u, -20.0f, 20.0f);
    return 0.5f * x * (1.0f + tanh(u));
}

// Generic bounds-checked 32x32 tiled simdgroup GEMM: Y = X @ W^T + bias (+ optional GELU / residual).
// W is [n_out, n_in] row-major; W_TYPE: 0=F32, 1=F16, 30=BF16.
#define Q4V_GEMM_IMPL(NAME, W_LOAD)                                                         \
kernel void NAME(                                                                           \
    device const float *X    [[buffer(0)]],                                                 \
    device const uchar *W    [[buffer(1)]],                                                 \
    device const float *bias [[buffer(2)]],                                                 \
    device const float *res  [[buffer(3)]],                                                 \
    device float       *Y    [[buffer(4)]],                                                 \
    constant Q4vGemmParams &P [[buffer(5)]],                                                \
    uint2 tgid [[threadgroup_position_in_grid]],                                            \
    uint  lid  [[thread_index_in_threadgroup]],                                             \
    uint  sg   [[simdgroup_index_in_threadgroup]]                                           \
) {                                                                                         \
    const uint r0 = tgid.y * 32u;                                                           \
    const uint o0 = tgid.x * 32u;                                                           \
    if (r0 >= P.n_rows || o0 >= P.n_out) return;                                            \
                                                                                            \
    threadgroup float sa[32u * 16u];                                                        \
    threadgroup float sb[16u * 32u];                                                        \
    threadgroup float sc[32u * 32u];                                                        \
                                                                                            \
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);             \
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);             \
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);             \
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);             \
                                                                                            \
    const uint sg_r = (sg >> 1u) * 16u;                                                     \
    const uint sg_c = (sg & 1u) * 16u;                                                      \
                                                                                            \
    for (uint k0 = 0u; k0 < P.n_in; k0 += 16u) {                                            \
        for (uint idx = lid; idx < 32u * 16u; idx += 128u) {                                \
            uint mr = idx >> 4u;                                                            \
            uint mk = idx & 15u;                                                            \
            uint gr = r0 + mr;                                                              \
            uint gk = k0 + mk;                                                              \
            sa[idx] = (gr < P.n_rows && gk < P.n_in) ? X[gr * P.n_in + gk] : 0.0f;          \
        }                                                                                   \
        for (uint idx = lid; idx < 32u * 16u; idx += 128u) {                                \
            uint mn = idx >> 4u;                                                            \
            uint mk = idx & 15u;                                                            \
            uint go = o0 + mn;                                                              \
            uint gk = k0 + mk;                                                              \
            float wv = (go < P.n_out && gk < P.n_in) ? W_LOAD(W, go * P.n_in + gk) : 0.0f;  \
            sb[mk * 32u + mn] = wv;                                                         \
        }                                                                                   \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                    \
                                                                                            \
        for (uint kk = 0u; kk < 16u; kk += 8u) {                                            \
            simdgroup_float8x8 a0, a1, b0, b1;                                              \
            simdgroup_load(a0, sa + (sg_r + 0u) * 16u + kk, 16u);                           \
            simdgroup_load(a1, sa + (sg_r + 8u) * 16u + kk, 16u);                           \
            simdgroup_load(b0, sb + kk * 32u + sg_c + 0u, 32u);                             \
            simdgroup_load(b1, sb + kk * 32u + sg_c + 8u, 32u);                             \
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);                            \
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);                            \
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);                            \
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);                            \
        }                                                                                   \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                    \
    }                                                                                       \
                                                                                            \
    simdgroup_store(acc00, sc + (sg_r + 0u) * 32u + sg_c + 0u, 32u);                        \
    simdgroup_store(acc01, sc + (sg_r + 0u) * 32u + sg_c + 8u, 32u);                        \
    simdgroup_store(acc10, sc + (sg_r + 8u) * 32u + sg_c + 0u, 32u);                        \
    simdgroup_store(acc11, sc + (sg_r + 8u) * 32u + sg_c + 8u, 32u);                        \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
                                                                                            \
    const bool use_gelu = (P.flags & 1u) != 0u;                                             \
    const bool use_res  = (P.flags & 2u) != 0u;                                             \
    for (uint idx = lid; idx < 32u * 32u; idx += 128u) {                                    \
        uint mr = idx >> 5u;                                                                \
        uint mn = idx & 31u;                                                                \
        uint gr = r0 + mr;                                                                  \
        uint go = o0 + mn;                                                                  \
        if (gr < P.n_rows && go < P.n_out) {                                                \
            float v = sc[idx] + bias[go];                                                   \
            if (use_gelu) v = q4v_gelu(v);                                                  \
            if (use_res) v += res[gr * P.n_out + go];                                       \
            Y[gr * P.n_out + go] = v;                                                       \
        }                                                                                   \
    }                                                                                       \
}

static inline float q4v_load_f32(device const uchar *p, uint idx) {
    return ((device const float *)p)[idx];
}
static inline float q4v_load_f16(device const uchar *p, uint idx) {
    return float(((device const half *)p)[idx]);
}
static inline float q4v_load_bf16(device const uchar *p, uint idx) {
    return as_type<float>(uint(((device const ushort *)p)[idx]) << 16);
}

Q4V_GEMM_IMPL(q4v_gemm_f32,  q4v_load_f32)
Q4V_GEMM_IMPL(q4v_gemm_f16,  q4v_load_f16)
Q4V_GEMM_IMPL(q4v_gemm_bf16, q4v_load_bf16)

struct Q4vRopeParams {
    uint nx;
    uint ny;
    uint n_heads;
    uint head_dim;
};

// Splits fused QKV [n_pos, 3*n_embd] into head-major Q, K, V [n_heads, n_pos, head_dim]
// and applies Qwen3-VL 2D Vision RoPE (GGML_ROPE_TYPE_VISION, freq_base=10000) to Q and K.
kernel void q4v_qkv_rope_split(
    device const float *qkv [[buffer(0)]],
    device float       *Q   [[buffer(1)]],
    device float       *K   [[buffer(2)]],
    device float       *V   [[buffer(3)]],
    constant Q4vRopeParams &P [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint ic = gid.x;
    uint h  = gid.y;
    uint p  = gid.z;
    uint n_pos = P.nx * P.ny * 4u;
    uint half_d = P.head_dim >> 1u;
    uint quarter_d = P.head_dim >> 2u;
    if (ic >= half_d || h >= P.n_heads || p >= n_pos) return;

    uint dx = p & 1u;
    uint dy = (p >> 1u) & 1u;
    uint block = p >> 2u;
    uint tx = block % P.nx;
    uint ty = block / P.nx;
    uint x_coord = tx * 2u + dx;
    uint y_coord = ty * 2u + dy;

    uint sect_idx = (ic < quarter_d) ? ic : (ic - quarter_d);
    float pos_val = (ic < quarter_d) ? float(y_coord) : float(x_coord);
    float angle = pos_val * pow(10000.0f, -2.0f * float(sect_idx) / float(half_d));
    float c = cos(angle);
    float s = sin(angle);

    uint n_embd = P.n_heads * P.head_dim;
    uint qkv_base = p * (3u * n_embd) + h * P.head_dim;
    uint dst_base = (h * n_pos + p) * P.head_dim;

    float q0 = qkv[qkv_base + ic];
    float q1 = qkv[qkv_base + ic + half_d];
    Q[dst_base + ic]          = q0 * c - q1 * s;
    Q[dst_base + ic + half_d] = q0 * s + q1 * c;

    float k0 = qkv[qkv_base + n_embd + ic];
    float k1 = qkv[qkv_base + n_embd + ic + half_d];
    K[dst_base + ic]          = k0 * c - k1 * s;
    K[dst_base + ic + half_d] = k0 * s + k1 * c;

    V[dst_base + ic]          = qkv[qkv_base + 2u * n_embd + ic];
    V[dst_base + ic + half_d] = qkv[qkv_base + 2u * n_embd + ic + half_d];
}

struct Q4vAttnParams {
    uint n_pos;
    uint n_heads;
    uint head_dim;
    float scale;
};

// Bidirectional online-softmax attention over head-major Q, K, V [n_heads, n_pos, head_dim].
// Writes row-major out [n_pos, n_heads * head_dim]. Supports arbitrary head_dim <= 128 (e.g. 72).
kernel void q4v_full_attn(
    device const float *Q   [[buffer(0)]],
    device const float *K   [[buffer(1)]],
    device const float *V   [[buffer(2)]],
    device float       *out [[buffer(3)]],
    constant Q4vAttnParams &P [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    uint p = tgid.x;
    uint h = tgid.y;
    if (p >= P.n_pos || h >= P.n_heads) return;

    uint head_stride = P.n_pos * P.head_dim;
    device const float *Qh = Q + h * head_stride + p * P.head_dim;
    device const float *Kh = K + h * head_stride;
    device const float *Vh = V + h * head_stride;

    float q0 = (lid < P.head_dim) ? Qh[lid] : 0.0f;
    float q1 = (lid + 64u < P.head_dim) ? Qh[lid + 64u] : 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_val = -INFINITY;
    float l_val = 0.0f;

    threadgroup float sbuf[2];

    for (uint j = 0u; j < P.n_pos; j++) {
        device const float *Kj = Kh + j * P.head_dim;
        float dot = 0.0f;
        if (lid < P.head_dim) dot += q0 * Kj[lid];
        if (lid + 64u < P.head_dim) dot += q1 * Kj[lid + 64u];
        dot = simd_sum(dot);
        if (lane == 0u) sbuf[sg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = (sbuf[0] + sbuf[1]) * P.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_new = max(m_val, sc);
        float alpha = (j == 0u) ? 0.0f : exp(m_val - m_new);
        float beta = exp(sc - m_new);
        l_val = l_val * alpha + beta;
        m_val = m_new;

        device const float *Vj = Vh + j * P.head_dim;
        if (lid < P.head_dim) acc0 = acc0 * alpha + beta * Vj[lid];
        if (lid + 64u < P.head_dim) acc1 = acc1 * alpha + beta * Vj[lid + 64u];
    }

    float inv_l = 1.0f / l_val;
    uint out_base = p * (P.n_heads * P.head_dim) + h * P.head_dim;
    if (lid < P.head_dim) out[out_base + lid] = acc0 * inv_l;
    if (lid + 64u < P.head_dim) out[out_base + lid + 64u] = acc1 * inv_l;
}
