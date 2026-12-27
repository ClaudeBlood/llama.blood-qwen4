// Qwen4 kernels: quantized matrix products, IQ4_NL row lookup, and MoE.
// Quantization block layouts, IQ grids, and dequantization formulas ported from llama.cpp (MIT):
//   llama.cpp/ggml-common.h
//   llama.cpp/kernels/common.h
//   llama.cpp/kernels/dequantize.h
//   llama.cpp/kernels/mul_mv.metal
//   llama.cpp/kernels/mul_mm.metal

struct Q4EmbedParams { uint n_in, n_rows, row_bytes, n_vocab; };

static inline float q4_half(const device uchar *p) { return float(*(const device half *)p); }
static inline uint q4_u16(const device uchar *p) { return uint(*(const device ushort *)p); }
static inline uint q4_u32(const device uchar *p) { return as_type<uint>(ushort2(*(const device packed_ushort2 *)p)); }

constant float q4_kvalues_iq4nl[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f,
};

// IQ4_NL row lookup: out[row, j] = dequant(weight[tokens[row], j]).
// One thread per output value. Out-of-range token IDs produce 0.0f safely.
kernel void q4_embed_iq4_nl(
    const device uint *tokens [[buffer(0)]],
    const device uchar *weight [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Q4EmbedParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint j = gid.x, row = gid.y;
    if (j >= p.n_in || row >= p.n_rows) return;
    const uint tok = tokens[row];
    if (tok >= p.n_vocab) {
        out[ulong(row) * p.n_in + j] = 0.0f;
        return;
    }
    const device uchar *b = weight + ulong(tok) * p.row_bytes + ulong(j / 32) * 18;
    const uint i = j & 31u;
    const uint nib = (b[2 + (i & 15u)] >> (4u * (i >> 4))) & 15u;
    out[ulong(row) * p.n_in + j] = q4_half(b) * q4_kvalues_iq4nl[nib];
}

// ---------- Q4Mm decode (rows == 1) ----------
// 2 simdgroups per threadgroup (64 threads), 4 output rows per simdgroup (8/TG).
// Each lane covers 32 weights per iteration (n_in >= 1024 for IQ types) or 8 weights per 256-weight super-block.

constant uint Q4_R1_NSG = 2;
constant uint Q4_R1_OUT = 4;

static inline uint2 q4_k4_scale_min(const device uchar *sc, uint j) {
    const uint ls = j < 4 ? (uint(sc[j]) & 63u) : ((uint(sc[j + 4]) & 15u) | ((uint(sc[j - 4]) >> 6) << 4));
    const uint lm = j < 4 ? (uint(sc[j + 4]) & 63u) : ((uint(sc[j + 4]) >> 4) | ((uint(sc[j]) >> 6) << 4));
    return uint2(ls, lm);
}

struct Q4F32 {
    static constexpr constant uint LUT_BYTES = 16;
    static void load_lut(threadgroup uchar *, uint, uint) {}
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint nb = n_in / 256;
        for (uint b = 0; b < nb; b++) {
            const uint k = 256 * b + 8 * lane;
            const float4 x0 = float4(*(const device packed_float4 *)(x + k));
            const float4 x1 = float4(*(const device packed_float4 *)(x + k + 4));
            for (uint f = 0; f < Q4_R1_OUT; f++) {
                const device float *p = (const device float *)(w + ulong(f) * row_bytes) + k;
                acc[f] += dot(float4(*(const device packed_float4 *)p), x0)
                        + dot(float4(*(const device packed_float4 *)(p + 4)), x1);
            }
        }
    }
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *, thread float4 &v0, thread float4 &v1) {
        const device float *p = (const device float *)row + k + 8 * part;
        v0 = float4(*(const device packed_float4 *)p);
        v1 = float4(*(const device packed_float4 *)(p + 4));
    }
};

struct Q4BF16 {
    static constexpr constant uint LUT_BYTES = 16;
    static void load_lut(threadgroup uchar *, uint, uint) {}
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint nb = n_in / 256;
        for (uint b = 0; b < nb; b++) {
            const uint k = 256 * b + 8 * lane;
            const float4 x0 = float4(*(const device packed_float4 *)(x + k));
            const float4 x1 = float4(*(const device packed_float4 *)(x + k + 4));
            for (uint f = 0; f < Q4_R1_OUT; f++) {
                const device uchar *p = w + ulong(f) * row_bytes + 2 * ulong(k);
                const float4 w0 = as_type<float4>(uint4(ushort4(*(const device packed_ushort4 *)p)) << 16);
                const float4 w1 = as_type<float4>(uint4(ushort4(*(const device packed_ushort4 *)(p + 8))) << 16);
                acc[f] += dot(w0, x0) + dot(w1, x1);
            }
        }
    }
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *, thread float4 &v0, thread float4 &v1) {
        const device uchar *p = row + 2 * ulong(k + 8 * part);
        v0 = as_type<float4>(uint4(ushort4(*(const device packed_ushort4 *)p)) << 16);
        v1 = as_type<float4>(uint4(ushort4(*(const device packed_ushort4 *)(p + 8))) << 16);
    }
};

struct Q4Q8_0 {
    static constexpr constant uint LUT_BYTES = 16;
    static void load_lut(threadgroup uchar *, uint, uint) {}
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint nb = n_in / 256, ib32 = lane >> 2, l = lane & 3u;
        for (uint b = 0; b < nb; b++) {
            const uint k = 256 * b + 8 * lane;
            const float4 x0 = float4(*(const device packed_float4 *)(x + k));
            const float4 x1 = float4(*(const device packed_float4 *)(x + k + 4));
            const ulong boff = ulong(b * 8 + ib32) * 34;
            for (uint f = 0; f < Q4_R1_OUT; f++) {
                const device uchar *p = w + ulong(f) * row_bytes + boff;
                const float4 w0 = float4(as_type<char4>(q4_u32(p + 2 + 8 * l)));
                const float4 w1 = float4(as_type<char4>(q4_u32(p + 6 + 8 * l)));
                acc[f] += q4_half(p) * (dot(w0, x0) + dot(w1, x1));
            }
        }
    }
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *, thread float4 &v0, thread float4 &v1) {
        const device uchar *p = row + ulong(k >> 5) * 34;
        const float d = q4_half(p);
        v0 = float4(as_type<char4>(q4_u32(p + 2 + 8 * part))) * d;
        v1 = float4(as_type<char4>(q4_u32(p + 6 + 8 * part))) * d;
    }
};

struct Q4IQ4_NL {
    static constexpr constant uint LUT_BYTES = 64;
    static void load_lut(threadgroup uchar *lut, uint tid, uint nt) {
        threadgroup float *t = (threadgroup float *)lut;
        for (uint i = tid; i < 16; i += nt) t[i] = q4_kvalues_iq4nl[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint nb = n_in / 256, ib32 = lane >> 2, l = lane & 3u;
        const uint qoff = 2 + 8 * (l & 1u), shift = 4u * (l >> 1);
        for (uint b = 0; b < nb; b++) {
            const uint k = 256 * b + 8 * lane;
            const float4 x0 = float4(*(const device packed_float4 *)(x + k));
            const float4 x1 = float4(*(const device packed_float4 *)(x + k + 4));
            const ulong boff = ulong(b * 8 + ib32) * 18;
            for (uint f = 0; f < Q4_R1_OUT; f++) {
                const device uchar *p = w + ulong(f) * row_bytes + boff;
                const uchar4 c0 = as_type<uchar4>((q4_u32(p + qoff) >> shift) & 0x0F0F0F0Fu);
                const uchar4 c1 = as_type<uchar4>((q4_u32(p + qoff + 4) >> shift) & 0x0F0F0F0Fu);
                const float4 w0(q4_kvalues_iq4nl[c0.x], q4_kvalues_iq4nl[c0.y], q4_kvalues_iq4nl[c0.z], q4_kvalues_iq4nl[c0.w]);
                const float4 w1(q4_kvalues_iq4nl[c1.x], q4_kvalues_iq4nl[c1.y], q4_kvalues_iq4nl[c1.z], q4_kvalues_iq4nl[c1.w]);
                acc[f] += q4_half(p) * (dot(w0, x0) + dot(w1, x1));
            }
        }
    }
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *lut, thread float4 &v0, thread float4 &v1) {
        const threadgroup float *t = (const threadgroup float *)lut;
        const device uchar *p = row + ulong(k >> 5) * 18;
        const float d = q4_half(p);
        const uint qoff = 2 + 8 * (part & 1u), shift = 4u * (part >> 1);
        const uchar4 c0 = as_type<uchar4>((q4_u32(p + qoff) >> shift) & 0x0F0F0F0Fu);
        const uchar4 c1 = as_type<uchar4>((q4_u32(p + qoff + 4) >> shift) & 0x0F0F0F0Fu);
        v0 = float4(t[c0.x], t[c0.y], t[c0.z], t[c0.w]) * d;
        v1 = float4(t[c1.x], t[c1.y], t[c1.z], t[c1.w]) * d;
    }
};

struct Q4Q4_K {
    static constexpr constant uint LUT_BYTES = 16;
    static void load_lut(threadgroup uchar *, uint, uint) {}
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint nb = n_in / 256, j = lane >> 2, l = lane & 3u, shift = 4u * (j & 1u);
        const uint qoff = 16 + 32 * (j >> 1) + 8 * l;
        for (uint b = 0; b < nb; b++) {
            const uint k = 256 * b + 8 * lane;
            const float4 x0 = float4(*(const device packed_float4 *)(x + k));
            const float4 x1 = float4(*(const device packed_float4 *)(x + k + 4));
            const float sx = dot(x0 + x1, float4(1.0f));
            const ulong boff = ulong(b) * 144;
            for (uint f = 0; f < Q4_R1_OUT; f++) {
                const device uchar *p = w + ulong(f) * row_bytes + boff;
                const uint2 sm = q4_k4_scale_min(p + 4, j);
                const float4 w0 = float4(as_type<uchar4>((q4_u32(p + qoff) >> shift) & 0x0F0F0F0Fu));
                const float4 w1 = float4(as_type<uchar4>((q4_u32(p + qoff + 4) >> shift) & 0x0F0F0F0Fu));
                acc[f] += q4_half(p) * float(sm.x) * (dot(w0, x0) + dot(w1, x1)) - q4_half(p + 2) * float(sm.y) * sx;
            }
        }
    }
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *, thread float4 &v0, thread float4 &v1) {
        const device uchar *p = row + ulong(k >> 8) * 144;
        const uint j = (k >> 5) & 7u, shift = 4u * (j & 1u);
        const uint2 sm = q4_k4_scale_min(p + 4, j);
        const float d = q4_half(p) * float(sm.x), m = q4_half(p + 2) * float(sm.y);
        const device uchar *qp = p + 16 + 32 * (j >> 1) + 8 * part;
        v0 = float4(as_type<uchar4>((q4_u32(qp) >> shift) & 0x0F0F0F0Fu)) * d - m;
        v1 = float4(as_type<uchar4>((q4_u32(qp + 4) >> shift) & 0x0F0F0F0Fu)) * d - m;
    }
};

struct Q4Q5_K {
    static constexpr constant uint LUT_BYTES = 16;
    static void load_lut(threadgroup uchar *, uint, uint) {}
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint nb = n_in / 256, j = lane >> 2, l = lane & 3u, shift = 4u * (j & 1u);
        const uint qhoff = 16 + 8 * l, qsoff = 48 + 32 * (j >> 1) + 8 * l;
        for (uint b = 0; b < nb; b++) {
            const uint k = 256 * b + 8 * lane;
            const float4 x0 = float4(*(const device packed_float4 *)(x + k));
            const float4 x1 = float4(*(const device packed_float4 *)(x + k + 4));
            const float sx = dot(x0 + x1, float4(1.0f));
            const ulong boff = ulong(b) * 176;
            for (uint f = 0; f < Q4_R1_OUT; f++) {
                const device uchar *p = w + ulong(f) * row_bytes + boff;
                const uint2 sm = q4_k4_scale_min(p + 4, j);
                const uint lo0 = (q4_u32(p + qsoff) >> shift) & 0x0F0F0F0Fu;
                const uint lo1 = (q4_u32(p + qsoff + 4) >> shift) & 0x0F0F0F0Fu;
                const uint hi0 = ((q4_u32(p + qhoff) >> j) & 0x01010101u) << 4;
                const uint hi1 = ((q4_u32(p + qhoff + 4) >> j) & 0x01010101u) << 4;
                const float4 w0 = float4(as_type<uchar4>(lo0 | hi0));
                const float4 w1 = float4(as_type<uchar4>(lo1 | hi1));
                acc[f] += q4_half(p) * float(sm.x) * (dot(w0, x0) + dot(w1, x1)) - q4_half(p + 2) * float(sm.y) * sx;
            }
        }
    }
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *, thread float4 &v0, thread float4 &v1) {
        const device uchar *p = row + ulong(k >> 8) * 176;
        const uint j = (k >> 5) & 7u, shift = 4u * (j & 1u);
        const uint2 sm = q4_k4_scale_min(p + 4, j);
        const float d = q4_half(p) * float(sm.x), m = q4_half(p + 2) * float(sm.y);
        const device uchar *qhp = p + 16 + 8 * part, *qsp = p + 48 + 32 * (j >> 1) + 8 * part;
        const uint lo0 = (q4_u32(qsp) >> shift) & 0x0F0F0F0Fu;
        const uint lo1 = (q4_u32(qsp + 4) >> shift) & 0x0F0F0F0Fu;
        const uint hi0 = ((q4_u32(qhp) >> j) & 0x01010101u) << 4;
        const uint hi1 = ((q4_u32(qhp + 4) >> j) & 0x01010101u) << 4;
        v0 = float4(as_type<uchar4>(lo0 | hi0)) * d - m;
        v1 = float4(as_type<uchar4>(lo1 | hi1)) * d - m;
    }
};

template <typename Q>
[[max_total_threads_per_threadgroup(Q4_R1_NSG * 32)]]
kernel void q4_mm_r1(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first = (tg * Q4_R1_NSG + sg) * Q4_R1_OUT;
    if (first >= p.n_out) return;
    float acc[Q4_R1_OUT] = {};
    Q::r1(w + ulong(first) * p.row_bytes, p.row_bytes, x, p.n_in, lane, acc);
    for (uint f = 0; f < Q4_R1_OUT; f++) {
        const float s = simd_sum(acc[f]);
        if (lane == 0) y[first + f] = s;
    }
}

// K-split F32 decode (NSG=4, NR0=2, 128 threads/TG): saturates DRAM on low-n_out F32 projections
// such as MoE router [2048->256] (128 TGs x 128 threads instead of 32 TGs x 64 threads).
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_mm_r1_f32(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint r0 = tg * 2;
    if (r0 >= p.n_out) return;
    const uint n4 = p.n_in >> 2;
    const uint tid = sg * 32 + lane;
    const device float4 *x4 = (const device float4 *)x;
    const device float4 *w0 = (const device float4 *)(w + ulong(r0) * p.row_bytes);
    const device float4 *w1 = (r0 + 1 < p.n_out)
        ? (const device float4 *)(w + ulong(r0 + 1) * p.row_bytes)
        : w0;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint i = tid; i < n4; i += 128) {
        const float4 xv = x4[i];
        s0 += dot(w0[i], xv);
        s1 += dot(w1[i], xv);
    }
    threadgroup float sh[2][4];
    const float r0s = simd_sum(s0);
    const float r1s = simd_sum(s1);
    if (lane == 0) {
        sh[0][sg] = r0s;
        sh[1][sg] = r1s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 2 && r0 + lane < p.n_out) {
        y[r0 + lane] = sh[lane][0] + sh[lane][1] + sh[lane][2] + sh[lane][3];
    }
}

// K-split Q8_0 decode (NSG=4, NR0=2, 128 threads/TG): maximizes GPU occupancy on low-n_out projections
// (e.g. hc_*_down_inject [8192->260] and ssm_beta_alpha [2048->64]).
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_mm_r1_q8_0(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint r0 = tg * 2;
    if (r0 >= p.n_out) return;
    const uint nb = p.n_in >> 5;
    const uint ix = lane >> 2;
    const uint il = lane & 3u;
    const device uchar *w0 = w + ulong(r0) * p.row_bytes;
    const device uchar *w1 = (r0 + 1 < p.n_out) ? (w0 + p.row_bytes) : w0;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint ib = sg * 8 + ix; ib < nb; ib += 32) {
        const uint k = (ib << 5) + (il << 3);
        const float4 x0 = float4(*(const device packed_float4 *)(x + k));
        const float4 x1 = float4(*(const device packed_float4 *)(x + k + 4));
        const ulong boff = ulong(ib) * 34;
        const device uchar *p0 = w0 + boff;
        const device uchar *p1 = w1 + boff;
        const ushort4 q0 = ushort4(*(const device packed_ushort4 *)(p0 + 2 + 8 * il));
        const ushort4 q1 = ushort4(*(const device packed_ushort4 *)(p1 + 2 + 8 * il));
        s0 += q4_half(p0) * (dot(float4(as_type<char4>(q0.xy)), x0)
                           + dot(float4(as_type<char4>(q0.zw)), x1));
        s1 += q4_half(p1) * (dot(float4(as_type<char4>(q1.xy)), x0)
                           + dot(float4(as_type<char4>(q1.zw)), x1));
    }
    threadgroup float sh[2][4];
    const float r0s = simd_sum(s0);
    const float r1s = simd_sum(s1);
    if (lane == 0) {
        sh[0][sg] = r0s;
        sh[1][sg] = r1s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 2 && r0 + lane < p.n_out) {
        y[r0 + lane] = sh[lane][0] + sh[lane][1] + sh[lane][2] + sh[lane][3];
    }
}

static inline float q4_q4k_blk_dot(
    const device uchar *blk,
    uint iq,
    uint ir,
    float4 y0, float4 y1, float4 y2, float4 y3,
    float4 y4, float4 y5, float4 y6, float4 y7,
    float4 sumy)
{
    const device ushort *sc = (const device ushort *)(blk + 4) + iq;
    const ushort4 q1v = ushort4(*(const device packed_ushort4 *)((const device ushort *)(blk + 16) + 16 * iq + 4 * ir));
    const ushort4 q2v = ushort4(*(const device packed_ushort4 *)((const device ushort *)(blk + 16) + 32 + 16 * iq + 4 * ir));
    const half2 d2 = half2(*(const device packed_half2 *)blk);
    const ushort s0 = sc[0] & 0x3f3fu;
    const ushort s1 = sc[2] & 0x3f3fu;
    const ushort s2 = (sc[4] & 0x0f0fu) | ((sc[0] & 0xc0c0u) >> 2);
    const ushort s3 = ((sc[4] >> 4) & 0x0f0fu) | ((sc[2] & 0xc0c0u) >> 2);
    float4 acc1 = float4(0.0f);
    float4 acc2 = float4(0.0f);
    acc1.x = y0.x * float(q1v.x & 0x000Fu) + y0.z * float(q1v.y & 0x000Fu) + y1.x * float(q1v.z & 0x000Fu) + y1.z * float(q1v.w & 0x000Fu);
    acc1.y = y0.y * float(q1v.x & 0x0F00u) + y0.w * float(q1v.y & 0x0F00u) + y1.y * float(q1v.z & 0x0F00u) + y1.w * float(q1v.w & 0x0F00u);
    acc1.z = y2.x * float(q1v.x & 0x00F0u) + y2.z * float(q1v.y & 0x00F0u) + y3.x * float(q1v.z & 0x00F0u) + y3.z * float(q1v.w & 0x00F0u);
    acc1.w = y2.y * float(q1v.x & 0xF000u) + y2.w * float(q1v.y & 0xF000u) + y3.y * float(q1v.z & 0xF000u) + y3.w * float(q1v.w & 0xF000u);
    acc2.x = y4.x * float(q2v.x & 0x000Fu) + y4.z * float(q2v.y & 0x000Fu) + y5.x * float(q2v.z & 0x000Fu) + y5.z * float(q2v.w & 0x000Fu);
    acc2.y = y4.y * float(q2v.x & 0x0F00u) + y4.w * float(q2v.y & 0x0F00u) + y5.y * float(q2v.z & 0x0F00u) + y5.w * float(q2v.w & 0x0F00u);
    acc2.z = y6.x * float(q2v.x & 0x00F0u) + y6.z * float(q2v.y & 0x00F0u) + y7.x * float(q2v.z & 0x00F0u) + y7.z * float(q2v.w & 0x00F0u);
    acc2.w = y6.y * float(q2v.x & 0xF000u) + y6.w * float(q2v.y & 0xF000u) + y7.y * float(q2v.z & 0xF000u) + y7.w * float(q2v.w & 0xF000u);
    return float(d2.x) * ((acc1.x + (1.0f / 256.0f) * acc1.y) * float(s0 & 0xFFu) +
                          (acc1.z + (1.0f / 256.0f) * acc1.w) * float(s0 >> 8) * (1.0f / 16.0f) +
                          (acc2.x + (1.0f / 256.0f) * acc2.y) * float(s2 & 0xFFu) +
                          (acc2.z + (1.0f / 256.0f) * acc2.w) * float(s2 >> 8) * (1.0f / 16.0f))
         - float(d2.y) * (sumy.x * float(s1 & 0xFFu) + sumy.y * float(s1 >> 8) + sumy.z * float(s3 & 0xFFu) + sumy.w * float(s3 >> 8));
}

// Fast Q4_K decode (NSG=4, NR0=2, 128 threads/TG, 8 rows/TG): 8 lanes per super-block (4 super-blocks/iter),
// zero bit-shifts in inner loop, 64-bit weight loads, 128-bit x loads, minimal register footprint.
kernel void q4_mm_r1_q4_K(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first = (tg * 4 + sg) * 2;
    if (first >= p.n_out) return;
    const uint nb = p.n_in >> 8;
    const uint ix = lane >> 3;
    const uint it = lane & 7u;
    const uint iq = it >> 2;
    const uint ir = it & 3u;

    const device uchar *w0 = w + ulong(first) * p.row_bytes;
    const device uchar *w1 = (first + 1 < p.n_out) ? (w0 + p.row_bytes) : w0;
    const device float *yp = x + ix * 256 + 64 * iq + 8 * ir;
    float sumf0 = 0.0f, sumf1 = 0.0f;
    for (uint ib = ix; ib < nb; ib += 4) {
        const float4 y0 = float4(*(const device packed_float4 *)(yp +   0));
        const float4 y1 = float4(*(const device packed_float4 *)(yp +   4));
        const float4 y2 = float4(*(const device packed_float4 *)(yp +  32));
        const float4 y3 = float4(*(const device packed_float4 *)(yp +  36));
        const float4 y4 = float4(*(const device packed_float4 *)(yp + 128));
        const float4 y5 = float4(*(const device packed_float4 *)(yp + 132));
        const float4 y6 = float4(*(const device packed_float4 *)(yp + 160));
        const float4 y7 = float4(*(const device packed_float4 *)(yp + 164));
        const float4 sumy = float4(
            dot(y0 + y1, float4(1.0f)), dot(y2 + y3, float4(1.0f)),
            dot(y4 + y5, float4(1.0f)), dot(y6 + y7, float4(1.0f)));
        const ulong boff = ulong(ib) * 144;
        sumf0 += q4_q4k_blk_dot(w0 + boff, iq, ir, y0, y1, y2, y3, y4, y5, y6, y7, sumy);
        sumf1 += q4_q4k_blk_dot(w1 + boff, iq, ir, y0, y1, y2, y3, y4, y5, y6, y7, sumy);
        yp += 4 * 256;
    }
    const float r0 = simd_sum(sumf0);
    const float r1 = simd_sum(sumf1);
    if (lane == 0u) {
        y[first] = r0;
        if (first + 1 < p.n_out) y[first + 1] = r1;
    }
}

// Fused K-split Q8_0 decode + HC /hc + SiLU split (NSG=4, NR0=2, 128 threads/TG):
// eliminates q4_hc_low dispatch, barrier, and hc_raw write/read for n_rows==1.
struct Q4HcDownParams { uint n_in, n_out, row_bytes, hc, low_rank, n_inject; };

[[max_total_threads_per_threadgroup(128)]]
kernel void q4_mm_r1_q8_0_hc_low(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *lo [[buffer(2)]],
    device float *inject [[buffer(3)]],
    constant Q4HcDownParams &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint r0 = tg * 2;
    if (r0 >= p.n_out) return;
    const uint nb = p.n_in >> 5;
    const uint ix = lane >> 2;
    const uint il = lane & 3u;
    const device uchar *w0 = w + ulong(r0) * p.row_bytes;
    const device uchar *w1 = (r0 + 1 < p.n_out) ? (w0 + p.row_bytes) : w0;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint ib = sg * 8 + ix; ib < nb; ib += 32) {
        const uint k = (ib << 5) + (il << 3);
        const float4 x0 = float4(*(const device packed_float4 *)(x + k));
        const float4 x1 = float4(*(const device packed_float4 *)(x + k + 4));
        const ulong boff = ulong(ib) * 34;
        const device uchar *p0 = w0 + boff;
        const device uchar *p1 = w1 + boff;
        const ushort4 q0 = ushort4(*(const device packed_ushort4 *)(p0 + 2 + 8 * il));
        const ushort4 q1 = ushort4(*(const device packed_ushort4 *)(p1 + 2 + 8 * il));
        s0 += q4_half(p0) * (dot(float4(as_type<char4>(q0.xy)), x0)
                           + dot(float4(as_type<char4>(q0.zw)), x1));
        s1 += q4_half(p1) * (dot(float4(as_type<char4>(q1.xy)), x0)
                           + dot(float4(as_type<char4>(q1.zw)), x1));
    }
    threadgroup float sh[2][4];
    const float r0s = simd_sum(s0);
    const float r1s = simd_sum(s1);
    if (lane == 0) {
        sh[0][sg] = r0s;
        sh[1][sg] = r1s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 2 && r0 + lane < p.n_out) {
        const uint col = r0 + lane;
        const float v = (sh[lane][0] + sh[lane][1] + sh[lane][2] + sh[lane][3]) / float(p.hc);
        if (col < p.low_rank) {
            lo[col] = v / (1.0f + exp(-v));
        } else if (col - p.low_rank < p.n_inject) {
            inject[col - p.low_rank] = v;
        }
    }
}

// Fused Q4_K decode + HC stream sigmoid-gated mean for n_rows==1, n_in==256 (nb==1), hc==4:
// 1 simdgroup = 4 streams x 8 lanes/super-block, processes 2 output columns (8 weight rows) per hc_lo load,
// eliminating q4_hc_mix dispatch, barrier, and mix_a write/read.
struct Q4HcUpMixParams { uint n_in, n_embd, row_bytes, hc; };

[[max_total_threads_per_threadgroup(64)]]
kernel void q4_mm_r1_q4_K_hc_mix(
    const device uchar *w [[buffer(0)]],
    const device float *hc_lo [[buffer(1)]],
    const device float *xn [[buffer(2)]],
    device float *mixed [[buffer(3)]],
    constant Q4HcUpMixParams &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint d0 = (tg * 2 + sg) * 2;
    if (d0 >= p.n_embd) return;
    const uint s = lane >> 3;      // stream 0..3
    const uint it = lane & 7u;     // 0..7 within Q4_K super-block
    const uint iq = it >> 2;       // 0..1
    const uint ir = it & 3u;       // 0..3
    const device float *yp = hc_lo + 64 * iq + 8 * ir;
    const float4 y0 = float4(*(const device packed_float4 *)(yp +   0));
    const float4 y1 = float4(*(const device packed_float4 *)(yp +   4));
    const float4 y2 = float4(*(const device packed_float4 *)(yp +  32));
    const float4 y3 = float4(*(const device packed_float4 *)(yp +  36));
    const float4 y4 = float4(*(const device packed_float4 *)(yp + 128));
    const float4 y5 = float4(*(const device packed_float4 *)(yp + 132));
    const float4 y6 = float4(*(const device packed_float4 *)(yp + 160));
    const float4 y7 = float4(*(const device packed_float4 *)(yp + 164));
    const float4 sumy = float4(
        dot(y0 + y1, float4(1.0f)), dot(y2 + y3, float4(1.0f)),
        dot(y4 + y5, float4(1.0f)), dot(y6 + y7, float4(1.0f)));
    const ulong s_base = ulong(s) * p.n_embd;
    const ulong row0 = s_base + d0;
    const bool has1 = (d0 + 1 < p.n_embd);
    const ulong row1 = has1 ? (row0 + 1) : row0;
    float g0 = q4_q4k_blk_dot(w + row0 * p.row_bytes, iq, ir, y0, y1, y2, y3, y4, y5, y6, y7, sumy);
    float g1 = q4_q4k_blk_dot(w + row1 * p.row_bytes, iq, ir, y0, y1, y2, y3, y4, y5, y6, y7, sumy);
    g0 += simd_shuffle_down(g0, 4);
    g0 += simd_shuffle_down(g0, 2);
    g0 += simd_shuffle_down(g0, 1);
    g1 += simd_shuffle_down(g1, 4);
    g1 += simd_shuffle_down(g1, 2);
    g1 += simd_shuffle_down(g1, 1);
    float t0 = (it == 0u) ? (xn[row0] * (1.0f / (1.0f + exp(-g0)))) : 0.0f;
    float t1 = (it == 0u && has1) ? (xn[row1] * (1.0f / (1.0f + exp(-g1)))) : 0.0f;
    t0 += simd_shuffle_down(t0, 16);
    t0 += simd_shuffle_down(t0, 8);
    t1 += simd_shuffle_down(t1, 16);
    t1 += simd_shuffle_down(t1, 8);
    if (lane == 0u) {
        mixed[d0] = t0 * 0.25f;
        if (has1) mixed[d0 + 1] = t1 * 0.25f;
    }
}

static inline float q4_q5k_blk_dot(
    const device uchar *blk,
    uint iq,
    uint ir,
    float4 y0, float4 y1, float4 y2, float4 y3,
    float4 y4, float4 y5, float4 y6, float4 y7,
    float4 sumy)
{
    const uint l0 = 8 * ir;
    const uint q_off = 32 * iq + l0;
    const uint j0 = 2 * iq;
    const half2 d2 = half2(*(const device packed_half2 *)blk);
    const device ushort *a = (const device ushort *)(blk + 4) + iq;
    const uint2 qhv = uint2(*(const device packed_uint2 *)(blk + 16 + l0));
    const uint2 q1v = uint2(*(const device packed_uint2 *)(blk + 48 + q_off));
    const uint2 q2v = uint2(*(const device packed_uint2 *)(blk + 112 + q_off));

    const ushort s0 = a[0] & 0x3f3fu;
    const ushort s1 = a[2] & 0x3f3fu;
    const ushort s2 = (a[4] & 0x0f0fu) | ((a[0] & 0xc0c0u) >> 2);
    const ushort s3 = ((a[4] >> 4) & 0x0f0fu) | ((a[2] & 0xc0c0u) >> 2);

    const float a0 = dot(float4(as_type<uchar4>((q1v.x & 0x0F0F0F0Fu) | (((qhv.x >> j0) & 0x01010101u) << 4))), y0)
                   + dot(float4(as_type<uchar4>((q1v.y & 0x0F0F0F0Fu) | (((qhv.y >> j0) & 0x01010101u) << 4))), y1);
    const float a1 = dot(float4(as_type<uchar4>(((q1v.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> (j0 + 1)) & 0x01010101u) << 4))), y2)
                   + dot(float4(as_type<uchar4>(((q1v.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> (j0 + 1)) & 0x01010101u) << 4))), y3);
    const float a2 = dot(float4(as_type<uchar4>((q2v.x & 0x0F0F0F0Fu) | (((qhv.x >> (j0 + 4)) & 0x01010101u) << 4))), y4)
                   + dot(float4(as_type<uchar4>((q2v.y & 0x0F0F0F0Fu) | (((qhv.y >> (j0 + 4)) & 0x01010101u) << 4))), y5);
    const float a3 = dot(float4(as_type<uchar4>(((q2v.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> (j0 + 5)) & 0x01010101u) << 4))), y6)
                   + dot(float4(as_type<uchar4>(((q2v.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> (j0 + 5)) & 0x01010101u) << 4))), y7);

    return float(d2.x) * (float(s0 & 0xFFu) * a0 + float(s0 >> 8) * a1 + float(s2 & 0xFFu) * a2 + float(s2 >> 8) * a3)
         - float(d2.y) * (float(s1 & 0xFFu) * sumy.x + float(s1 >> 8) * sumy.y + float(s3 & 0xFFu) * sumy.z + float(s3 >> 8) * sumy.w);
}

// Fast vectorized Q5_K decode (NSG=2, 64 threads/TG): 128-bit x loads, 64-bit qh/q1/q2 loads,
// branchless 5-bit uchar4 unpack, and full-SIMD half-warp split for nb==2 (ffn_down_shexp).
kernel void q4_mm_r1_q5_K(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint nb = p.n_in >> 8;
    const uint ix = lane >> 3;
    const uint it = lane & 7u;
    const uint iq = it >> 2;
    const uint ir = it & 3u;
    const uint y_off = 64 * iq + 8 * ir;

    if (nb == 2u) {
        const uint sub = ix >> 1;
        const uint ib = ix & 1u;
        const uint row = (tg * 2 + sg) * 2 + sub;
        if (row >= p.n_out) return;
        const device float *yp = x + ib * 256 + y_off;
        const float4 y0 = float4(*(const device packed_float4 *)(yp +   0));
        const float4 y1 = float4(*(const device packed_float4 *)(yp +   4));
        const float4 y2 = float4(*(const device packed_float4 *)(yp +  32));
        const float4 y3 = float4(*(const device packed_float4 *)(yp +  36));
        const float4 y4 = float4(*(const device packed_float4 *)(yp + 128));
        const float4 y5 = float4(*(const device packed_float4 *)(yp + 132));
        const float4 y6 = float4(*(const device packed_float4 *)(yp + 160));
        const float4 y7 = float4(*(const device packed_float4 *)(yp + 164));
        const float4 sumy = float4(
            dot(y0 + y1, float4(1.0f)), dot(y2 + y3, float4(1.0f)),
            dot(y4 + y5, float4(1.0f)), dot(y6 + y7, float4(1.0f)));
        float s = q4_q5k_blk_dot(w + ulong(row) * p.row_bytes + ulong(ib) * 176, iq, ir, y0, y1, y2, y3, y4, y5, y6, y7, sumy);
        s += simd_shuffle_down(s, 8);
        s += simd_shuffle_down(s, 4);
        s += simd_shuffle_down(s, 2);
        s += simd_shuffle_down(s, 1);
        if ((lane & 15u) == 0u) y[row] = s;
        return;
    }

    const uint row = tg * 2 + sg;
    if (row >= p.n_out) return;
    const device uchar *wrow = w + ulong(row) * p.row_bytes;
    const device float *yp = x + ix * 256 + y_off;
    float sumf = 0.0f;
    for (uint ib = ix; ib < nb; ib += 4) {
        const float4 y0 = float4(*(const device packed_float4 *)(yp +   0));
        const float4 y1 = float4(*(const device packed_float4 *)(yp +   4));
        const float4 y2 = float4(*(const device packed_float4 *)(yp +  32));
        const float4 y3 = float4(*(const device packed_float4 *)(yp +  36));
        const float4 y4 = float4(*(const device packed_float4 *)(yp + 128));
        const float4 y5 = float4(*(const device packed_float4 *)(yp + 132));
        const float4 y6 = float4(*(const device packed_float4 *)(yp + 160));
        const float4 y7 = float4(*(const device packed_float4 *)(yp + 164));
        const float4 sumy = float4(
            dot(y0 + y1, float4(1.0f)), dot(y2 + y3, float4(1.0f)),
            dot(y4 + y5, float4(1.0f)), dot(y6 + y7, float4(1.0f)));
        sumf += q4_q5k_blk_dot(wrow + ulong(ib) * 176, iq, ir, y0, y1, y2, y3, y4, y5, y6, y7, sumy);
        yp += 4 * 256;
    }
    const float tot = simd_sum(sumf);
    if (lane == 0u) y[row] = tot;
}

// Fast IQ4_NL decode (NSG=2, NR0=2, 64 threads/TG, 4 rows/TG, grid=(n_out+3)/4):
// 2 lanes per 32-weight block (16 blocks/iter), 64-byte threadgroup kvalues LUT.
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_mm_r1_iq4_nl(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float ktab[16];
    if (sg == 0u && lane < 16u) ktab[lane] = q4_kvalues_iq4nl[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint first = (tg * 2 + sg) * 2;
    if (first >= p.n_out) return;
    const uint nb = p.n_in >> 5;
    const uint ix = lane >> 1;
    const uint it = lane & 1u;
    const device uchar *w0 = w + ulong(first) * p.row_bytes;
    const device uchar *w1 = (first + 1 < p.n_out) ? (w0 + p.row_bytes) : w0;
    const device float *yb = x + ix * 32 + it * 8;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint ib = ix; ib < nb; ib += 16) {
        const device float4 *y4 = (const device float4 *)yb;
        const float4 y0 = y4[0], y1 = y4[4], y2 = y4[1], y3 = y4[5];
        const ulong boff = ulong(ib) * 18;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            const device uchar *blk = (r == 0 ? w0 : w1) + boff;
            const uint q0 = q4_u32(blk + 2 + 8 * it);
            const uint q1 = q4_u32(blk + 6 + 8 * it);
            const uchar4 lo0 = as_type<uchar4>(q0 & 0x0F0F0F0Fu);
            const uchar4 hi0 = as_type<uchar4>((q0 >> 4) & 0x0F0F0F0Fu);
            const uchar4 lo1 = as_type<uchar4>(q1 & 0x0F0F0F0Fu);
            const uchar4 hi1 = as_type<uchar4>((q1 >> 4) & 0x0F0F0F0Fu);
            const float acc = dot(float4(ktab[lo0.x], ktab[lo0.y], ktab[lo0.z], ktab[lo0.w]), y0)
                            + dot(float4(ktab[hi0.x], ktab[hi0.y], ktab[hi0.z], ktab[hi0.w]), y1)
                            + dot(float4(ktab[lo1.x], ktab[lo1.y], ktab[lo1.z], ktab[lo1.w]), y2)
                            + dot(float4(ktab[hi1.x], ktab[hi1.y], ktab[hi1.z], ktab[hi1.w]), y3);
            if (r == 0) s0 += q4_half(blk) * acc;
            else        s1 += q4_half(blk) * acc;
        }
        yb += 16 * 32;
    }
    const float r0 = simd_sum(s0);
    const float r1 = simd_sum(s1);
    if (lane == 0u) {
        y[first] = r0;
        if (first + 1 < p.n_out) y[first + 1] = r1;
    }
}

#define Q4_MM_R1(NAME, Q) \
    template [[host_name("q4_mm_r1_" NAME)]] kernel void q4_mm_r1<Q>( \
        const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint);
Q4_MM_R1("bf16",   Q4BF16)
#undef Q4_MM_R1

// ---------- IQ2_XXS and IQ2_XS tables and decode kernels ----------
// Ported from llama.cpp (MIT) llama.cpp/ggml-common.h

constant ulong q4_iq2xxs_grid[256] = {
    0x0808080808080808UL, 0x080808080808082bUL, 0x0808080808081919UL, 0x0808080808082b08UL,
    0x0808080808082b2bUL, 0x0808080808190819UL, 0x0808080808191908UL, 0x08080808082b0808UL,
    0x08080808082b082bUL, 0x08080808082b2b08UL, 0x08080808082b2b2bUL, 0x0808080819080819UL,
    0x0808080819081908UL, 0x0808080819190808UL, 0x0808080819192b08UL, 0x08080808192b0819UL,
    0x08080808192b1908UL, 0x080808082b080808UL, 0x080808082b08082bUL, 0x080808082b082b2bUL,
    0x080808082b2b082bUL, 0x0808081908080819UL, 0x0808081908081908UL, 0x0808081908190808UL,
    0x0808081908191919UL, 0x0808081919080808UL, 0x080808192b081908UL, 0x080808192b192b08UL,
    0x0808082b08080808UL, 0x0808082b0808082bUL, 0x0808082b082b082bUL, 0x0808082b2b08082bUL,
    0x0808190808080819UL, 0x0808190808081908UL, 0x0808190808190808UL, 0x08081908082b0819UL,
    0x08081908082b1908UL, 0x0808190819080808UL, 0x080819081908082bUL, 0x0808190819082b08UL,
    0x08081908192b0808UL, 0x080819082b080819UL, 0x080819082b081908UL, 0x080819082b190808UL,
    0x080819082b2b1908UL, 0x0808191908080808UL, 0x080819190808082bUL, 0x0808191908082b08UL,
    0x08081919082b0808UL, 0x080819191908192bUL, 0x08081919192b2b19UL, 0x080819192b080808UL,
    0x080819192b190819UL, 0x0808192b08082b19UL, 0x0808192b08190808UL, 0x0808192b19080808UL,
    0x0808192b2b081908UL, 0x0808192b2b2b1908UL, 0x08082b0808080808UL, 0x08082b0808081919UL,
    0x08082b0808082b08UL, 0x08082b0808191908UL, 0x08082b08082b2b08UL, 0x08082b0819080819UL,
    0x08082b0819081908UL, 0x08082b0819190808UL, 0x08082b081919082bUL, 0x08082b082b082b08UL,
    0x08082b1908081908UL, 0x08082b1919080808UL, 0x08082b2b0808082bUL, 0x08082b2b08191908UL,
    0x0819080808080819UL, 0x0819080808081908UL, 0x0819080808190808UL, 0x08190808082b0819UL,
    0x0819080819080808UL, 0x08190808192b0808UL, 0x081908082b081908UL, 0x081908082b190808UL,
    0x081908082b191919UL, 0x0819081908080808UL, 0x0819081908082b08UL, 0x08190819082b0808UL,
    0x0819081919190808UL, 0x0819081919192b2bUL, 0x081908192b080808UL, 0x0819082b082b1908UL,
    0x0819082b19081919UL, 0x0819190808080808UL, 0x0819190808082b08UL, 0x08191908082b0808UL,
    0x08191908082b1919UL, 0x0819190819082b19UL, 0x081919082b080808UL, 0x0819191908192b08UL,
    0x08191919192b082bUL, 0x0819192b08080808UL, 0x0819192b0819192bUL, 0x08192b0808080819UL,
    0x08192b0808081908UL, 0x08192b0808190808UL, 0x08192b0819080808UL, 0x08192b082b080819UL,
    0x08192b1908080808UL, 0x08192b1908081919UL, 0x08192b192b2b0808UL, 0x08192b2b19190819UL,
    0x082b080808080808UL, 0x082b08080808082bUL, 0x082b080808082b2bUL, 0x082b080819081908UL,
    0x082b0808192b0819UL, 0x082b08082b080808UL, 0x082b08082b08082bUL, 0x082b0819082b2b19UL,
    0x082b081919082b08UL, 0x082b082b08080808UL, 0x082b082b0808082bUL, 0x082b190808080819UL,
    0x082b190808081908UL, 0x082b190808190808UL, 0x082b190819080808UL, 0x082b19081919192bUL,
    0x082b191908080808UL, 0x082b191919080819UL, 0x082b1919192b1908UL, 0x082b192b2b190808UL,
    0x082b2b0808082b08UL, 0x082b2b08082b0808UL, 0x082b2b082b191908UL, 0x082b2b2b19081908UL,
    0x1908080808080819UL, 0x1908080808081908UL, 0x1908080808190808UL, 0x1908080808192b08UL,
    0x19080808082b0819UL, 0x19080808082b1908UL, 0x1908080819080808UL, 0x1908080819082b08UL,
    0x190808081919192bUL, 0x19080808192b0808UL, 0x190808082b080819UL, 0x190808082b081908UL,
    0x190808082b190808UL, 0x1908081908080808UL, 0x19080819082b0808UL, 0x19080819192b0819UL,
    0x190808192b080808UL, 0x190808192b081919UL, 0x1908082b08080819UL, 0x1908082b08190808UL,
    0x1908082b19082b08UL, 0x1908082b1919192bUL, 0x1908082b192b2b08UL, 0x1908190808080808UL,
    0x1908190808082b08UL, 0x19081908082b0808UL, 0x190819082b080808UL, 0x190819082b192b19UL,
    0x190819190819082bUL, 0x19081919082b1908UL, 0x1908192b08080808UL, 0x19082b0808080819UL,
    0x19082b0808081908UL, 0x19082b0808190808UL, 0x19082b0819080808UL, 0x19082b0819081919UL,
    0x19082b1908080808UL, 0x19082b1919192b08UL, 0x19082b19192b0819UL, 0x19082b192b08082bUL,
    0x19082b2b19081919UL, 0x19082b2b2b190808UL, 0x1919080808080808UL, 0x1919080808082b08UL,
    0x1919080808190819UL, 0x1919080808192b19UL, 0x19190808082b0808UL, 0x191908082b080808UL,
    0x191908082b082b08UL, 0x1919081908081908UL, 0x191908191908082bUL, 0x191908192b2b1908UL,
    0x1919082b2b190819UL, 0x191919082b190808UL, 0x191919082b19082bUL, 0x1919191908082b2bUL,
    0x1919192b08080819UL, 0x1919192b19191908UL, 0x19192b0808080808UL, 0x19192b0808190819UL,
    0x19192b0808192b19UL, 0x19192b08192b1908UL, 0x19192b1919080808UL, 0x19192b2b08082b08UL,
    0x192b080808081908UL, 0x192b080808190808UL, 0x192b080819080808UL, 0x192b0808192b2b08UL,
    0x192b081908080808UL, 0x192b081919191919UL, 0x192b082b08192b08UL, 0x192b082b192b0808UL,
    0x192b190808080808UL, 0x192b190808081919UL, 0x192b191908190808UL, 0x192b19190819082bUL,
    0x192b19192b081908UL, 0x192b2b081908082bUL, 0x2b08080808080808UL, 0x2b0808080808082bUL,
    0x2b08080808082b2bUL, 0x2b08080819080819UL, 0x2b0808082b08082bUL, 0x2b08081908081908UL,
    0x2b08081908192b08UL, 0x2b08081919080808UL, 0x2b08082b08190819UL, 0x2b08190808080819UL,
    0x2b08190808081908UL, 0x2b08190808190808UL, 0x2b08190808191919UL, 0x2b08190819080808UL,
    0x2b081908192b0808UL, 0x2b08191908080808UL, 0x2b0819191908192bUL, 0x2b0819192b191908UL,
    0x2b08192b08082b19UL, 0x2b08192b19080808UL, 0x2b08192b192b0808UL, 0x2b082b080808082bUL,
    0x2b082b1908081908UL, 0x2b082b2b08190819UL, 0x2b19080808081908UL, 0x2b19080808190808UL,
    0x2b190808082b1908UL, 0x2b19080819080808UL, 0x2b1908082b2b0819UL, 0x2b1908190819192bUL,
    0x2b1908192b080808UL, 0x2b19082b19081919UL, 0x2b19190808080808UL, 0x2b191908082b082bUL,
    0x2b19190819081908UL, 0x2b19191919190819UL, 0x2b192b082b080819UL, 0x2b192b19082b0808UL,
    0x2b2b08080808082bUL, 0x2b2b080819190808UL, 0x2b2b08082b081919UL, 0x2b2b081908082b19UL,
    0x2b2b082b08080808UL, 0x2b2b190808192b08UL, 0x2b2b2b0819190808UL, 0x2b2b2b1908081908UL,
};

constant ulong q4_iq2xs_grid[512] = {
    0x0808080808080808UL, 0x080808080808082bUL, 0x0808080808081919UL, 0x0808080808082b08UL,
    0x0808080808082b2bUL, 0x0808080808190819UL, 0x0808080808191908UL, 0x080808080819192bUL,
    0x0808080808192b19UL, 0x08080808082b0808UL, 0x08080808082b082bUL, 0x08080808082b1919UL,
    0x08080808082b2b08UL, 0x0808080819080819UL, 0x0808080819081908UL, 0x080808081908192bUL,
    0x0808080819082b19UL, 0x0808080819190808UL, 0x080808081919082bUL, 0x0808080819191919UL,
    0x0808080819192b08UL, 0x08080808192b0819UL, 0x08080808192b1908UL, 0x080808082b080808UL,
    0x080808082b08082bUL, 0x080808082b081919UL, 0x080808082b082b08UL, 0x080808082b190819UL,
    0x080808082b191908UL, 0x080808082b192b19UL, 0x080808082b2b0808UL, 0x0808081908080819UL,
    0x0808081908081908UL, 0x080808190808192bUL, 0x0808081908082b19UL, 0x0808081908190808UL,
    0x080808190819082bUL, 0x0808081908191919UL, 0x0808081908192b08UL, 0x0808081908192b2bUL,
    0x08080819082b0819UL, 0x08080819082b1908UL, 0x0808081919080808UL, 0x080808191908082bUL,
    0x0808081919081919UL, 0x0808081919082b08UL, 0x0808081919190819UL, 0x0808081919191908UL,
    0x08080819192b0808UL, 0x08080819192b2b08UL, 0x080808192b080819UL, 0x080808192b081908UL,
    0x080808192b190808UL, 0x0808082b08080808UL, 0x0808082b0808082bUL, 0x0808082b08081919UL,
    0x0808082b08082b08UL, 0x0808082b08190819UL, 0x0808082b08191908UL, 0x0808082b082b0808UL,
    0x0808082b19080819UL, 0x0808082b19081908UL, 0x0808082b19190808UL, 0x0808082b19191919UL,
    0x0808082b2b080808UL, 0x0808082b2b082b2bUL, 0x0808190808080819UL, 0x0808190808081908UL,
    0x080819080808192bUL, 0x0808190808082b19UL, 0x0808190808190808UL, 0x080819080819082bUL,
    0x0808190808191919UL, 0x0808190808192b08UL, 0x08081908082b0819UL, 0x08081908082b1908UL,
    0x0808190819080808UL, 0x080819081908082bUL, 0x0808190819081919UL, 0x0808190819082b08UL,
    0x0808190819190819UL, 0x0808190819191908UL, 0x080819081919192bUL, 0x08081908192b0808UL,
    0x080819082b080819UL, 0x080819082b081908UL, 0x080819082b190808UL, 0x0808191908080808UL,
    0x080819190808082bUL, 0x0808191908081919UL, 0x0808191908082b08UL, 0x0808191908190819UL,
    0x0808191908191908UL, 0x08081919082b0808UL, 0x0808191919080819UL, 0x0808191919081908UL,
    0x0808191919190808UL, 0x08081919192b0819UL, 0x080819192b080808UL, 0x0808192b08080819UL,
    0x0808192b08081908UL, 0x0808192b08190808UL, 0x0808192b082b192bUL, 0x0808192b19080808UL,
    0x0808192b1908082bUL, 0x0808192b2b081908UL, 0x08082b0808080808UL, 0x08082b080808082bUL,
    0x08082b0808081919UL, 0x08082b0808082b08UL, 0x08082b0808082b2bUL, 0x08082b0808190819UL,
    0x08082b0808191908UL, 0x08082b08082b0808UL, 0x08082b08082b1919UL, 0x08082b0819080819UL,
    0x08082b0819081908UL, 0x08082b0819190808UL, 0x08082b0819192b08UL, 0x08082b082b080808UL,
    0x08082b082b2b0808UL, 0x08082b082b2b2b2bUL, 0x08082b1908080819UL, 0x08082b1908081908UL,
    0x08082b1908190808UL, 0x08082b1919080808UL, 0x08082b192b080819UL, 0x08082b192b082b19UL,
    0x08082b2b08080808UL, 0x08082b2b082b0808UL, 0x08082b2b082b2b08UL, 0x08082b2b2b19192bUL,
    0x08082b2b2b2b0808UL, 0x0819080808080819UL, 0x0819080808081908UL, 0x081908080808192bUL,
    0x0819080808082b19UL, 0x0819080808190808UL, 0x081908080819082bUL, 0x0819080808191919UL,
    0x0819080808192b08UL, 0x08190808082b0819UL, 0x08190808082b1908UL, 0x0819080819080808UL,
    0x081908081908082bUL, 0x0819080819081919UL, 0x0819080819082b08UL, 0x0819080819190819UL,
    0x0819080819191908UL, 0x08190808192b0808UL, 0x08190808192b2b2bUL, 0x081908082b080819UL,
    0x081908082b081908UL, 0x081908082b190808UL, 0x0819081908080808UL, 0x081908190808082bUL,
    0x0819081908081919UL, 0x0819081908082b08UL, 0x0819081908190819UL, 0x0819081908191908UL,
    0x08190819082b0808UL, 0x0819081919080819UL, 0x0819081919081908UL, 0x0819081919190808UL,
    0x081908192b080808UL, 0x081908192b191908UL, 0x081908192b19192bUL, 0x0819082b08080819UL,
    0x0819082b08081908UL, 0x0819082b0808192bUL, 0x0819082b08190808UL, 0x0819082b19080808UL,
    0x0819082b192b0808UL, 0x0819190808080808UL, 0x081919080808082bUL, 0x0819190808081919UL,
    0x0819190808082b08UL, 0x0819190808190819UL, 0x0819190808191908UL, 0x08191908082b0808UL,
    0x0819190819080819UL, 0x0819190819081908UL, 0x0819190819082b19UL, 0x0819190819190808UL,
    0x08191908192b1908UL, 0x081919082b080808UL, 0x0819191908080819UL, 0x0819191908081908UL,
    0x0819191908190808UL, 0x0819191919080808UL, 0x0819192b08080808UL, 0x0819192b08191908UL,
    0x0819192b19082b19UL, 0x08192b0808080819UL, 0x08192b0808081908UL, 0x08192b0808190808UL,
    0x08192b080819082bUL, 0x08192b0819080808UL, 0x08192b0819191908UL, 0x08192b082b08192bUL,
    0x08192b1908080808UL, 0x08192b1908081919UL, 0x08192b19192b192bUL, 0x08192b2b19190819UL,
    0x08192b2b2b2b2b19UL, 0x082b080808080808UL, 0x082b08080808082bUL, 0x082b080808081919UL,
    0x082b080808082b08UL, 0x082b080808082b2bUL, 0x082b080808190819UL, 0x082b080808191908UL,
    0x082b0808082b0808UL, 0x082b080819080819UL, 0x082b080819081908UL, 0x082b080819190808UL,
    0x082b08082b080808UL, 0x082b08082b2b0808UL, 0x082b081908080819UL, 0x082b081908081908UL,
    0x082b081908190808UL, 0x082b081919080808UL, 0x082b081919082b08UL, 0x082b0819192b1919UL,
    0x082b082b08080808UL, 0x082b082b082b082bUL, 0x082b082b2b080808UL, 0x082b082b2b2b2b08UL,
    0x082b190808080819UL, 0x082b190808081908UL, 0x082b190808190808UL, 0x082b1908082b2b19UL,
    0x082b190819080808UL, 0x082b191908080808UL, 0x082b191919080819UL, 0x082b19191919082bUL,
    0x082b19192b192b19UL, 0x082b192b08080819UL, 0x082b192b08192b2bUL, 0x082b192b2b2b192bUL,
    0x082b2b0808080808UL, 0x082b2b0808082b08UL, 0x082b2b0808082b2bUL, 0x082b2b08082b0808UL,
    0x082b2b0819191919UL, 0x082b2b082b082b08UL, 0x082b2b082b2b082bUL, 0x082b2b19192b2b08UL,
    0x082b2b192b190808UL, 0x082b2b2b08082b08UL, 0x082b2b2b082b0808UL, 0x082b2b2b2b08082bUL,
    0x082b2b2b2b082b08UL, 0x082b2b2b2b082b2bUL, 0x1908080808080819UL, 0x1908080808081908UL,
    0x190808080808192bUL, 0x1908080808082b19UL, 0x1908080808190808UL, 0x190808080819082bUL,
    0x1908080808191919UL, 0x1908080808192b08UL, 0x19080808082b0819UL, 0x19080808082b1908UL,
    0x1908080819080808UL, 0x190808081908082bUL, 0x1908080819081919UL, 0x1908080819082b08UL,
    0x1908080819082b2bUL, 0x1908080819190819UL, 0x1908080819191908UL, 0x19080808192b0808UL,
    0x19080808192b1919UL, 0x190808082b080819UL, 0x190808082b081908UL, 0x190808082b190808UL,
    0x1908081908080808UL, 0x190808190808082bUL, 0x1908081908081919UL, 0x1908081908082b08UL,
    0x1908081908190819UL, 0x1908081908191908UL, 0x19080819082b0808UL, 0x1908081919080819UL,
    0x1908081919081908UL, 0x1908081919190808UL, 0x190808192b080808UL, 0x190808192b081919UL,
    0x190808192b2b082bUL, 0x1908082b08080819UL, 0x1908082b08081908UL, 0x1908082b08190808UL,
    0x1908082b0819082bUL, 0x1908082b082b2b19UL, 0x1908082b19080808UL, 0x1908190808080808UL,
    0x190819080808082bUL, 0x1908190808081919UL, 0x1908190808082b08UL, 0x1908190808190819UL,
    0x1908190808191908UL, 0x1908190808192b19UL, 0x19081908082b0808UL, 0x1908190819080819UL,
    0x1908190819081908UL, 0x1908190819190808UL, 0x190819082b080808UL, 0x190819082b191908UL,
    0x1908191908080819UL, 0x1908191908081908UL, 0x1908191908190808UL, 0x19081919082b1908UL,
    0x1908191919080808UL, 0x190819192b192b2bUL, 0x1908192b08080808UL, 0x1908192b08082b2bUL,
    0x1908192b19081908UL, 0x1908192b19190808UL, 0x19082b0808080819UL, 0x19082b0808081908UL,
    0x19082b0808190808UL, 0x19082b0819080808UL, 0x19082b0819081919UL, 0x19082b0819191908UL,
    0x19082b08192b082bUL, 0x19082b1908080808UL, 0x19082b1908190819UL, 0x19082b1919081908UL,
    0x19082b1919190808UL, 0x19082b19192b2b19UL, 0x19082b2b08081908UL, 0x1919080808080808UL,
    0x191908080808082bUL, 0x1919080808081919UL, 0x1919080808082b08UL, 0x1919080808190819UL,
    0x1919080808191908UL, 0x19190808082b0808UL, 0x19190808082b2b08UL, 0x1919080819080819UL,
    0x1919080819081908UL, 0x1919080819190808UL, 0x191908082b080808UL, 0x1919081908080819UL,
    0x1919081908081908UL, 0x1919081908190808UL, 0x1919081908191919UL, 0x1919081919080808UL,
    0x191908191908082bUL, 0x1919082b08080808UL, 0x1919082b19081908UL, 0x1919082b2b2b2b2bUL,
    0x1919190808080819UL, 0x1919190808081908UL, 0x1919190808190808UL, 0x19191908082b0819UL,
    0x1919190819080808UL, 0x19191908192b0808UL, 0x191919082b080819UL, 0x191919082b2b0819UL,
    0x1919191908080808UL, 0x1919191908082b08UL, 0x191919192b080808UL, 0x191919192b082b08UL,
    0x1919192b082b0819UL, 0x1919192b192b2b08UL, 0x1919192b2b2b0819UL, 0x19192b0808080808UL,
    0x19192b0808191908UL, 0x19192b0819080819UL, 0x19192b0819190808UL, 0x19192b082b192b19UL,
    0x19192b1908192b2bUL, 0x19192b1919080808UL, 0x19192b191908082bUL, 0x19192b2b2b081919UL,
    0x192b080808080819UL, 0x192b080808081908UL, 0x192b080808190808UL, 0x192b080819080808UL,
    0x192b080819191908UL, 0x192b0808192b082bUL, 0x192b08082b08192bUL, 0x192b08082b2b2b19UL,
    0x192b081908080808UL, 0x192b082b082b1908UL, 0x192b082b19082b2bUL, 0x192b082b2b19082bUL,
    0x192b190808080808UL, 0x192b19080819192bUL, 0x192b191908190808UL, 0x192b191919080808UL,
    0x192b191919081919UL, 0x192b19192b2b1908UL, 0x192b2b0808080819UL, 0x192b2b08192b2b2bUL,
    0x192b2b19082b1919UL, 0x192b2b2b0808192bUL, 0x192b2b2b19191908UL, 0x192b2b2b192b082bUL,
    0x2b08080808080808UL, 0x2b0808080808082bUL, 0x2b08080808081919UL, 0x2b08080808082b08UL,
    0x2b08080808190819UL, 0x2b08080808191908UL, 0x2b080808082b0808UL, 0x2b080808082b2b2bUL,
    0x2b08080819080819UL, 0x2b08080819081908UL, 0x2b08080819190808UL, 0x2b0808082b080808UL,
    0x2b0808082b08082bUL, 0x2b0808082b2b2b08UL, 0x2b0808082b2b2b2bUL, 0x2b08081908080819UL,
    0x2b08081908081908UL, 0x2b0808190808192bUL, 0x2b08081908190808UL, 0x2b08081919080808UL,
    0x2b08081919190819UL, 0x2b08081919192b19UL, 0x2b08082b08080808UL, 0x2b08082b082b0808UL,
    0x2b08082b2b080808UL, 0x2b08082b2b08082bUL, 0x2b08082b2b2b0808UL, 0x2b08082b2b2b2b08UL,
    0x2b08190808080819UL, 0x2b08190808081908UL, 0x2b08190808190808UL, 0x2b0819080819082bUL,
    0x2b08190808191919UL, 0x2b08190819080808UL, 0x2b081908192b0808UL, 0x2b0819082b082b19UL,
    0x2b08191908080808UL, 0x2b08191919081908UL, 0x2b0819192b2b1919UL, 0x2b08192b08192b08UL,
    0x2b08192b192b2b2bUL, 0x2b082b0808080808UL, 0x2b082b0808082b08UL, 0x2b082b08082b1919UL,
    0x2b082b0819192b2bUL, 0x2b082b082b080808UL, 0x2b082b082b08082bUL, 0x2b082b082b2b2b08UL,
    0x2b082b190808192bUL, 0x2b082b2b082b082bUL, 0x2b082b2b2b080808UL, 0x2b082b2b2b082b08UL,
    0x2b082b2b2b19192bUL, 0x2b082b2b2b2b2b08UL, 0x2b19080808080819UL, 0x2b19080808081908UL,
    0x2b19080808190808UL, 0x2b19080819080808UL, 0x2b1908081919192bUL, 0x2b1908082b081908UL,
    0x2b19081908080808UL, 0x2b190819082b082bUL, 0x2b190819192b1908UL, 0x2b19082b1919192bUL,
    0x2b19082b2b082b19UL, 0x2b19190808080808UL, 0x2b19190808081919UL, 0x2b19190819081908UL,
    0x2b19190819190808UL, 0x2b19190819192b08UL, 0x2b191919082b2b19UL, 0x2b1919192b190808UL,
    0x2b1919192b19082bUL, 0x2b19192b19080819UL, 0x2b192b0819190819UL, 0x2b192b082b2b192bUL,
    0x2b192b1919082b19UL, 0x2b192b2b08191919UL, 0x2b192b2b192b0808UL, 0x2b2b080808080808UL,
    0x2b2b08080808082bUL, 0x2b2b080808082b08UL, 0x2b2b080808082b2bUL, 0x2b2b0808082b0808UL,
    0x2b2b0808082b2b2bUL, 0x2b2b08082b2b0808UL, 0x2b2b081919190819UL, 0x2b2b081919192b19UL,
    0x2b2b08192b2b192bUL, 0x2b2b082b08080808UL, 0x2b2b082b0808082bUL, 0x2b2b082b08082b08UL,
    0x2b2b082b082b2b2bUL, 0x2b2b082b2b080808UL, 0x2b2b082b2b2b0808UL, 0x2b2b190819080808UL,
    0x2b2b19082b191919UL, 0x2b2b192b192b1919UL, 0x2b2b192b2b192b08UL, 0x2b2b2b0808082b2bUL,
    0x2b2b2b08082b0808UL, 0x2b2b2b08082b082bUL, 0x2b2b2b08082b2b08UL, 0x2b2b2b082b2b0808UL,
    0x2b2b2b082b2b2b08UL, 0x2b2b2b1908081908UL, 0x2b2b2b192b081908UL, 0x2b2b2b192b08192bUL,
    0x2b2b2b2b082b2b08UL, 0x2b2b2b2b082b2b2bUL, 0x2b2b2b2b2b190819UL, 0x2b2b2b2b2b2b2b2bUL,
};

static inline void q4_iq2_decode8(ulong g, uint s, float dl, thread float4 &v0, thread float4 &v1) {
    const half4 a0 = half4(as_type<uchar4>(uint(g)));
    const half4 a1 = half4(as_type<uchar4>(uint(g >> 32)));
    const ushort4 m0 = (ushort4(s) << ushort4(15u, 14u, 13u, 12u)) & 0x8000u;
    const ushort4 m1 = (ushort4(s) << ushort4(11u, 10u,  9u,  8u)) & 0x8000u;
    v0 = float4(as_type<half4>(as_type<ushort4>(a0) | m0)) * dl;
    v1 = float4(as_type<half4>(as_type<ushort4>(a1) | m1)) * dl;
}

static inline float q4_iq2_dot8(ulong g, uint s, float4 x0, float4 x1) {
    const half4 a0 = half4(as_type<uchar4>(uint(g)));
    const half4 a1 = half4(as_type<uchar4>(uint(g >> 32)));
    const ushort4 m0 = (ushort4(s) << ushort4(15u, 14u, 13u, 12u)) & 0x8000u;
    const ushort4 m1 = (ushort4(s) << ushort4(11u, 10u,  9u,  8u)) & 0x8000u;
    const float4 w0 = float4(as_type<half4>(as_type<ushort4>(a0) | m0));
    const float4 w1 = float4(as_type<half4>(as_type<ushort4>(a1) | m1));
    return dot(w0, x0) + dot(w1, x1);
}

static inline uint q4_iq2_signs(uint s7) {
    return s7 | ((popcount(s7) & 1u) << 7);
}

struct Q4IQ2_XXS {
    static constexpr constant uint LUT_BYTES = 256 * 8;
    static constexpr constant uint R1_LUT_BYTES = 16;
    static constexpr constant uint GU_LUT_BYTES = 256 * 8;
    static constexpr constant float R1_SCALE = 0.25f;
    static void load_lut(threadgroup uchar *lut, uint tid, uint nt) {
        threadgroup ulong *t = (threadgroup ulong *)lut;
        for (uint i = tid; i < 256; i += nt) t[i] = q4_iq2xxs_grid[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static void load_r1_lut(threadgroup uchar *, uint, uint) {}
    static void load_gu_lut(threadgroup uchar *lut, uint tid, uint nt) {
        threadgroup ulong2 *t = (threadgroup ulong2 *)lut;
        const constant ulong2 *src = (const constant ulong2 *)q4_iq2xxs_grid;
        for (uint i = tid; i < 128; i += nt) t[i] = src[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static inline float dot32_gu(const device uchar *row, uint ib32, const threadgroup uchar *lut,
                                 float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4) {
        const threadgroup ulong *t = (const threadgroup ulong *)lut;
        const device uchar *p = row + ulong(ib32 >> 3) * 66;
        const uint qoff = 2 + 8 * (ib32 & 7u);
        const ushort4 q2 = ushort4(*(const device packed_ushort4 *)(p + qoff));
        const uint qidx = as_type<uint>(q2.xy);
        const uint aux32 = as_type<uint>(q2.zw);
        const float dl = q4_half(p) * (0.5f + float(aux32 >> 28));
        float sum = q4_iq2_dot8(t[(qidx      ) & 255u], q4_iq2_signs((aux32      ) & 127u), x0, x1);
        sum      += q4_iq2_dot8(t[(qidx >>  8) & 255u], q4_iq2_signs((aux32 >>  7) & 127u), x2, x3);
        sum      += q4_iq2_dot8(t[(qidx >> 16) & 255u], q4_iq2_signs((aux32 >> 14) & 127u), x4, x5);
        sum      += q4_iq2_dot8(t[(qidx >> 24)       ], q4_iq2_signs((aux32 >> 21) & 127u), x6, x7);
        return dl * sum;
    }
    static inline float dot32(const device uchar *row, uint ib32, const threadgroup uchar *,
                              float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4) {
        const device uchar *p = row + ulong(ib32 >> 3) * 66;
        const uint qoff = 2 + 8 * (ib32 & 7u);
        const ushort4 q2 = ushort4(*(const device packed_ushort4 *)(p + qoff));
        const uint qidx = as_type<uint>(q2.xy);
        const uint aux32 = as_type<uint>(q2.zw);
        const float dl = q4_half(p) * (0.5f + float(aux32 >> 28));
        float sum = q4_iq2_dot8(q4_iq2xxs_grid[(qidx      ) & 255u], q4_iq2_signs((aux32      ) & 127u), x0, x1);
        sum      += q4_iq2_dot8(q4_iq2xxs_grid[(qidx >>  8) & 255u], q4_iq2_signs((aux32 >>  7) & 127u), x2, x3);
        sum      += q4_iq2_dot8(q4_iq2xxs_grid[(qidx >> 16) & 255u], q4_iq2_signs((aux32 >> 14) & 127u), x4, x5);
        sum      += q4_iq2_dot8(q4_iq2xxs_grid[(qidx >> 24)       ], q4_iq2_signs((aux32 >> 21) & 127u), x6, x7);
        return dl * sum;
    }
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        if (n_in >= 1024) {
            const uint nb32 = n_in >> 5;
            for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
                const device float *xp = x + 32 * ib32;
                const float4 x0 = float4(*(const device packed_float4 *)(xp +  0));
                const float4 x1 = float4(*(const device packed_float4 *)(xp +  4));
                const float4 x2 = float4(*(const device packed_float4 *)(xp +  8));
                const float4 x3 = float4(*(const device packed_float4 *)(xp + 12));
                const float4 x4 = float4(*(const device packed_float4 *)(xp + 16));
                const float4 x5 = float4(*(const device packed_float4 *)(xp + 20));
                const float4 x6 = float4(*(const device packed_float4 *)(xp + 24));
                const float4 x7 = float4(*(const device packed_float4 *)(xp + 28));
                const ulong boff = ulong(ib32 >> 3) * 66;
                const uint qoff = 2 + 8 * (ib32 & 7u);
                for (uint f = 0; f < Q4_R1_OUT; f++) {
                    const device uchar *p = w + ulong(f) * row_bytes + boff;
                    const ushort4 q2 = ushort4(*(const device packed_ushort4 *)(p + qoff));
                    const uint qidx = as_type<uint>(q2.xy);
                    const uint aux32 = as_type<uint>(q2.zw);
                    const float dl = q4_half(p) * (0.5f + float(aux32 >> 28));
                    float sum = q4_iq2_dot8(q4_iq2xxs_grid[(qidx      ) & 255u], q4_iq2_signs((aux32      ) & 127u), x0, x1);
                    sum      += q4_iq2_dot8(q4_iq2xxs_grid[(qidx >>  8) & 255u], q4_iq2_signs((aux32 >>  7) & 127u), x2, x3);
                    sum      += q4_iq2_dot8(q4_iq2xxs_grid[(qidx >> 16) & 255u], q4_iq2_signs((aux32 >> 14) & 127u), x4, x5);
                    sum      += q4_iq2_dot8(q4_iq2xxs_grid[(qidx >> 24)       ], q4_iq2_signs((aux32 >> 21) & 127u), x6, x7);
                    acc[f] += dl * sum;
                }
            }
            for (uint f = 0; f < Q4_R1_OUT; f++) acc[f] *= 0.25f;
        } else {
            const uint nb = n_in / 256, ib32 = lane >> 2, l = lane & 3u;
            const uint qoff = 2 + 8 * ib32;
            for (uint b = 0; b < nb; b++) {
                const uint k = 256 * b + 8 * lane;
                const float4 x0 = float4(*(const device packed_float4 *)(x + k));
                const float4 x1 = float4(*(const device packed_float4 *)(x + k + 4));
                const ulong boff = ulong(b) * 66;
                for (uint f = 0; f < Q4_R1_OUT; f++) {
                    const device uchar *p = w + ulong(f) * row_bytes + boff;
                    const uint aux32 = q4_u32(p + qoff + 4);
                    const float dl = q4_half(p) * (0.5f + float(aux32 >> 28));
                    const ulong g = q4_iq2xxs_grid[p[qoff + l]];
                    const uint s = q4_iq2_signs((aux32 >> (7u * l)) & 127u);
                    acc[f] += dl * q4_iq2_dot8(g, s, x0, x1);
                }
            }
            for (uint f = 0; f < Q4_R1_OUT; f++) acc[f] *= 0.25f;
        }
    }
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *lut, thread float4 &v0, thread float4 &v1) {
        const threadgroup ulong *t = (const threadgroup ulong *)lut;
        const device uchar *p = row + ulong(k >> 8) * 66;
        const uint ib32 = (k >> 5) & 7u, qoff = 2 + 8 * ib32;
        const uint aux32 = q4_u32(p + qoff + 4);
        const float dl = q4_half(p) * (0.5f + float(aux32 >> 28)) * 0.25f;
        q4_iq2_decode8(t[p[qoff + part]], q4_iq2_signs((aux32 >> (7u * part)) & 127u), dl, v0, v1);
    }
};

struct Q4IQ2_XS {
    static constexpr constant uint LUT_BYTES = 16;
    static constexpr constant uint R1_LUT_BYTES = 16;
    static constexpr constant uint GU_LUT_BYTES = 512 * 8;
    static constexpr constant float R1_SCALE = 0.25f;
    static void load_lut(threadgroup uchar *, uint, uint) {}
    static void load_r1_lut(threadgroup uchar *, uint, uint) {}
    static void load_gu_lut(threadgroup uchar *lut, uint tid, uint nt) {
        threadgroup ulong2 *t = (threadgroup ulong2 *)lut;
        const constant ulong2 *src = (const constant ulong2 *)q4_iq2xs_grid;
        for (uint i = tid; i < 256; i += nt) t[i] = src[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static inline float dot32_gu(const device uchar *row, uint ib32, const threadgroup uchar *lut,
                                 float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4) {
        const threadgroup ulong *t = (const threadgroup ulong *)lut;
        const device uchar *p = row + ulong(ib32 >> 3) * 74;
        const uint ib = ib32 & 7u, qoff = 2 + 8 * ib;
        const ushort4 q4 = ushort4(*(const device packed_ushort4 *)(p + qoff));
        const uint scb = uint(p[66 + ib]);
        const float d = q4_half(p);
        const float dl0 = d * (0.5f + float(scb & 15u));
        const float dl1 = d * (0.5f + float(scb >> 4));
        const float s0 = q4_iq2_dot8(t[q4.x & 511u], q4_iq2_signs(q4.x >> 9), x0, x1)
                       + q4_iq2_dot8(t[q4.y & 511u], q4_iq2_signs(q4.y >> 9), x2, x3);
        const float s1 = q4_iq2_dot8(t[q4.z & 511u], q4_iq2_signs(q4.z >> 9), x4, x5)
                       + q4_iq2_dot8(t[q4.w & 511u], q4_iq2_signs(q4.w >> 9), x6, x7);
        return dl0 * s0 + dl1 * s1;
    }
    static inline float dot32(const device uchar *row, uint ib32, const threadgroup uchar *,
                              float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4) {
        const device uchar *p = row + ulong(ib32 >> 3) * 74;
        const uint ib = ib32 & 7u, qoff = 2 + 8 * ib;
        const ushort4 q4 = ushort4(*(const device packed_ushort4 *)(p + qoff));
        const uint scb = uint(p[66 + ib]);
        const float d = q4_half(p);
        const float dl0 = d * (0.5f + float(scb & 15u));
        const float dl1 = d * (0.5f + float(scb >> 4));
        const float s0 = q4_iq2_dot8(q4_iq2xs_grid[q4.x & 511u], q4_iq2_signs(q4.x >> 9), x0, x1)
                       + q4_iq2_dot8(q4_iq2xs_grid[q4.y & 511u], q4_iq2_signs(q4.y >> 9), x2, x3);
        const float s1 = q4_iq2_dot8(q4_iq2xs_grid[q4.z & 511u], q4_iq2_signs(q4.z >> 9), x4, x5)
                       + q4_iq2_dot8(q4_iq2xs_grid[q4.w & 511u], q4_iq2_signs(q4.w >> 9), x6, x7);
        return dl0 * s0 + dl1 * s1;
    }
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        if (n_in >= 1024) {
            const uint nb32 = n_in >> 5;
            for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
                const device float *xp = x + 32 * ib32;
                const float4 x0 = float4(*(const device packed_float4 *)(xp +  0));
                const float4 x1 = float4(*(const device packed_float4 *)(xp +  4));
                const float4 x2 = float4(*(const device packed_float4 *)(xp +  8));
                const float4 x3 = float4(*(const device packed_float4 *)(xp + 12));
                const float4 x4 = float4(*(const device packed_float4 *)(xp + 16));
                const float4 x5 = float4(*(const device packed_float4 *)(xp + 20));
                const float4 x6 = float4(*(const device packed_float4 *)(xp + 24));
                const float4 x7 = float4(*(const device packed_float4 *)(xp + 28));
                const ulong boff = ulong(ib32 >> 3) * 74;
                const uint ib = ib32 & 7u, qoff = 2 + 8 * ib;
                for (uint f = 0; f < Q4_R1_OUT; f++) {
                    const device uchar *p = w + ulong(f) * row_bytes + boff;
                    const ushort4 q4 = ushort4(*(const device packed_ushort4 *)(p + qoff));
                    const uint scb = uint(p[66 + ib]);
                    const float d = q4_half(p);
                    const float dl0 = d * (0.5f + float(scb & 15u));
                    const float dl1 = d * (0.5f + float(scb >> 4));
                    const float s0 = q4_iq2_dot8(q4_iq2xs_grid[q4.x & 511u], q4_iq2_signs(q4.x >> 9), x0, x1)
                                   + q4_iq2_dot8(q4_iq2xs_grid[q4.y & 511u], q4_iq2_signs(q4.y >> 9), x2, x3);
                    const float s1 = q4_iq2_dot8(q4_iq2xs_grid[q4.z & 511u], q4_iq2_signs(q4.z >> 9), x4, x5)
                                   + q4_iq2_dot8(q4_iq2xs_grid[q4.w & 511u], q4_iq2_signs(q4.w >> 9), x6, x7);
                    acc[f] += dl0 * s0 + dl1 * s1;
                }
            }
        } else {
            const uint nb = n_in / 256, ib32 = lane >> 2, l = lane & 3u;
            const uint qoff = 2 + 2 * lane, sc_shift = 4u * (l >> 1);
            for (uint b = 0; b < nb; b++) {
                const uint k = 256 * b + 8 * lane;
                const float4 x0 = float4(*(const device packed_float4 *)(x + k));
                const float4 x1 = float4(*(const device packed_float4 *)(x + k + 4));
                const ulong boff = ulong(b) * 74;
                for (uint f = 0; f < Q4_R1_OUT; f++) {
                    const device uchar *p = w + ulong(f) * row_bytes + boff;
                    const uint q = q4_u16(p + qoff);
                    const uint sc = (uint(p[66 + ib32]) >> sc_shift) & 15u;
                    const float dl = q4_half(p) * (0.5f + float(sc));
                    const ulong g = q4_iq2xs_grid[q & 511u];
                    const uint s = q4_iq2_signs(q >> 9);
                    acc[f] += dl * q4_iq2_dot8(g, s, x0, x1);
                }
            }
        }
        for (uint f = 0; f < Q4_R1_OUT; f++) acc[f] *= 0.25f;
    }
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *, thread float4 &v0, thread float4 &v1) {
        const device uchar *p = row + ulong(k >> 8) * 74;
        const uint ib32 = (k >> 5) & 7u, lane_k = (ib32 << 2) | part;
        const uint q = q4_u16(p + 2 + 2 * lane_k);
        const uint sc = (uint(p[66 + ib32]) >> (4u * (part >> 1))) & 15u;
        const float dl = q4_half(p) * (0.5f + float(sc)) * 0.25f;
        q4_iq2_decode8(q4_iq2xs_grid[q & 511u], q4_iq2_signs(q >> 9), dl, v0, v1);
    }
};

template [[host_name("q4_mm_r1_iq2_xxs")]] kernel void q4_mm_r1<Q4IQ2_XXS>(
    const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint);
template [[host_name("q4_mm_r1_iq2_xs")]] kernel void q4_mm_r1<Q4IQ2_XS>(
    const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint);

// ---------- IQ2_S, IQ1_S, IQ1_M tables and decode kernels ----------
// Ported from llama.cpp (MIT) llama.cpp/ggml-common.h

constant ulong q4_iq2s_grid[1024] = {
    0x0808080808080808UL, 0x080808080808082bUL, 0x0808080808081919UL, 0x0808080808082b08UL,
    0x0808080808082b2bUL, 0x0808080808190819UL, 0x0808080808191908UL, 0x080808080819192bUL,
    0x0808080808192b19UL, 0x08080808082b0808UL, 0x08080808082b082bUL, 0x08080808082b1919UL,
    0x08080808082b2b08UL, 0x0808080819080819UL, 0x0808080819081908UL, 0x080808081908192bUL,
    0x0808080819082b19UL, 0x0808080819190808UL, 0x080808081919082bUL, 0x0808080819191919UL,
    0x0808080819192b08UL, 0x08080808192b0819UL, 0x08080808192b1908UL, 0x08080808192b192bUL,
    0x08080808192b2b19UL, 0x080808082b080808UL, 0x080808082b08082bUL, 0x080808082b081919UL,
    0x080808082b082b08UL, 0x080808082b190819UL, 0x080808082b191908UL, 0x080808082b2b0808UL,
    0x080808082b2b1919UL, 0x080808082b2b2b2bUL, 0x0808081908080819UL, 0x0808081908081908UL,
    0x080808190808192bUL, 0x0808081908082b19UL, 0x0808081908190808UL, 0x080808190819082bUL,
    0x0808081908191919UL, 0x0808081908192b08UL, 0x08080819082b0819UL, 0x08080819082b1908UL,
    0x0808081919080808UL, 0x080808191908082bUL, 0x0808081919081919UL, 0x0808081919082b08UL,
    0x0808081919190819UL, 0x0808081919191908UL, 0x080808191919192bUL, 0x0808081919192b19UL,
    0x08080819192b0808UL, 0x08080819192b1919UL, 0x08080819192b2b08UL, 0x080808192b080819UL,
    0x080808192b081908UL, 0x080808192b190808UL, 0x080808192b19082bUL, 0x080808192b191919UL,
    0x080808192b2b0819UL, 0x080808192b2b1908UL, 0x0808082b08080808UL, 0x0808082b0808082bUL,
    0x0808082b08081919UL, 0x0808082b08082b08UL, 0x0808082b08190819UL, 0x0808082b08191908UL,
    0x0808082b082b0808UL, 0x0808082b082b2b2bUL, 0x0808082b19080819UL, 0x0808082b19081908UL,
    0x0808082b1908192bUL, 0x0808082b19082b19UL, 0x0808082b19190808UL, 0x0808082b19191919UL,
    0x0808082b2b080808UL, 0x0808082b2b081919UL, 0x0808082b2b082b2bUL, 0x0808082b2b191908UL,
    0x0808082b2b2b082bUL, 0x0808190808080819UL, 0x0808190808081908UL, 0x080819080808192bUL,
    0x0808190808082b19UL, 0x0808190808190808UL, 0x080819080819082bUL, 0x0808190808191919UL,
    0x0808190808192b08UL, 0x08081908082b0819UL, 0x08081908082b1908UL, 0x08081908082b192bUL,
    0x08081908082b2b19UL, 0x0808190819080808UL, 0x080819081908082bUL, 0x0808190819081919UL,
    0x0808190819082b08UL, 0x0808190819082b2bUL, 0x0808190819190819UL, 0x0808190819191908UL,
    0x080819081919192bUL, 0x0808190819192b19UL, 0x08081908192b0808UL, 0x08081908192b082bUL,
    0x08081908192b1919UL, 0x080819082b080819UL, 0x080819082b081908UL, 0x080819082b08192bUL,
    0x080819082b082b19UL, 0x080819082b190808UL, 0x080819082b191919UL, 0x080819082b192b08UL,
    0x080819082b2b0819UL, 0x080819082b2b1908UL, 0x0808191908080808UL, 0x080819190808082bUL,
    0x0808191908081919UL, 0x0808191908082b08UL, 0x0808191908082b2bUL, 0x0808191908190819UL,
    0x0808191908191908UL, 0x080819190819192bUL, 0x0808191908192b19UL, 0x08081919082b0808UL,
    0x08081919082b1919UL, 0x08081919082b2b08UL, 0x0808191919080819UL, 0x0808191919081908UL,
    0x080819191908192bUL, 0x0808191919082b19UL, 0x0808191919190808UL, 0x080819191919082bUL,
    0x0808191919191919UL, 0x0808191919192b08UL, 0x08081919192b0819UL, 0x08081919192b1908UL,
    0x080819192b080808UL, 0x080819192b08082bUL, 0x080819192b081919UL, 0x080819192b082b08UL,
    0x080819192b190819UL, 0x080819192b191908UL, 0x080819192b2b0808UL, 0x0808192b08080819UL,
    0x0808192b08081908UL, 0x0808192b0808192bUL, 0x0808192b08082b19UL, 0x0808192b08190808UL,
    0x0808192b08191919UL, 0x0808192b19080808UL, 0x0808192b19081919UL, 0x0808192b19082b08UL,
    0x0808192b19190819UL, 0x0808192b19191908UL, 0x0808192b192b0808UL, 0x0808192b2b080819UL,
    0x0808192b2b081908UL, 0x0808192b2b190808UL, 0x08082b0808080808UL, 0x08082b080808082bUL,
    0x08082b0808081919UL, 0x08082b0808082b08UL, 0x08082b0808190819UL, 0x08082b0808191908UL,
    0x08082b080819192bUL, 0x08082b0808192b19UL, 0x08082b08082b0808UL, 0x08082b08082b1919UL,
    0x08082b08082b2b2bUL, 0x08082b0819080819UL, 0x08082b0819081908UL, 0x08082b081908192bUL,
    0x08082b0819082b19UL, 0x08082b0819190808UL, 0x08082b081919082bUL, 0x08082b0819191919UL,
    0x08082b0819192b08UL, 0x08082b08192b0819UL, 0x08082b08192b1908UL, 0x08082b082b080808UL,
    0x08082b082b081919UL, 0x08082b082b191908UL, 0x08082b082b2b2b2bUL, 0x08082b1908080819UL,
    0x08082b1908081908UL, 0x08082b1908190808UL, 0x08082b190819082bUL, 0x08082b1908191919UL,
    0x08082b1908192b08UL, 0x08082b19082b0819UL, 0x08082b1919080808UL, 0x08082b1919081919UL,
    0x08082b1919082b08UL, 0x08082b1919190819UL, 0x08082b1919191908UL, 0x08082b19192b0808UL,
    0x08082b192b080819UL, 0x08082b192b190808UL, 0x08082b2b08080808UL, 0x08082b2b08190819UL,
    0x08082b2b08191908UL, 0x08082b2b082b082bUL, 0x08082b2b082b2b08UL, 0x08082b2b082b2b2bUL,
    0x08082b2b19190808UL, 0x08082b2b2b192b19UL, 0x0819080808080819UL, 0x0819080808081908UL,
    0x081908080808192bUL, 0x0819080808082b19UL, 0x0819080808190808UL, 0x081908080819082bUL,
    0x0819080808191919UL, 0x0819080808192b08UL, 0x08190808082b0819UL, 0x08190808082b1908UL,
    0x08190808082b192bUL, 0x0819080819080808UL, 0x081908081908082bUL, 0x0819080819081919UL,
    0x0819080819082b08UL, 0x0819080819190819UL, 0x0819080819191908UL, 0x081908081919192bUL,
    0x0819080819192b19UL, 0x08190808192b0808UL, 0x08190808192b082bUL, 0x08190808192b1919UL,
    0x08190808192b2b08UL, 0x081908082b080819UL, 0x081908082b081908UL, 0x081908082b08192bUL,
    0x081908082b190808UL, 0x081908082b191919UL, 0x081908082b192b08UL, 0x081908082b2b0819UL,
    0x081908082b2b1908UL, 0x0819081908080808UL, 0x081908190808082bUL, 0x0819081908081919UL,
    0x0819081908082b08UL, 0x0819081908082b2bUL, 0x0819081908190819UL, 0x0819081908191908UL,
    0x081908190819192bUL, 0x0819081908192b19UL, 0x08190819082b0808UL, 0x08190819082b082bUL,
    0x08190819082b1919UL, 0x08190819082b2b08UL, 0x0819081919080819UL, 0x0819081919081908UL,
    0x081908191908192bUL, 0x0819081919082b19UL, 0x0819081919190808UL, 0x081908191919082bUL,
    0x0819081919191919UL, 0x0819081919192b08UL, 0x08190819192b0819UL, 0x08190819192b1908UL,
    0x081908192b080808UL, 0x081908192b08082bUL, 0x081908192b081919UL, 0x081908192b082b08UL,
    0x081908192b190819UL, 0x081908192b191908UL, 0x0819082b08080819UL, 0x0819082b08081908UL,
    0x0819082b08082b19UL, 0x0819082b08190808UL, 0x0819082b08191919UL, 0x0819082b082b0819UL,
    0x0819082b082b1908UL, 0x0819082b19080808UL, 0x0819082b19081919UL, 0x0819082b19190819UL,
    0x0819082b19191908UL, 0x0819082b2b080819UL, 0x0819082b2b081908UL, 0x0819082b2b190808UL,
    0x0819190808080808UL, 0x081919080808082bUL, 0x0819190808081919UL, 0x0819190808082b08UL,
    0x0819190808190819UL, 0x0819190808191908UL, 0x081919080819192bUL, 0x0819190808192b19UL,
    0x08191908082b0808UL, 0x08191908082b1919UL, 0x08191908082b2b08UL, 0x0819190819080819UL,
    0x0819190819081908UL, 0x081919081908192bUL, 0x0819190819082b19UL, 0x0819190819190808UL,
    0x081919081919082bUL, 0x0819190819191919UL, 0x0819190819192b08UL, 0x08191908192b0819UL,
    0x08191908192b1908UL, 0x081919082b080808UL, 0x081919082b08082bUL, 0x081919082b081919UL,
    0x081919082b082b08UL, 0x081919082b190819UL, 0x081919082b191908UL, 0x081919082b2b0808UL,
    0x0819191908080819UL, 0x0819191908081908UL, 0x081919190808192bUL, 0x0819191908082b19UL,
    0x0819191908190808UL, 0x081919190819082bUL, 0x0819191908191919UL, 0x0819191908192b08UL,
    0x08191919082b0819UL, 0x08191919082b1908UL, 0x0819191919080808UL, 0x081919191908082bUL,
    0x0819191919081919UL, 0x0819191919082b08UL, 0x0819191919190819UL, 0x0819191919191908UL,
    0x08191919192b0808UL, 0x081919192b080819UL, 0x081919192b081908UL, 0x081919192b190808UL,
    0x0819192b08080808UL, 0x0819192b08081919UL, 0x0819192b08082b08UL, 0x0819192b08190819UL,
    0x0819192b08191908UL, 0x0819192b082b0808UL, 0x0819192b19080819UL, 0x0819192b19081908UL,
    0x0819192b19190808UL, 0x0819192b2b080808UL, 0x0819192b2b2b2b2bUL, 0x08192b0808080819UL,
    0x08192b0808081908UL, 0x08192b080808192bUL, 0x08192b0808082b19UL, 0x08192b0808190808UL,
    0x08192b0808191919UL, 0x08192b0808192b08UL, 0x08192b08082b0819UL, 0x08192b0819080808UL,
    0x08192b081908082bUL, 0x08192b0819081919UL, 0x08192b0819082b08UL, 0x08192b0819190819UL,
    0x08192b0819191908UL, 0x08192b08192b0808UL, 0x08192b082b080819UL, 0x08192b082b081908UL,
    0x08192b1908080808UL, 0x08192b190808082bUL, 0x08192b1908081919UL, 0x08192b1908082b08UL,
    0x08192b1908190819UL, 0x08192b1908191908UL, 0x08192b19082b0808UL, 0x08192b1919080819UL,
    0x08192b1919081908UL, 0x08192b1919190808UL, 0x08192b19192b2b19UL, 0x08192b192b2b082bUL,
    0x08192b2b08081908UL, 0x08192b2b08190808UL, 0x08192b2b19080808UL, 0x08192b2b1919192bUL,
    0x082b080808080808UL, 0x082b08080808082bUL, 0x082b080808081919UL, 0x082b080808082b08UL,
    0x082b080808190819UL, 0x082b080808191908UL, 0x082b08080819192bUL, 0x082b080808192b19UL,
    0x082b0808082b0808UL, 0x082b0808082b1919UL, 0x082b0808082b2b2bUL, 0x082b080819080819UL,
    0x082b080819081908UL, 0x082b080819190808UL, 0x082b08081919082bUL, 0x082b080819191919UL,
    0x082b0808192b1908UL, 0x082b08082b080808UL, 0x082b08082b082b2bUL, 0x082b08082b191908UL,
    0x082b08082b2b2b2bUL, 0x082b081908080819UL, 0x082b081908081908UL, 0x082b081908190808UL,
    0x082b08190819082bUL, 0x082b081908191919UL, 0x082b0819082b0819UL, 0x082b081919080808UL,
    0x082b08191908082bUL, 0x082b081919081919UL, 0x082b081919190819UL, 0x082b081919191908UL,
    0x082b0819192b0808UL, 0x082b08192b080819UL, 0x082b08192b081908UL, 0x082b08192b190808UL,
    0x082b082b08080808UL, 0x082b082b08082b2bUL, 0x082b082b082b082bUL, 0x082b082b082b2b08UL,
    0x082b082b082b2b2bUL, 0x082b082b19081908UL, 0x082b082b19190808UL, 0x082b082b2b082b08UL,
    0x082b082b2b082b2bUL, 0x082b082b2b2b2b08UL, 0x082b190808080819UL, 0x082b190808081908UL,
    0x082b19080808192bUL, 0x082b190808082b19UL, 0x082b190808190808UL, 0x082b190808191919UL,
    0x082b190808192b08UL, 0x082b1908082b0819UL, 0x082b1908082b1908UL, 0x082b190819080808UL,
    0x082b19081908082bUL, 0x082b190819081919UL, 0x082b190819082b08UL, 0x082b190819190819UL,
    0x082b190819191908UL, 0x082b1908192b0808UL, 0x082b19082b080819UL, 0x082b19082b081908UL,
    0x082b19082b190808UL, 0x082b191908080808UL, 0x082b191908081919UL, 0x082b191908082b08UL,
    0x082b191908190819UL, 0x082b191908191908UL, 0x082b1919082b0808UL, 0x082b191919080819UL,
    0x082b191919081908UL, 0x082b191919190808UL, 0x082b1919192b192bUL, 0x082b19192b080808UL,
    0x082b192b08080819UL, 0x082b192b08081908UL, 0x082b192b08190808UL, 0x082b192b19080808UL,
    0x082b192b19192b19UL, 0x082b2b0808080808UL, 0x082b2b0808081919UL, 0x082b2b0808190819UL,
    0x082b2b0808191908UL, 0x082b2b0819080819UL, 0x082b2b0819081908UL, 0x082b2b0819190808UL,
    0x082b2b082b082b2bUL, 0x082b2b082b2b2b2bUL, 0x082b2b1908080819UL, 0x082b2b1908081908UL,
    0x082b2b1908190808UL, 0x082b2b192b191919UL, 0x082b2b2b08082b2bUL, 0x082b2b2b082b082bUL,
    0x082b2b2b192b1908UL, 0x082b2b2b2b082b08UL, 0x082b2b2b2b082b2bUL, 0x1908080808080819UL,
    0x1908080808081908UL, 0x190808080808192bUL, 0x1908080808082b19UL, 0x1908080808190808UL,
    0x190808080819082bUL, 0x1908080808191919UL, 0x1908080808192b08UL, 0x1908080808192b2bUL,
    0x19080808082b0819UL, 0x19080808082b1908UL, 0x19080808082b192bUL, 0x1908080819080808UL,
    0x190808081908082bUL, 0x1908080819081919UL, 0x1908080819082b08UL, 0x1908080819082b2bUL,
    0x1908080819190819UL, 0x1908080819191908UL, 0x190808081919192bUL, 0x1908080819192b19UL,
    0x19080808192b0808UL, 0x19080808192b082bUL, 0x19080808192b1919UL, 0x190808082b080819UL,
    0x190808082b081908UL, 0x190808082b190808UL, 0x190808082b191919UL, 0x190808082b192b08UL,
    0x190808082b2b0819UL, 0x190808082b2b1908UL, 0x1908081908080808UL, 0x190808190808082bUL,
    0x1908081908081919UL, 0x1908081908082b08UL, 0x1908081908190819UL, 0x1908081908191908UL,
    0x190808190819192bUL, 0x1908081908192b19UL, 0x19080819082b0808UL, 0x19080819082b082bUL,
    0x19080819082b1919UL, 0x1908081919080819UL, 0x1908081919081908UL, 0x190808191908192bUL,
    0x1908081919082b19UL, 0x1908081919190808UL, 0x190808191919082bUL, 0x1908081919191919UL,
    0x1908081919192b08UL, 0x19080819192b0819UL, 0x19080819192b1908UL, 0x190808192b080808UL,
    0x190808192b08082bUL, 0x190808192b081919UL, 0x190808192b082b08UL, 0x190808192b190819UL,
    0x190808192b191908UL, 0x190808192b2b0808UL, 0x1908082b08080819UL, 0x1908082b08081908UL,
    0x1908082b08190808UL, 0x1908082b0819082bUL, 0x1908082b08191919UL, 0x1908082b08192b08UL,
    0x1908082b082b1908UL, 0x1908082b19080808UL, 0x1908082b19081919UL, 0x1908082b19082b08UL,
    0x1908082b19190819UL, 0x1908082b19191908UL, 0x1908082b192b0808UL, 0x1908082b2b080819UL,
    0x1908082b2b081908UL, 0x1908190808080808UL, 0x190819080808082bUL, 0x1908190808081919UL,
    0x1908190808082b08UL, 0x1908190808082b2bUL, 0x1908190808190819UL, 0x1908190808191908UL,
    0x190819080819192bUL, 0x1908190808192b19UL, 0x19081908082b0808UL, 0x19081908082b082bUL,
    0x19081908082b1919UL, 0x19081908082b2b08UL, 0x1908190819080819UL, 0x1908190819081908UL,
    0x190819081908192bUL, 0x1908190819082b19UL, 0x1908190819190808UL, 0x190819081919082bUL,
    0x1908190819191919UL, 0x1908190819192b08UL, 0x19081908192b0819UL, 0x19081908192b1908UL,
    0x190819082b080808UL, 0x190819082b08082bUL, 0x190819082b081919UL, 0x190819082b082b08UL,
    0x190819082b190819UL, 0x190819082b191908UL, 0x190819082b2b0808UL, 0x1908191908080819UL,
    0x1908191908081908UL, 0x190819190808192bUL, 0x1908191908082b19UL, 0x1908191908190808UL,
    0x190819190819082bUL, 0x1908191908191919UL, 0x1908191908192b08UL, 0x19081919082b0819UL,
    0x19081919082b1908UL, 0x1908191919080808UL, 0x190819191908082bUL, 0x1908191919081919UL,
    0x1908191919082b08UL, 0x1908191919190819UL, 0x1908191919191908UL, 0x19081919192b0808UL,
    0x19081919192b2b2bUL, 0x190819192b080819UL, 0x190819192b081908UL, 0x190819192b190808UL,
    0x1908192b08080808UL, 0x1908192b0808082bUL, 0x1908192b08081919UL, 0x1908192b08082b08UL,
    0x1908192b08190819UL, 0x1908192b08191908UL, 0x1908192b082b0808UL, 0x1908192b19080819UL,
    0x1908192b19081908UL, 0x1908192b19190808UL, 0x1908192b2b080808UL, 0x1908192b2b2b1919UL,
    0x19082b0808080819UL, 0x19082b0808081908UL, 0x19082b0808082b19UL, 0x19082b0808190808UL,
    0x19082b080819082bUL, 0x19082b0808191919UL, 0x19082b0808192b08UL, 0x19082b08082b0819UL,
    0x19082b08082b1908UL, 0x19082b0819080808UL, 0x19082b081908082bUL, 0x19082b0819081919UL,
    0x19082b0819082b08UL, 0x19082b0819190819UL, 0x19082b0819191908UL, 0x19082b08192b0808UL,
    0x19082b082b081908UL, 0x19082b082b190808UL, 0x19082b1908080808UL, 0x19082b190808082bUL,
    0x19082b1908081919UL, 0x19082b1908082b08UL, 0x19082b1908190819UL, 0x19082b1908191908UL,
    0x19082b19082b0808UL, 0x19082b1919080819UL, 0x19082b1919081908UL, 0x19082b1919190808UL,
    0x19082b192b080808UL, 0x19082b192b19192bUL, 0x19082b2b08080819UL, 0x19082b2b08081908UL,
    0x19082b2b08190808UL, 0x19082b2b19080808UL, 0x1919080808080808UL, 0x191908080808082bUL,
    0x1919080808081919UL, 0x1919080808082b08UL, 0x1919080808190819UL, 0x1919080808191908UL,
    0x191908080819192bUL, 0x1919080808192b19UL, 0x19190808082b0808UL, 0x19190808082b082bUL,
    0x19190808082b1919UL, 0x19190808082b2b08UL, 0x1919080819080819UL, 0x1919080819081908UL,
    0x191908081908192bUL, 0x1919080819082b19UL, 0x1919080819190808UL, 0x191908081919082bUL,
    0x1919080819191919UL, 0x1919080819192b08UL, 0x19190808192b0819UL, 0x19190808192b1908UL,
    0x191908082b080808UL, 0x191908082b08082bUL, 0x191908082b081919UL, 0x191908082b082b08UL,
    0x191908082b190819UL, 0x191908082b191908UL, 0x1919081908080819UL, 0x1919081908081908UL,
    0x191908190808192bUL, 0x1919081908082b19UL, 0x1919081908190808UL, 0x191908190819082bUL,
    0x1919081908191919UL, 0x1919081908192b08UL, 0x19190819082b0819UL, 0x19190819082b1908UL,
    0x1919081919080808UL, 0x191908191908082bUL, 0x1919081919081919UL, 0x1919081919082b08UL,
    0x1919081919190819UL, 0x1919081919191908UL, 0x19190819192b0808UL, 0x191908192b080819UL,
    0x191908192b081908UL, 0x191908192b190808UL, 0x1919082b08080808UL, 0x1919082b08081919UL,
    0x1919082b08082b08UL, 0x1919082b08190819UL, 0x1919082b08191908UL, 0x1919082b082b0808UL,
    0x1919082b19080819UL, 0x1919082b19081908UL, 0x1919082b19190808UL, 0x1919082b192b2b19UL,
    0x1919082b2b080808UL, 0x1919190808080819UL, 0x1919190808081908UL, 0x191919080808192bUL,
    0x1919190808082b19UL, 0x1919190808190808UL, 0x191919080819082bUL, 0x1919190808191919UL,
    0x1919190808192b08UL, 0x19191908082b0819UL, 0x19191908082b1908UL, 0x1919190819080808UL,
    0x191919081908082bUL, 0x1919190819081919UL, 0x1919190819082b08UL, 0x1919190819190819UL,
    0x1919190819191908UL, 0x19191908192b0808UL, 0x191919082b080819UL, 0x191919082b081908UL,
    0x191919082b190808UL, 0x1919191908080808UL, 0x191919190808082bUL, 0x1919191908081919UL,
    0x1919191908082b08UL, 0x1919191908190819UL, 0x1919191908191908UL, 0x19191919082b0808UL,
    0x1919191919080819UL, 0x1919191919081908UL, 0x1919191919190808UL, 0x191919192b080808UL,
    0x1919192b08080819UL, 0x1919192b08081908UL, 0x1919192b08190808UL, 0x1919192b082b192bUL,
    0x1919192b19080808UL, 0x19192b0808080808UL, 0x19192b080808082bUL, 0x19192b0808081919UL,
    0x19192b0808082b08UL, 0x19192b0808190819UL, 0x19192b0808191908UL, 0x19192b08082b0808UL,
    0x19192b0819080819UL, 0x19192b0819081908UL, 0x19192b0819190808UL, 0x19192b0819192b2bUL,
    0x19192b082b080808UL, 0x19192b1908080819UL, 0x19192b1908081908UL, 0x19192b1908190808UL,
    0x19192b1919080808UL, 0x19192b2b08080808UL, 0x19192b2b08192b19UL, 0x19192b2b2b081919UL,
    0x19192b2b2b2b2b08UL, 0x192b080808080819UL, 0x192b080808081908UL, 0x192b08080808192bUL,
    0x192b080808190808UL, 0x192b08080819082bUL, 0x192b080808191919UL, 0x192b080808192b08UL,
    0x192b0808082b0819UL, 0x192b0808082b1908UL, 0x192b080819080808UL, 0x192b080819081919UL,
    0x192b080819082b08UL, 0x192b080819190819UL, 0x192b080819191908UL, 0x192b0808192b0808UL,
    0x192b08082b081908UL, 0x192b08082b190808UL, 0x192b081908080808UL, 0x192b08190808082bUL,
    0x192b081908081919UL, 0x192b081908082b08UL, 0x192b081908190819UL, 0x192b081908191908UL,
    0x192b0819082b0808UL, 0x192b081919080819UL, 0x192b081919081908UL, 0x192b081919190808UL,
    0x192b08192b080808UL, 0x192b08192b192b19UL, 0x192b082b08081908UL, 0x192b082b08190808UL,
    0x192b082b19080808UL, 0x192b082b1919192bUL, 0x192b082b2b2b0819UL, 0x192b190808080808UL,
    0x192b190808081919UL, 0x192b190808082b08UL, 0x192b190808190819UL, 0x192b190808191908UL,
    0x192b1908082b0808UL, 0x192b190819080819UL, 0x192b190819081908UL, 0x192b190819190808UL,
    0x192b19082b080808UL, 0x192b191908080819UL, 0x192b191908081908UL, 0x192b191908190808UL,
    0x192b191919080808UL, 0x192b191919082b2bUL, 0x192b1919192b2b08UL, 0x192b19192b19082bUL,
    0x192b192b08080808UL, 0x192b192b2b191908UL, 0x192b2b0808080819UL, 0x192b2b0808081908UL,
    0x192b2b0808190808UL, 0x192b2b08192b1919UL, 0x192b2b082b192b08UL, 0x192b2b1908080808UL,
    0x192b2b19082b2b2bUL, 0x192b2b2b1908082bUL, 0x192b2b2b2b2b0819UL, 0x2b08080808080808UL,
    0x2b0808080808082bUL, 0x2b08080808081919UL, 0x2b08080808082b08UL, 0x2b08080808190819UL,
    0x2b08080808191908UL, 0x2b08080808192b19UL, 0x2b080808082b0808UL, 0x2b080808082b1919UL,
    0x2b08080819080819UL, 0x2b08080819081908UL, 0x2b08080819190808UL, 0x2b0808081919082bUL,
    0x2b08080819191919UL, 0x2b08080819192b08UL, 0x2b080808192b0819UL, 0x2b0808082b080808UL,
    0x2b0808082b081919UL, 0x2b0808082b190819UL, 0x2b0808082b191908UL, 0x2b08081908080819UL,
    0x2b08081908081908UL, 0x2b08081908082b19UL, 0x2b08081908190808UL, 0x2b0808190819082bUL,
    0x2b08081908191919UL, 0x2b08081908192b08UL, 0x2b080819082b0819UL, 0x2b080819082b1908UL,
    0x2b08081919080808UL, 0x2b0808191908082bUL, 0x2b08081919081919UL, 0x2b08081919082b08UL,
    0x2b08081919190819UL, 0x2b08081919191908UL, 0x2b0808192b080819UL, 0x2b0808192b081908UL,
    0x2b0808192b190808UL, 0x2b0808192b2b2b19UL, 0x2b08082b08080808UL, 0x2b08082b08081919UL,
    0x2b08082b08082b2bUL, 0x2b08082b08190819UL, 0x2b08082b08191908UL, 0x2b08082b19080819UL,
    0x2b08082b19081908UL, 0x2b08082b19190808UL, 0x2b08190808080819UL, 0x2b08190808081908UL,
    0x2b0819080808192bUL, 0x2b08190808082b19UL, 0x2b08190808190808UL, 0x2b0819080819082bUL,
    0x2b08190808191919UL, 0x2b08190808192b08UL, 0x2b081908082b0819UL, 0x2b08190819080808UL,
    0x2b0819081908082bUL, 0x2b08190819081919UL, 0x2b08190819082b08UL, 0x2b08190819190819UL,
    0x2b08190819191908UL, 0x2b081908192b0808UL, 0x2b0819082b080819UL, 0x2b0819082b081908UL,
    0x2b0819082b190808UL, 0x2b08191908080808UL, 0x2b0819190808082bUL, 0x2b08191908081919UL,
    0x2b08191908082b08UL, 0x2b08191908190819UL, 0x2b08191908191908UL, 0x2b081919082b0808UL,
    0x2b08191919080819UL, 0x2b08191919081908UL, 0x2b08191919190808UL, 0x2b0819192b080808UL,
    0x2b0819192b082b2bUL, 0x2b08192b08080819UL, 0x2b08192b08081908UL, 0x2b08192b08190808UL,
    0x2b08192b082b2b19UL, 0x2b08192b19080808UL, 0x2b082b0808080808UL, 0x2b082b0808081919UL,
    0x2b082b0808190819UL, 0x2b082b0808191908UL, 0x2b082b0819080819UL, 0x2b082b0819081908UL,
    0x2b082b0819190808UL, 0x2b082b082b2b082bUL, 0x2b082b1908080819UL, 0x2b082b1908081908UL,
    0x2b082b1919080808UL, 0x2b082b19192b1919UL, 0x2b082b2b082b082bUL, 0x2b082b2b19192b08UL,
    0x2b082b2b19192b2bUL, 0x2b082b2b2b08082bUL, 0x2b082b2b2b2b082bUL, 0x2b19080808080819UL,
    0x2b19080808081908UL, 0x2b19080808082b19UL, 0x2b19080808190808UL, 0x2b1908080819082bUL,
    0x2b19080808191919UL, 0x2b19080808192b08UL, 0x2b190808082b1908UL, 0x2b19080819080808UL,
    0x2b1908081908082bUL, 0x2b19080819081919UL, 0x2b19080819082b08UL, 0x2b19080819190819UL,
    0x2b19080819191908UL, 0x2b190808192b0808UL, 0x2b1908082b080819UL, 0x2b1908082b081908UL,
    0x2b1908082b190808UL, 0x2b19081908080808UL, 0x2b19081908081919UL, 0x2b19081908190819UL,
    0x2b19081908191908UL, 0x2b19081919080819UL, 0x2b19081919081908UL, 0x2b19081919190808UL,
    0x2b19081919192b2bUL, 0x2b19082b08080819UL, 0x2b19082b08081908UL, 0x2b19082b08190808UL,
    0x2b19082b19080808UL, 0x2b19082b2b2b192bUL, 0x2b19190808080808UL, 0x2b1919080808082bUL,
    0x2b19190808081919UL, 0x2b19190808082b08UL, 0x2b19190808190819UL, 0x2b19190808191908UL,
    0x2b191908082b0808UL, 0x2b19190819080819UL, 0x2b19190819081908UL, 0x2b19190819190808UL,
    0x2b1919082b080808UL, 0x2b1919082b19192bUL, 0x2b19191908080819UL, 0x2b19191908081908UL,
    0x2b19191908190808UL, 0x2b19191919080808UL, 0x2b1919192b192b08UL, 0x2b1919192b2b0819UL,
    0x2b19192b08080808UL, 0x2b19192b1908192bUL, 0x2b19192b192b1908UL, 0x2b192b0808080819UL,
    0x2b192b0808081908UL, 0x2b192b0808190808UL, 0x2b192b08082b192bUL, 0x2b192b0819080808UL,
    0x2b192b082b2b2b19UL, 0x2b192b1908080808UL, 0x2b192b1919082b19UL, 0x2b192b191919082bUL,
    0x2b192b2b2b190808UL, 0x2b2b080808080808UL, 0x2b2b080808081919UL, 0x2b2b080808082b2bUL,
    0x2b2b080808191908UL, 0x2b2b0808082b082bUL, 0x2b2b0808082b2b2bUL, 0x2b2b080819080819UL,
    0x2b2b080819081908UL, 0x2b2b080819190808UL, 0x2b2b08082b2b082bUL, 0x2b2b08082b2b2b2bUL,
    0x2b2b081919080808UL, 0x2b2b0819192b1919UL, 0x2b2b082b0808082bUL, 0x2b2b082b08082b2bUL,
    0x2b2b082b082b082bUL, 0x2b2b082b082b2b08UL, 0x2b2b082b082b2b2bUL, 0x2b2b082b2b08082bUL,
    0x2b2b082b2b082b08UL, 0x2b2b082b2b082b2bUL, 0x2b2b082b2b2b2b08UL, 0x2b2b190808080819UL,
    0x2b2b190808081908UL, 0x2b2b190808190808UL, 0x2b2b190819080808UL, 0x2b2b19082b082b19UL,
    0x2b2b19082b2b1908UL, 0x2b2b191908080808UL, 0x2b2b191908192b19UL, 0x2b2b192b19190819UL,
    0x2b2b2b0808082b2bUL, 0x2b2b2b08082b2b08UL, 0x2b2b2b082b2b082bUL, 0x2b2b2b1919191908UL,
    0x2b2b2b192b08192bUL, 0x2b2b2b2b08082b08UL, 0x2b2b2b2b08082b2bUL, 0x2b2b2b2b082b0808UL,
    0x2b2b2b2b082b082bUL, 0x2b2b2b2b082b2b08UL, 0x2b2b2b2b2b082b08UL, 0x2b2b2b2b2b2b2b2bUL,
};

constant uint q4_iq1s_grid[2048] = {
    0x00000000u, 0x00000002u, 0x00000101u, 0x00000200u, 0x00000202u, 0x00010001u, 0x00010101u, 0x00020000u,
    0x00020002u, 0x00020200u, 0x00020202u, 0x01000101u, 0x01010001u, 0x01010100u, 0x01010102u, 0x01020101u,
    0x02000000u, 0x02000002u, 0x02000200u, 0x02000202u, 0x02010101u, 0x02020000u, 0x02020002u, 0x02020200u,
    0x02020202u, 0x00000110u, 0x00000111u, 0x00010011u, 0x00010110u, 0x00010112u, 0x00010211u, 0x00010212u,
    0x00020111u, 0x01000011u, 0x01000112u, 0x01000211u, 0x01010012u, 0x01010111u, 0x01010212u, 0x01020011u,
    0x01020110u, 0x01020112u, 0x01020210u, 0x02000111u, 0x02010011u, 0x02010110u, 0x02010112u, 0x02020111u,
    0x00000020u, 0x00000022u, 0x00000220u, 0x00000222u, 0x00010121u, 0x00020020u, 0x00020022u, 0x00020220u,
    0x00020222u, 0x01000121u, 0x01010021u, 0x01010221u, 0x01020120u, 0x01020221u, 0x02000020u, 0x02000022u,
    0x02000220u, 0x02000222u, 0x02010021u, 0x02010121u, 0x02010221u, 0x02020020u, 0x02020022u, 0x02020220u,
    0x02020222u, 0x00011001u, 0x00011100u, 0x00011102u, 0x00021101u, 0x01001001u, 0x01001201u, 0x01011101u,
    0x01011202u, 0x01021100u, 0x01021101u, 0x02011001u, 0x02011201u, 0x02021101u, 0x00001011u, 0x00001110u,
    0x00001111u, 0x00001112u, 0x00011111u, 0x00011210u, 0x00011212u, 0x00021211u, 0x01001010u, 0x01001111u,
    0x01001212u, 0x01011010u, 0x01011011u, 0x01011110u, 0x01011111u, 0x01011112u, 0x01011211u, 0x01021010u,
    0x01021012u, 0x01021111u, 0x01021210u, 0x01021212u, 0x02001011u, 0x02011011u, 0x02011111u, 0x02011210u,
    0x02011212u, 0x02021011u, 0x02021110u, 0x02021111u, 0x02021112u, 0x02021211u, 0x00011120u, 0x00011221u,
    0x01001021u, 0x01001120u, 0x01011020u, 0x01011022u, 0x01011121u, 0x01011220u, 0x01021020u, 0x01021021u,
    0x01021122u, 0x01021221u, 0x02001121u, 0x02011021u, 0x02011120u, 0x02011221u, 0x00002000u, 0x00002002u,
    0x00002200u, 0x00002202u, 0x00012101u, 0x00022000u, 0x00022002u, 0x00022200u, 0x00022202u, 0x01002101u,
    0x01012001u, 0x01012102u, 0x01022101u, 0x02002000u, 0x02002002u, 0x02002200u, 0x02002202u, 0x02012101u,
    0x02022000u, 0x02022002u, 0x02022200u, 0x02022202u, 0x00002111u, 0x00012011u, 0x00012110u, 0x00012211u,
    0x00022110u, 0x00022111u, 0x01002011u, 0x01012010u, 0x01012011u, 0x01012111u, 0x01022011u, 0x01022110u,
    0x01022211u, 0x02012011u, 0x02012110u, 0x02012112u, 0x02012211u, 0x02022111u, 0x00002020u, 0x00002022u,
    0x00002220u, 0x00002222u, 0x00012121u, 0x00022020u, 0x00022022u, 0x00022220u, 0x00022222u, 0x01002121u,
    0x01012021u, 0x01012221u, 0x01022021u, 0x01022121u, 0x02002020u, 0x02002022u, 0x02002121u, 0x02002220u,
    0x02002222u, 0x02012121u, 0x02022020u, 0x02022022u, 0x02022220u, 0x02022222u, 0x00110000u, 0x00110001u,
    0x00110100u, 0x00110201u, 0x00120100u, 0x00120101u, 0x01100001u, 0x01100100u, 0x01110000u, 0x01110101u,
    0x01110200u, 0x01120001u, 0x01120100u, 0x01120101u, 0x01120201u, 0x02110001u, 0x02110100u, 0x02110102u,
    0x02120001u, 0x02120101u, 0x00100011u, 0x00100110u, 0x00100112u, 0x00100211u, 0x00110010u, 0x00110012u,
    0x00110111u, 0x00110210u, 0x00120011u, 0x00120110u, 0x00120211u, 0x01100111u, 0x01100212u, 0x01110010u,
    0x01110011u, 0x01110012u, 0x01110110u, 0x01110111u, 0x01110112u, 0x01110211u, 0x01120010u, 0x01120111u,
    0x02100110u, 0x02110012u, 0x02110111u, 0x02120011u, 0x02120110u, 0x00110021u, 0x00110120u, 0x00110122u,
    0x00120121u, 0x01100020u, 0x01100122u, 0x01100221u, 0x01110022u, 0x01110121u, 0x01110220u, 0x01110222u,
    0x01120120u, 0x01120122u, 0x02100121u, 0x02110021u, 0x02110120u, 0x02110122u, 0x02120121u, 0x00101001u,
    0x00101102u, 0x00101201u, 0x00111100u, 0x00111101u, 0x00111200u, 0x00111201u, 0x00121001u, 0x00121102u,
    0x01101001u, 0x01101101u, 0x01101102u, 0x01101200u, 0x01101202u, 0x01111001u, 0x01111100u, 0x01111101u,
    0x01111102u, 0x01111201u, 0x01121002u, 0x01121101u, 0x01121200u, 0x02101100u, 0x02101201u, 0x02111000u,
    0x02111100u, 0x02111101u, 0x02111200u, 0x02111201u, 0x02111202u, 0x02121001u, 0x02121100u, 0x02121101u,
    0x02121201u, 0x00101012u, 0x00101111u, 0x00101212u, 0x00111011u, 0x00111110u, 0x00111111u, 0x00111112u,
    0x00111211u, 0x00121010u, 0x00121012u, 0x00121111u, 0x00121210u, 0x00121212u, 0x01101011u, 0x01101110u,
    0x01101111u, 0x01101112u, 0x01111011u, 0x01111012u, 0x01111110u, 0x01111111u, 0x01111112u, 0x01111211u,
    0x01111212u, 0x01121011u, 0x01121110u, 0x01121111u, 0x01121112u, 0x01121211u, 0x02101010u, 0x02101012u,
    0x02101110u, 0x02101111u, 0x02101210u, 0x02101212u, 0x02111010u, 0x02111011u, 0x02111110u, 0x02111111u,
    0x02111112u, 0x02111211u, 0x02111212u, 0x02121010u, 0x02121012u, 0x02121111u, 0x00101021u, 0x00101120u,
    0x00101121u, 0x00101122u, 0x00111121u, 0x00111122u, 0x00111220u, 0x00111222u, 0x00121021u, 0x00121122u,
    0x01101020u, 0x01101022u, 0x01101120u, 0x01101121u, 0x01101220u, 0x01101222u, 0x01111021u, 0x01111121u,
    0x01111122u, 0x01111220u, 0x01111221u, 0x01121021u, 0x01121120u, 0x01121121u, 0x01121220u, 0x01121221u,
    0x01121222u, 0x02101122u, 0x02101222u, 0x02111022u, 0x02111121u, 0x02121120u, 0x02121221u, 0x00112001u,
    0x00112102u, 0x00122101u, 0x01102001u, 0x01102100u, 0x01102102u, 0x01102201u, 0x01112000u, 0x01112101u,
    0x01112200u, 0x01112202u, 0x01122000u, 0x01122001u, 0x01122100u, 0x01122102u, 0x01122201u, 0x02102101u,
    0x02112001u, 0x02112100u, 0x02122101u, 0x00112010u, 0x00112012u, 0x00112111u, 0x00112212u, 0x00122011u,
    0x00122111u, 0x01102012u, 0x01102110u, 0x01102111u, 0x01102210u, 0x01112011u, 0x01112110u, 0x01112111u,
    0x01112112u, 0x01112211u, 0x01112212u, 0x01122010u, 0x01122111u, 0x01122212u, 0x02102211u, 0x02112011u,
    0x02112012u, 0x02112111u, 0x02112210u, 0x02122011u, 0x02122112u, 0x02122211u, 0x00102221u, 0x00112122u,
    0x00122120u, 0x00122122u, 0x01102120u, 0x01102122u, 0x01102221u, 0x01112020u, 0x01112022u, 0x01112121u,
    0x01112220u, 0x01122021u, 0x01122122u, 0x01122221u, 0x02102121u, 0x02112021u, 0x02112122u, 0x02112222u,
    0x00200000u, 0x00200002u, 0x00200200u, 0x00200202u, 0x00210101u, 0x00220000u, 0x00220002u, 0x00220101u,
    0x00220200u, 0x00220202u, 0x01200101u, 0x01210001u, 0x01210201u, 0x01220001u, 0x01220101u, 0x02200000u,
    0x02200002u, 0x02200200u, 0x02200202u, 0x02210101u, 0x02220000u, 0x02220002u, 0x02220101u, 0x02220200u,
    0x02220202u, 0x00200111u, 0x00210011u, 0x00210110u, 0x00210211u, 0x00220111u, 0x01200012u, 0x01200110u,
    0x01200211u, 0x01210111u, 0x01210210u, 0x01210212u, 0x01220011u, 0x01220110u, 0x01220111u, 0x01220112u,
    0x02200111u, 0x02210010u, 0x02210112u, 0x02210211u, 0x02220111u, 0x00200021u, 0x00200220u, 0x00200222u,
    0x00210021u, 0x00210121u, 0x00220020u, 0x00220022u, 0x00220220u, 0x00220222u, 0x01200121u, 0x01210021u,
    0x01210122u, 0x01210221u, 0x01220121u, 0x02200021u, 0x02200220u, 0x02200222u, 0x02210021u, 0x02210121u,
    0x02220020u, 0x02220022u, 0x02220220u, 0x02220222u, 0x00201101u, 0x00211100u, 0x00211102u, 0x00211201u,
    0x00221101u, 0x01201100u, 0x01201101u, 0x01201102u, 0x01201201u, 0x01211002u, 0x01211101u, 0x01211200u,
    0x01211202u, 0x01221102u, 0x02201101u, 0x02211001u, 0x02211100u, 0x02211201u, 0x02221001u, 0x02221101u,
    0x00201211u, 0x00211111u, 0x00221011u, 0x00221211u, 0x01201010u, 0x01201111u, 0x01201210u, 0x01211011u,
    0x01211110u, 0x01211111u, 0x01211211u, 0x01221012u, 0x01221111u, 0x01221210u, 0x02201211u, 0x02211010u,
    0x02211110u, 0x02211111u, 0x02211210u, 0x02211212u, 0x02221011u, 0x02221110u, 0x02221112u, 0x02221211u,
    0x00201121u, 0x00211020u, 0x00211022u, 0x00211221u, 0x00221121u, 0x01201021u, 0x01201221u, 0x01211121u,
    0x01221020u, 0x01221021u, 0x01221221u, 0x02201120u, 0x02201122u, 0x02211020u, 0x02211222u, 0x00202000u,
    0x00202002u, 0x00202200u, 0x00202202u, 0x00212101u, 0x00222000u, 0x00222002u, 0x00222200u, 0x00222202u,
    0x01202101u, 0x01212001u, 0x01212100u, 0x01222101u, 0x02202000u, 0x02202002u, 0x02202200u, 0x02202202u,
    0x02222000u, 0x02222002u, 0x02222200u, 0x02222202u, 0x00202211u, 0x00212011u, 0x00212110u, 0x00212211u,
    0x00222111u, 0x01202112u, 0x01202211u, 0x01212012u, 0x01212111u, 0x01222011u, 0x01222110u, 0x01222112u,
    0x01222211u, 0x02202111u, 0x02212010u, 0x02212112u, 0x02212211u, 0x02222110u, 0x02222111u, 0x00202020u,
    0x00202022u, 0x00202220u, 0x00202222u, 0x00222020u, 0x00222022u, 0x00222220u, 0x00222222u, 0x01202121u,
    0x01212021u, 0x01212122u, 0x01212221u, 0x01222121u, 0x02202020u, 0x02202022u, 0x02202220u, 0x02202222u,
    0x02212121u, 0x02222020u, 0x02222022u, 0x02222220u, 0x02222222u, 0x10000101u, 0x10010001u, 0x10010102u,
    0x10020101u, 0x11000201u, 0x11010002u, 0x11010101u, 0x11010200u, 0x11010202u, 0x11020001u, 0x11020100u,
    0x11020102u, 0x12010100u, 0x12010201u, 0x12020001u, 0x12020102u, 0x10000010u, 0x10000011u, 0x10000110u,
    0x10000112u, 0x10000211u, 0x10010012u, 0x10010111u, 0x10010112u, 0x10010210u, 0x10010212u, 0x10020011u,
    0x10020112u, 0x10020211u, 0x11000111u, 0x11000210u, 0x11000212u, 0x11010011u, 0x11010110u, 0x11010111u,
    0x11010112u, 0x11010211u, 0x11010212u, 0x11020111u, 0x11020210u, 0x11020212u, 0x12000011u, 0x12000110u,
    0x12000112u, 0x12010010u, 0x12010012u, 0x12010111u, 0x12020010u, 0x12020011u, 0x12020012u, 0x10000121u,
    0x10010021u, 0x10010120u, 0x10010122u, 0x10020121u, 0x11000021u, 0x11010022u, 0x11010121u, 0x11010222u,
    0x11020120u, 0x11020221u, 0x12000221u, 0x12010120u, 0x12020121u, 0x10001001u, 0x10011101u, 0x10011201u,
    0x10021201u, 0x11001101u, 0x11001200u, 0x11001202u, 0x11011001u, 0x11011100u, 0x11011101u, 0x11011102u,
    0x11021001u, 0x11021002u, 0x11021101u, 0x11021200u, 0x11021202u, 0x12001001u, 0x12001102u, 0x12001201u,
    0x12011000u, 0x12011002u, 0x12011101u, 0x12021000u, 0x12021001u, 0x12021201u, 0x10001011u, 0x10001012u,
    0x10001111u, 0x10001212u, 0x10011011u, 0x10011110u, 0x10011111u, 0x10011112u, 0x10011211u, 0x10021010u,
    0x10021111u, 0x10021212u, 0x11001011u, 0x11001110u, 0x11001111u, 0x11001112u, 0x11001211u, 0x11011010u,
    0x11011011u, 0x11011110u, 0x11011111u, 0x11011112u, 0x11011210u, 0x11011211u, 0x11021011u, 0x11021110u,
    0x11021111u, 0x11021112u, 0x11021211u, 0x12001012u, 0x12001110u, 0x12001111u, 0x12001210u, 0x12011011u,
    0x12011110u, 0x12011111u, 0x12011112u, 0x12011211u, 0x12011212u, 0x12021111u, 0x12021210u, 0x12021212u,
    0x10001021u, 0x10001121u, 0x10001221u, 0x10011120u, 0x10011121u, 0x10011220u, 0x10011222u, 0x10021021u,
    0x10021120u, 0x10021221u, 0x11001020u, 0x11001022u, 0x11001121u, 0x11001220u, 0x11011020u, 0x11011021u,
    0x11011022u, 0x11011121u, 0x11011122u, 0x11011221u, 0x11021022u, 0x11021121u, 0x11021220u, 0x12001021u,
    0x12001121u, 0x12001222u, 0x12011120u, 0x12011121u, 0x12021021u, 0x12021120u, 0x12021122u, 0x10002101u,
    0x10012001u, 0x10012101u, 0x10012202u, 0x10022101u, 0x11002002u, 0x11002201u, 0x11012000u, 0x11012101u,
    0x11012200u, 0x11022001u, 0x11022100u, 0x11022102u, 0x11022201u, 0x12002101u, 0x12012001u, 0x12012100u,
    0x12012102u, 0x12012201u, 0x12022101u, 0x10002011u, 0x10002111u, 0x10002112u, 0x10002212u, 0x10012010u,
    0x10012110u, 0x10012111u, 0x10012210u, 0x10022011u, 0x10022110u, 0x10022112u, 0x11002010u, 0x11002111u,
    0x11002212u, 0x11012011u, 0x11012012u, 0x11012110u, 0x11012111u, 0x11012112u, 0x11012211u, 0x11022010u,
    0x11022012u, 0x11022111u, 0x11022112u, 0x11022212u, 0x12002112u, 0x12002211u, 0x12012012u, 0x12012111u,
    0x12012112u, 0x12012210u, 0x12022011u, 0x12022110u, 0x12022112u, 0x12022211u, 0x10012122u, 0x11002120u,
    0x11002122u, 0x11002221u, 0x11012121u, 0x11012220u, 0x11012222u, 0x11022120u, 0x11022221u, 0x12012120u,
    0x12022121u, 0x10100001u, 0x10100100u, 0x10100101u, 0x10100102u, 0x10100201u, 0x10110002u, 0x10110101u,
    0x10110202u, 0x10120001u, 0x10120100u, 0x10120201u, 0x11100000u, 0x11100101u, 0x11100200u, 0x11110001u,
    0x11110100u, 0x11110101u, 0x11110102u, 0x11110201u, 0x11120101u, 0x11120200u, 0x12100102u, 0x12100201u,
    0x12110101u, 0x12110200u, 0x12120000u, 0x12120001u, 0x12120102u, 0x12120201u, 0x10100111u, 0x10100210u,
    0x10100211u, 0x10100212u, 0x10110011u, 0x10110110u, 0x10110111u, 0x10110112u, 0x10110210u, 0x10110211u,
    0x10120010u, 0x10120111u, 0x10120112u, 0x10120210u, 0x10120212u, 0x11100011u, 0x11100110u, 0x11100111u,
    0x11100112u, 0x11100211u, 0x11110010u, 0x11110011u, 0x11110012u, 0x11110110u, 0x11110111u, 0x11110112u,
    0x11110210u, 0x11110211u, 0x11110212u, 0x11120011u, 0x11120110u, 0x11120111u, 0x11120112u, 0x11120211u,
    0x12100012u, 0x12100111u, 0x12110011u, 0x12110110u, 0x12110111u, 0x12110112u, 0x12110211u, 0x12120010u,
    0x12120111u, 0x12120212u, 0x10100021u, 0x10100122u, 0x10110022u, 0x10110121u, 0x10110222u, 0x10120021u,
    0x10120120u, 0x11100022u, 0x11100121u, 0x11100222u, 0x11110021u, 0x11110120u, 0x11110121u, 0x11110122u,
    0x11110221u, 0x11120022u, 0x11120121u, 0x12100121u, 0x12110020u, 0x12110022u, 0x12110121u, 0x12110221u,
    0x12110222u, 0x12120120u, 0x10101100u, 0x10101101u, 0x10111001u, 0x10111100u, 0x10111101u, 0x10111102u,
    0x10111200u, 0x10111201u, 0x10121001u, 0x10121101u, 0x10121200u, 0x10121202u, 0x11101001u, 0x11101100u,
    0x11101101u, 0x11101102u, 0x11101201u, 0x11101202u, 0x11111000u, 0x11111001u, 0x11111100u, 0x11111101u,
    0x11111102u, 0x11111200u, 0x11111201u, 0x11111202u, 0x11121001u, 0x11121002u, 0x11121100u, 0x11121101u,
    0x11121102u, 0x11121201u, 0x12101000u, 0x12101200u, 0x12101202u, 0x12111001u, 0x12111100u, 0x12111101u,
    0x12111102u, 0x12111201u, 0x12121001u, 0x12121100u, 0x12121101u, 0x12121202u, 0x10101011u, 0x10101012u,
    0x10101110u, 0x10101111u, 0x10101112u, 0x10101211u, 0x10111010u, 0x10111011u, 0x10111012u, 0x10111110u,
    0x10111111u, 0x10111112u, 0x10111211u, 0x10111212u, 0x10121011u, 0x10121110u, 0x10121111u, 0x10121112u,
    0x10121211u, 0x11101010u, 0x11101011u, 0x11101012u, 0x11101110u, 0x11101111u, 0x11101112u, 0x11101210u,
    0x11101211u, 0x11111010u, 0x11111011u, 0x11111012u, 0x11111110u, 0x11111111u, 0x11111112u, 0x11111210u,
    0x11111211u, 0x11111212u, 0x11121010u, 0x11121011u, 0x11121110u, 0x11121111u, 0x11121112u, 0x11121210u,
    0x11121211u, 0x11121212u, 0x12101011u, 0x12101110u, 0x12101111u, 0x12101211u, 0x12101212u, 0x12111010u,
    0x12111011u, 0x12111110u, 0x12111111u, 0x12111112u, 0x12111210u, 0x12111211u, 0x12121011u, 0x12121110u,
    0x12121111u, 0x12121112u, 0x12121211u, 0x10101020u, 0x10101021u, 0x10101022u, 0x10101120u, 0x10101122u,
    0x10101220u, 0x10101221u, 0x10111021u, 0x10111120u, 0x10111121u, 0x10111220u, 0x10111221u, 0x10121020u,
    0x10121021u, 0x10121022u, 0x10121120u, 0x10121121u, 0x10121122u, 0x10121220u, 0x10121221u, 0x11101021u,
    0x11101121u, 0x11101122u, 0x11101220u, 0x11101221u, 0x11101222u, 0x11111020u, 0x11111021u, 0x11111022u,
    0x11111120u, 0x11111121u, 0x11111122u, 0x11111220u, 0x11111221u, 0x11111222u, 0x11121021u, 0x11121120u,
    0x11121121u, 0x11121221u, 0x12101022u, 0x12101121u, 0x12101122u, 0x12101220u, 0x12101221u, 0x12101222u,
    0x12111021u, 0x12111121u, 0x12111222u, 0x12121022u, 0x12121121u, 0x12121122u, 0x12121220u, 0x12121221u,
    0x10102100u, 0x10102101u, 0x10102102u, 0x10102201u, 0x10112000u, 0x10112101u, 0x10112200u, 0x10122001u,
    0x10122202u, 0x11102101u, 0x11102200u, 0x11102202u, 0x11112001u, 0x11112100u, 0x11112101u, 0x11112102u,
    0x11112200u, 0x11112201u, 0x11122000u, 0x11122002u, 0x11122100u, 0x11122101u, 0x12102002u, 0x12102201u,
    0x12112000u, 0x12112002u, 0x12112101u, 0x12112200u, 0x12122001u, 0x12122201u, 0x10102011u, 0x10102012u,
    0x10102111u, 0x10102212u, 0x10112011u, 0x10112110u, 0x10112111u, 0x10112112u, 0x10112211u, 0x10122111u,
    0x11102011u, 0x11102110u, 0x11102111u, 0x11102112u, 0x11102211u, 0x11112010u, 0x11112011u, 0x11112012u,
    0x11112110u, 0x11112111u, 0x11112112u, 0x11112210u, 0x11112211u, 0x11112212u, 0x11122011u, 0x11122110u,
    0x11122111u, 0x11122112u, 0x11122211u, 0x12102011u, 0x12102111u, 0x12102211u, 0x12112011u, 0x12112110u,
    0x12112111u, 0x12112112u, 0x12112210u, 0x12112211u, 0x12122111u, 0x10102120u, 0x10102220u, 0x10112121u,
    0x10112222u, 0x10122020u, 0x10122121u, 0x10122122u, 0x10122221u, 0x11102121u, 0x11102220u, 0x11102221u,
    0x11112021u, 0x11112121u, 0x11112122u, 0x11112220u, 0x11112221u, 0x11122022u, 0x11122121u, 0x11122220u,
    0x11122222u, 0x12102021u, 0x12102222u, 0x12112022u, 0x12112121u, 0x12112122u, 0x12112220u, 0x12112222u,
    0x12122021u, 0x10200101u, 0x10210100u, 0x10210102u, 0x10210201u, 0x10220101u, 0x11200100u, 0x11210000u,
    0x11210101u, 0x11210102u, 0x11210200u, 0x11210202u, 0x11220001u, 0x11220100u, 0x11220102u, 0x11220201u,
    0x12200001u, 0x12210102u, 0x12220101u, 0x10200011u, 0x10200110u, 0x10200112u, 0x10200211u, 0x10210012u,
    0x10210111u, 0x10220011u, 0x10220012u, 0x10220112u, 0x10220211u, 0x11200111u, 0x11200211u, 0x11210011u,
    0x11210111u, 0x11210112u, 0x11210211u, 0x11220111u, 0x11220112u, 0x11220212u, 0x12200110u, 0x12200212u,
    0x12210012u, 0x12210111u, 0x12220011u, 0x12220112u, 0x12220211u, 0x10210021u, 0x10210122u, 0x10210221u,
    0x11200020u, 0x11200021u, 0x11200122u, 0x11210121u, 0x11210122u, 0x11210220u, 0x11220020u, 0x12200121u,
    0x12210021u, 0x12210122u, 0x12220121u, 0x10211001u, 0x10211002u, 0x10211101u, 0x10211102u, 0x10211202u,
    0x10221001u, 0x10221102u, 0x10221201u, 0x11201000u, 0x11201002u, 0x11201101u, 0x11201200u, 0x11201202u,
    0x11211001u, 0x11211100u, 0x11211101u, 0x11211102u, 0x11211201u, 0x11211202u, 0x11221000u, 0x11221002u,
    0x11221101u, 0x12201100u, 0x12201101u, 0x12201201u, 0x12211000u, 0x12211002u, 0x12211100u, 0x12211101u,
    0x12211102u, 0x12211200u, 0x12211202u, 0x12221001u, 0x12221100u, 0x12221201u, 0x10201111u, 0x10201210u,
    0x10201212u, 0x10211011u, 0x10211111u, 0x10211112u, 0x10211211u, 0x11201110u, 0x11201111u, 0x11201112u,
    0x11201211u, 0x11211010u, 0x11211011u, 0x11211110u, 0x11211111u, 0x11211112u, 0x11211211u, 0x11221011u,
    0x11221110u, 0x11221111u, 0x11221112u, 0x11221211u, 0x12201112u, 0x12201211u, 0x12201212u, 0x12211011u,
    0x12211111u, 0x12211112u, 0x12211211u, 0x12211212u, 0x12221012u, 0x12221111u, 0x12221112u, 0x12221210u,
    0x10201022u, 0x10201221u, 0x10211121u, 0x10221020u, 0x10221122u, 0x10221220u, 0x10221221u, 0x11201020u,
    0x11201121u, 0x11201220u, 0x11201222u, 0x11211021u, 0x11211120u, 0x11211121u, 0x11211122u, 0x11211220u,
    0x11211222u, 0x11221020u, 0x11221121u, 0x11221220u, 0x12201020u, 0x12201022u, 0x12201121u, 0x12201222u,
    0x12211120u, 0x12211122u, 0x12211220u, 0x12211221u, 0x12221020u, 0x12221120u, 0x12221122u, 0x12221222u,
    0x10212102u, 0x10212201u, 0x10222101u, 0x11202001u, 0x11212002u, 0x11212101u, 0x11212202u, 0x11222001u,
    0x11222201u, 0x12202101u, 0x12212001u, 0x12212200u, 0x12222102u, 0x10202011u, 0x10202110u, 0x10212010u,
    0x10212111u, 0x10222011u, 0x10222110u, 0x10222112u, 0x10222211u, 0x11202010u, 0x11202011u, 0x11202111u,
    0x11202112u, 0x11202210u, 0x11212011u, 0x11212110u, 0x11212111u, 0x11212112u, 0x11212211u, 0x11222010u,
    0x11222111u, 0x11222212u, 0x12202012u, 0x12202110u, 0x12202212u, 0x12212111u, 0x12222011u, 0x12222110u,
    0x12222111u, 0x12222211u, 0x10212021u, 0x10212122u, 0x10212220u, 0x11202021u, 0x11202120u, 0x11202221u,
    0x11212020u, 0x11212121u, 0x11212220u, 0x11212222u, 0x11222120u, 0x11222121u, 0x11222221u, 0x12202122u,
    0x12212120u, 0x12212220u, 0x12212222u, 0x12222122u, 0x20000000u, 0x20000002u, 0x20000200u, 0x20000202u,
    0x20020000u, 0x20020002u, 0x20020200u, 0x20020202u, 0x21000101u, 0x21010000u, 0x21010001u, 0x21010100u,
    0x21010102u, 0x21010201u, 0x21020101u, 0x22000000u, 0x22000002u, 0x22000200u, 0x22000202u, 0x22010101u,
    0x22020000u, 0x22020002u, 0x22020200u, 0x22020202u, 0x20000111u, 0x20010011u, 0x20010110u, 0x20010112u,
    0x20010211u, 0x20020111u, 0x21000011u, 0x21000110u, 0x21000211u, 0x21010010u, 0x21010012u, 0x21010111u,
    0x21010112u, 0x21010210u, 0x21010211u, 0x21020110u, 0x21020112u, 0x21020211u, 0x22000111u, 0x22000211u,
    0x22010110u, 0x22010112u, 0x22010211u, 0x22020111u, 0x20000020u, 0x20000022u, 0x20000220u, 0x20000222u,
    0x20010121u, 0x20020020u, 0x20020022u, 0x20020220u, 0x20020222u, 0x21010021u, 0x21010120u, 0x21010221u,
    0x21020121u, 0x22000020u, 0x22000022u, 0x22000220u, 0x22000222u, 0x22010121u, 0x22020020u, 0x22020022u,
    0x22020220u, 0x22020222u, 0x20011100u, 0x20011201u, 0x21001001u, 0x21001100u, 0x21011001u, 0x21011101u,
    0x21011202u, 0x21021001u, 0x21021100u, 0x21021201u, 0x22011100u, 0x22011201u, 0x20001011u, 0x20001211u,
    0x20011012u, 0x20011111u, 0x20011212u, 0x20021112u, 0x20021211u, 0x21001010u, 0x21001011u, 0x21001111u,
    0x21001210u, 0x21011011u, 0x21011110u, 0x21011111u, 0x21011112u, 0x21011211u, 0x21011212u, 0x21021111u,
    0x21021112u, 0x21021210u, 0x21021212u, 0x22001011u, 0x22001110u, 0x22001112u, 0x22001211u, 0x22011010u,
    0x22011012u, 0x22011111u, 0x22011210u, 0x22021112u, 0x20011021u, 0x20011122u, 0x20011221u, 0x20021121u,
    0x21001021u, 0x21001120u, 0x21001221u, 0x21001222u, 0x21011020u, 0x21011121u, 0x21011221u, 0x21011222u,
    0x21021021u, 0x21021122u, 0x21021222u, 0x22001121u, 0x22011021u, 0x22011222u, 0x22021120u, 0x20002000u,
    0x20002002u, 0x20002200u, 0x20002202u, 0x20012101u, 0x20022000u, 0x20022002u, 0x20022200u, 0x20022202u,
    0x21002001u, 0x21002101u, 0x21012001u, 0x21012100u, 0x21012201u, 0x21022101u, 0x21022201u, 0x22002000u,
    0x22002002u, 0x22002200u, 0x22002202u, 0x22012101u, 0x22022000u, 0x22022002u, 0x22022200u, 0x22022202u,
    0x20002111u, 0x20002112u, 0x20012011u, 0x20012110u, 0x20012112u, 0x20022111u, 0x21002011u, 0x21002110u,
    0x21002112u, 0x21002211u, 0x21012010u, 0x21012012u, 0x21012111u, 0x21012212u, 0x21022011u, 0x21022110u,
    0x22002111u, 0x22012112u, 0x22012211u, 0x22022111u, 0x20002020u, 0x20002022u, 0x20002220u, 0x20002222u,
    0x20012121u, 0x20022020u, 0x20022022u, 0x20022220u, 0x20022222u, 0x21002121u, 0x21012021u, 0x21012120u,
    0x21012122u, 0x22002020u, 0x22002022u, 0x22002220u, 0x22002222u, 0x22012121u, 0x22022020u, 0x22022022u,
    0x22022220u, 0x22022222u, 0x20100101u, 0x20110001u, 0x20110102u, 0x20110200u, 0x20110201u, 0x20120101u,
    0x21100001u, 0x21100102u, 0x21100201u, 0x21110101u, 0x21110200u, 0x21110202u, 0x21120201u, 0x21120202u,
    0x22100101u, 0x22110001u, 0x22110100u, 0x22110102u, 0x22110201u, 0x22120101u, 0x20100011u, 0x20100110u,
    0x20100112u, 0x20100211u, 0x20110010u, 0x20110111u, 0x20110210u, 0x20110212u, 0x20120011u, 0x20120110u,
    0x20120112u, 0x20120211u, 0x21100010u, 0x21100111u, 0x21110010u, 0x21110011u, 0x21110110u, 0x21110111u,
    0x21110112u, 0x21110211u, 0x21120012u, 0x21120111u, 0x22100110u, 0x22100112u, 0x22110012u, 0x22110111u,
    0x22110210u, 0x22120011u, 0x22120110u, 0x22120112u, 0x22120211u, 0x20100121u, 0x20110021u, 0x20110120u,
    0x20110221u, 0x20120121u, 0x21100120u, 0x21100122u, 0x21100221u, 0x21110020u, 0x21110022u, 0x21110121u,
    0x21110220u, 0x21120122u, 0x21120221u, 0x22100121u, 0x22110120u, 0x22110122u, 0x22120221u, 0x20101001u,
    0x20101100u, 0x20101102u, 0x20111000u, 0x20111101u, 0x20111200u, 0x20121102u, 0x21101000u, 0x21101202u,
    0x21111001u, 0x21111100u, 0x21111101u, 0x21111102u, 0x21111200u, 0x21111201u, 0x21121000u, 0x21121001u,
    0x21121002u, 0x21121101u, 0x22101100u, 0x22101102u, 0x22111002u, 0x22111100u, 0x22111101u, 0x22111200u,
    0x22121001u, 0x22121201u, 0x20101010u, 0x20101111u, 0x20101210u, 0x20101212u, 0x20111010u, 0x20111011u,
    0x20111110u, 0x20111111u, 0x20111112u, 0x20111211u, 0x20121011u, 0x20121111u, 0x20121211u, 0x20121212u,
    0x21101011u, 0x21101110u, 0x21101111u, 0x21101112u, 0x21101211u, 0x21111010u, 0x21111011u, 0x21111012u,
    0x21111110u, 0x21111111u, 0x21111112u, 0x21111210u, 0x21111211u, 0x21111212u, 0x21121011u, 0x21121110u,
    0x21121111u, 0x21121112u, 0x21121211u, 0x22101011u, 0x22101111u, 0x22101210u, 0x22111011u, 0x22111012u,
    0x22111110u, 0x22111111u, 0x22111112u, 0x22111211u, 0x22111212u, 0x22121010u, 0x22121012u, 0x22121111u,
    0x22121210u, 0x22121212u, 0x20101021u, 0x20101120u, 0x20111020u, 0x20111121u, 0x20111221u, 0x20121020u,
    0x20121122u, 0x20121221u, 0x21101121u, 0x21101220u, 0x21101221u, 0x21111021u, 0x21111022u, 0x21111121u,
    0x21111122u, 0x21111221u, 0x21121121u, 0x21121220u, 0x22101022u, 0x22101120u, 0x22101221u, 0x22101222u,
    0x22111022u, 0x22111120u, 0x22111121u, 0x22121120u, 0x22121122u, 0x22121221u, 0x20102101u, 0x20112102u,
    0x20112201u, 0x20122101u, 0x21102001u, 0x21102102u, 0x21112000u, 0x21112002u, 0x21112101u, 0x21112102u,
    0x21112202u, 0x21122100u, 0x21122101u, 0x22102101u, 0x22112001u, 0x22112102u, 0x22112201u, 0x22122101u,
    0x20102110u, 0x20102112u, 0x20102211u, 0x20112010u, 0x20112012u, 0x20112111u, 0x20112210u, 0x20112212u,
    0x20122010u, 0x20122011u, 0x20122110u, 0x20122112u, 0x21102010u, 0x21102012u, 0x21102111u, 0x21102210u,
    0x21102212u, 0x21112011u, 0x21112110u, 0x21112111u, 0x21112112u, 0x21112211u, 0x21122012u, 0x21122111u,
    0x21122112u, 0x21122212u, 0x22102011u, 0x22102110u, 0x22112010u, 0x22112012u, 0x22112111u, 0x22112212u,
    0x22122011u, 0x22122112u, 0x20102121u, 0x20112121u, 0x20122121u, 0x21102120u, 0x21102122u, 0x21102221u,
    0x21112020u, 0x21112121u, 0x21112220u, 0x21122021u, 0x22102121u, 0x22112021u, 0x22112120u, 0x22112121u,
    0x22112122u, 0x20200000u, 0x20200002u, 0x20200200u, 0x20200202u, 0x20210101u, 0x20220000u, 0x20220002u,
    0x20220200u, 0x20220202u, 0x21200101u, 0x21210001u, 0x21210100u, 0x21210102u, 0x21210201u, 0x22200000u,
    0x22200002u, 0x22200200u, 0x22200202u, 0x22210101u, 0x22220000u, 0x22220002u, 0x22220200u, 0x22220202u,
    0x20200111u, 0x20200211u, 0x20210011u, 0x20210110u, 0x20210112u, 0x20210211u, 0x20210212u, 0x21200112u,
    0x21200211u, 0x21210011u, 0x21210111u, 0x21210210u, 0x21210212u, 0x21220011u, 0x21220110u, 0x22200111u,
    0x22210010u, 0x22210012u, 0x22210112u, 0x22210211u, 0x20200022u, 0x20200220u, 0x20200222u, 0x20210020u,
    0x20210221u, 0x20220022u, 0x20220220u, 0x20220222u, 0x21200121u, 0x21210021u, 0x21210122u, 0x21210221u,
    0x21220121u, 0x22200020u, 0x22200022u, 0x22200220u, 0x22200222u, 0x22210121u, 0x22220020u, 0x22220022u,
    0x22220220u, 0x22220222u, 0x20211201u, 0x20221101u, 0x21201001u, 0x21201100u, 0x21211000u, 0x21211100u,
    0x21211101u, 0x21211200u, 0x21211202u, 0x21221001u, 0x21221101u, 0x21221102u, 0x21221200u, 0x21221201u,
    0x22201101u, 0x20201112u, 0x20201211u, 0x20211010u, 0x20211012u, 0x20211111u, 0x20211210u, 0x20221112u,
    0x20221211u, 0x21201012u, 0x21201111u, 0x21211011u, 0x21211110u, 0x21211111u, 0x21211112u, 0x21211211u,
    0x21221111u, 0x21221212u, 0x22201011u, 0x22201110u, 0x22201111u, 0x22201112u, 0x22201211u, 0x22211012u,
    0x22211111u, 0x22211210u, 0x20201121u, 0x20211021u, 0x20211122u, 0x20211222u, 0x20221021u, 0x20221121u,
    0x21201120u, 0x21201122u, 0x21201222u, 0x21211022u, 0x21211121u, 0x21211122u, 0x21211220u, 0x21221020u,
    0x21221022u, 0x22201122u, 0x22211020u, 0x22211121u, 0x22211122u, 0x22211221u, 0x22221021u, 0x22221120u,
    0x22221122u, 0x20202000u, 0x20202002u, 0x20202200u, 0x20202202u, 0x20222000u, 0x20222002u, 0x20222200u,
    0x20222202u, 0x21212001u, 0x21212100u, 0x21212102u, 0x21212201u, 0x22202000u, 0x22202002u, 0x22202200u,
    0x22202202u, 0x22212101u, 0x22222000u, 0x22222002u, 0x22222200u, 0x22222202u, 0x20202111u, 0x20212110u,
    0x20212211u, 0x20222011u, 0x20222111u, 0x21202011u, 0x21212010u, 0x21212111u, 0x21212212u, 0x21222011u,
    0x21222112u, 0x21222211u, 0x22212010u, 0x22212112u, 0x20202020u, 0x20202022u, 0x20202220u, 0x20202222u,
    0x20222020u, 0x20222022u, 0x20222220u, 0x20222222u, 0x21212021u, 0x21212120u, 0x21212122u, 0x22202020u,
    0x22202022u, 0x22202220u, 0x22202222u, 0x22212121u, 0x22222020u, 0x22222022u, 0x22222220u, 0x22222222u,
};

struct Q4IQ2_S {
    static constexpr constant uint LUT_BYTES = 16;
    static constexpr constant uint R1_LUT_BYTES = 16;
    static constexpr constant uint GU_LUT_BYTES = 1024 * 8;
    static constexpr constant float R1_SCALE = 0.25f;
    static void load_lut(threadgroup uchar *, uint, uint) {}
    static void load_r1_lut(threadgroup uchar *, uint, uint) {}
    static void load_gu_lut(threadgroup uchar *lut, uint tid, uint nt) {
        threadgroup ulong2 *t = (threadgroup ulong2 *)lut;
        const constant ulong2 *src = (const constant ulong2 *)q4_iq2s_grid;
        for (uint i = tid; i < 512; i += nt) t[i] = src[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static inline float dot32_gu(const device uchar *row, uint ib32, const threadgroup uchar *lut,
                                 float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4) {
        const threadgroup ulong *t = (const threadgroup ulong *)lut;
        const device uchar *p = row + ulong(ib32 >> 3) * 82;
        const uint ib = ib32 & 7u;
        const uint q4 = q4_u32(p + 2 + 4 * ib);
        const uint s4 = q4_u32(p + 34 + 4 * ib);
        const uint qhb = uint(p[66 + ib]);
        const uint scb = uint(p[74 + ib]);
        const float d = q4_half(p);
        const float dl0 = d * (0.5f + float(scb & 15u));
        const float dl1 = d * (0.5f + float(scb >> 4));
        const float v0 = q4_iq2_dot8(t[((q4      ) & 255u) | (((qhb     ) & 3u) << 8)], (s4      ) & 255u, x0, x1)
                       + q4_iq2_dot8(t[((q4 >>  8) & 255u) | (((qhb >> 2) & 3u) << 8)], (s4 >>  8) & 255u, x2, x3);
        const float v1 = q4_iq2_dot8(t[((q4 >> 16) & 255u) | (((qhb >> 4) & 3u) << 8)], (s4 >> 16) & 255u, x4, x5)
                       + q4_iq2_dot8(t[((q4 >> 24)       ) | (((qhb >> 6) & 3u) << 8)], (s4 >> 24)       , x6, x7);
        return dl0 * v0 + dl1 * v1;
    }
    static inline float dot32(const device uchar *row, uint ib32, const threadgroup uchar *,
                              float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4) {
        const device uchar *p = row + ulong(ib32 >> 3) * 82;
        const uint ib = ib32 & 7u;
        const uint q4 = q4_u32(p + 2 + 4 * ib);
        const uint s4 = q4_u32(p + 34 + 4 * ib);
        const uint qhb = uint(p[66 + ib]);
        const uint scb = uint(p[74 + ib]);
        const float d = q4_half(p);
        const float dl0 = d * (0.5f + float(scb & 15u));
        const float dl1 = d * (0.5f + float(scb >> 4));
        const float v0 = q4_iq2_dot8(q4_iq2s_grid[((q4      ) & 255u) | (((qhb     ) & 3u) << 8)], (s4      ) & 255u, x0, x1)
                       + q4_iq2_dot8(q4_iq2s_grid[((q4 >>  8) & 255u) | (((qhb >> 2) & 3u) << 8)], (s4 >>  8) & 255u, x2, x3);
        const float v1 = q4_iq2_dot8(q4_iq2s_grid[((q4 >> 16) & 255u) | (((qhb >> 4) & 3u) << 8)], (s4 >> 16) & 255u, x4, x5)
                       + q4_iq2_dot8(q4_iq2s_grid[((q4 >> 24)       ) | (((qhb >> 6) & 3u) << 8)], (s4 >> 24)       , x6, x7);
        return dl0 * v0 + dl1 * v1;
    }
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        if (n_in >= 1024) {
            const uint nb32 = n_in >> 5;
            for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
                const device float *xp = x + 32 * ib32;
                const float4 x0 = float4(*(const device packed_float4 *)(xp +  0));
                const float4 x1 = float4(*(const device packed_float4 *)(xp +  4));
                const float4 x2 = float4(*(const device packed_float4 *)(xp +  8));
                const float4 x3 = float4(*(const device packed_float4 *)(xp + 12));
                const float4 x4 = float4(*(const device packed_float4 *)(xp + 16));
                const float4 x5 = float4(*(const device packed_float4 *)(xp + 20));
                const float4 x6 = float4(*(const device packed_float4 *)(xp + 24));
                const float4 x7 = float4(*(const device packed_float4 *)(xp + 28));
                const ulong boff = ulong(ib32 >> 3) * 82;
                const uint ib = ib32 & 7u;
                for (uint f = 0; f < Q4_R1_OUT; f++) {
                    const device uchar *p = w + ulong(f) * row_bytes + boff;
                    const uint q4 = q4_u32(p + 2 + 4 * ib);
                    const uint s4 = q4_u32(p + 34 + 4 * ib);
                    const uint qhb = uint(p[66 + ib]);
                    const uint scb = uint(p[74 + ib]);
                    const float d = q4_half(p);
                    const float dl0 = d * (0.5f + float(scb & 15u));
                    const float dl1 = d * (0.5f + float(scb >> 4));
                    const float v0 = q4_iq2_dot8(q4_iq2s_grid[((q4      ) & 255u) | (((qhb     ) & 3u) << 8)], (s4      ) & 255u, x0, x1)
                                   + q4_iq2_dot8(q4_iq2s_grid[((q4 >>  8) & 255u) | (((qhb >> 2) & 3u) << 8)], (s4 >>  8) & 255u, x2, x3);
                    const float v1 = q4_iq2_dot8(q4_iq2s_grid[((q4 >> 16) & 255u) | (((qhb >> 4) & 3u) << 8)], (s4 >> 16) & 255u, x4, x5)
                                   + q4_iq2_dot8(q4_iq2s_grid[((q4 >> 24)       ) | (((qhb >> 6) & 3u) << 8)], (s4 >> 24)       , x6, x7);
                    acc[f] += dl0 * v0 + dl1 * v1;
                }
            }
        } else {
            const uint nb = n_in / 256, ib32 = lane >> 2, l = lane & 3u;
            const uint sc_shift = 4u * (l >> 1), qh_shift = 2u * l;
            for (uint b = 0; b < nb; b++) {
                const uint k = 256 * b + 8 * lane;
                const float4 x0 = float4(*(const device packed_float4 *)(x + k));
                const float4 x1 = float4(*(const device packed_float4 *)(x + k + 4));
                const ulong boff = ulong(b) * 82;
                for (uint f = 0; f < Q4_R1_OUT; f++) {
                    const device uchar *p = w + ulong(f) * row_bytes + boff;
                    const uint idx = uint(p[2 + lane]) | (((uint(p[66 + ib32]) >> qh_shift) & 3u) << 8);
                    const uint sc = (uint(p[74 + ib32]) >> sc_shift) & 15u;
                    const float dl = q4_half(p) * (0.5f + float(sc));
                    acc[f] += dl * q4_iq2_dot8(q4_iq2s_grid[idx], uint(p[34 + lane]), x0, x1);
                }
            }
        }
        for (uint f = 0; f < Q4_R1_OUT; f++) acc[f] *= 0.25f;
    }
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *, thread float4 &v0, thread float4 &v1) {
        const device uchar *p = row + ulong(k >> 8) * 82;
        const uint ib32 = (k >> 5) & 7u, lane_k = (ib32 << 2) | part;
        const uint idx = uint(p[2 + lane_k]) | (((uint(p[66 + ib32]) >> (2u * part)) & 3u) << 8);
        const uint sc = (uint(p[74 + ib32]) >> (4u * (part >> 1))) & 15u;
        const float dl = q4_half(p) * (0.5f + float(sc)) * 0.25f;
        q4_iq2_decode8(q4_iq2s_grid[idx], uint(p[34 + lane_k]), dl, v0, v1);
    }
};

static inline float q4_iq1_dot8(uint g, float4 x0, float4 x1) {
    const float4 w0 = float4(as_type<uchar4>(g & 0x0F0F0F0Fu));
    const float4 w1 = float4(as_type<uchar4>((g >> 4) & 0x0F0F0F0Fu));
    return dot(w0, x0) + dot(w1, x1);
}

struct Q4IQ1_S {
    static constexpr constant uint LUT_BYTES = 16;
    static constexpr constant uint R1_LUT_BYTES = 16;
    static constexpr constant uint GU_LUT_BYTES = 2048 * 4;
    static constexpr constant float R1_SCALE = 1.0f;
    static void load_lut(threadgroup uchar *, uint, uint) {}
    static void load_r1_lut(threadgroup uchar *, uint, uint) {}
    static void load_gu_lut(threadgroup uchar *lut, uint tid, uint nt) {
        threadgroup uint4 *t = (threadgroup uint4 *)lut;
        const constant uint4 *src = (const constant uint4 *)q4_iq1s_grid;
        for (uint i = tid; i < 512; i += nt) t[i] = src[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static inline float dot32_gu(const device uchar *row, uint ib32, const threadgroup uchar *lut,
                                 float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4 sx4) {
        const threadgroup uint *t = (const threadgroup uint *)lut;
        const device uchar *p = row + ulong(ib32 >> 3) * 50;
        const uint ib = ib32 & 7u;
        const uint qhv = q4_u16(p + 34 + 2 * ib);
        const float dl = q4_half(p) * float(2u * ((qhv >> 12) & 7u) + 1u);
        const float delta = (qhv & 0x8000u) ? -1.125f : -0.875f;
        const uint q4 = q4_u32(p + 2 + 4 * ib);
        float sum = q4_iq1_dot8(t[((q4      ) & 255u) | (((qhv     ) & 7u) << 8)], x0, x1);
        sum      += q4_iq1_dot8(t[((q4 >>  8) & 255u) | (((qhv >> 3) & 7u) << 8)], x2, x3);
        sum      += q4_iq1_dot8(t[((q4 >> 16) & 255u) | (((qhv >> 6) & 7u) << 8)], x4, x5);
        sum      += q4_iq1_dot8(t[((q4 >> 24)       ) | (((qhv >> 9) & 7u) << 8)], x6, x7);
        return dl * (sum + delta * ((sx4.x + sx4.y) + (sx4.z + sx4.w)));
    }
    static inline float dot32(const device uchar *row, uint ib32, const threadgroup uchar *,
                              float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4 sx4) {
        const device uchar *p = row + ulong(ib32 >> 3) * 50;
        const uint ib = ib32 & 7u;
        const uint qhv = q4_u16(p + 34 + 2 * ib);
        const float dl = q4_half(p) * float(2u * ((qhv >> 12) & 7u) + 1u);
        const float delta = (qhv & 0x8000u) ? -1.125f : -0.875f;
        const uint q4 = q4_u32(p + 2 + 4 * ib);
        float sum = q4_iq1_dot8(q4_iq1s_grid[((q4      ) & 255u) | (((qhv     ) & 7u) << 8)], x0, x1);
        sum      += q4_iq1_dot8(q4_iq1s_grid[((q4 >>  8) & 255u) | (((qhv >> 3) & 7u) << 8)], x2, x3);
        sum      += q4_iq1_dot8(q4_iq1s_grid[((q4 >> 16) & 255u) | (((qhv >> 6) & 7u) << 8)], x4, x5);
        sum      += q4_iq1_dot8(q4_iq1s_grid[((q4 >> 24)       ) | (((qhv >> 9) & 7u) << 8)], x6, x7);
        return dl * (sum + delta * ((sx4.x + sx4.y) + (sx4.z + sx4.w)));
    }
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        if (n_in >= 1024) {
            const uint nb32 = n_in >> 5;
            for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
                const device float *xp = x + 32 * ib32;
                const float4 x0 = float4(*(const device packed_float4 *)(xp +  0));
                const float4 x1 = float4(*(const device packed_float4 *)(xp +  4));
                const float4 x2 = float4(*(const device packed_float4 *)(xp +  8));
                const float4 x3 = float4(*(const device packed_float4 *)(xp + 12));
                const float4 x4 = float4(*(const device packed_float4 *)(xp + 16));
                const float4 x5 = float4(*(const device packed_float4 *)(xp + 20));
                const float4 x6 = float4(*(const device packed_float4 *)(xp + 24));
                const float4 x7 = float4(*(const device packed_float4 *)(xp + 28));
                const float sx = dot((x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7), float4(1.0f));
                const ulong boff = ulong(ib32 >> 3) * 50;
                const uint ib = ib32 & 7u;
                for (uint f = 0; f < Q4_R1_OUT; f++) {
                    const device uchar *p = w + ulong(f) * row_bytes + boff;
                    const uint qhv = q4_u16(p + 34 + 2 * ib);
                    const float dl = q4_half(p) * float(2u * ((qhv >> 12) & 7u) + 1u);
                    const float delta = (qhv & 0x8000u) ? -1.125f : -0.875f;
                    const uint q4 = q4_u32(p + 2 + 4 * ib);
                    float sum = q4_iq1_dot8(q4_iq1s_grid[((q4      ) & 255u) | (((qhv     ) & 7u) << 8)], x0, x1);
                    sum      += q4_iq1_dot8(q4_iq1s_grid[((q4 >>  8) & 255u) | (((qhv >> 3) & 7u) << 8)], x2, x3);
                    sum      += q4_iq1_dot8(q4_iq1s_grid[((q4 >> 16) & 255u) | (((qhv >> 6) & 7u) << 8)], x4, x5);
                    sum      += q4_iq1_dot8(q4_iq1s_grid[((q4 >> 24)       ) | (((qhv >> 9) & 7u) << 8)], x6, x7);
                    acc[f] += dl * (sum + delta * sx);
                }
            }
        } else {
            const uint nb = n_in / 256, ib32 = lane >> 2, l = lane & 3u;
            const uint qh_shift = 3u * l;
            for (uint b = 0; b < nb; b++) {
                const uint k = 256 * b + 8 * lane;
                const float4 x0 = float4(*(const device packed_float4 *)(x + k));
                const float4 x1 = float4(*(const device packed_float4 *)(x + k + 4));
                const float sx = dot(x0 + x1, float4(1.0f));
                const ulong boff = ulong(b) * 50;
                for (uint f = 0; f < Q4_R1_OUT; f++) {
                    const device uchar *p = w + ulong(f) * row_bytes + boff;
                    const uint qhv = q4_u16(p + 34 + 2 * ib32);
                    const float dl = q4_half(p) * float(2u * ((qhv >> 12) & 7u) + 1u);
                    const float delta = (qhv & 0x8000u) ? -1.125f : -0.875f;
                    const uint idx = uint(p[2 + lane]) | (((qhv >> qh_shift) & 7u) << 8);
                    acc[f] += dl * (q4_iq1_dot8(q4_iq1s_grid[idx], x0, x1) + delta * sx);
                }
            }
        }
    }
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *, thread float4 &v0, thread float4 &v1) {
        const device uchar *p = row + ulong(k >> 8) * 50;
        const uint ib32 = (k >> 5) & 7u, lane_k = (ib32 << 2) | part;
        const uint qhv = q4_u16(p + 34 + 2 * ib32);
        const float dl = q4_half(p) * float(2u * ((qhv >> 12) & 7u) + 1u);
        const float ml = dl * ((qhv & 0x8000u) ? -1.125f : -0.875f);
        const uint idx = uint(p[2 + lane_k]) | (((qhv >> (3u * part)) & 7u) << 8);
        const uint g = q4_iq1s_grid[idx];
        v0 = float4(as_type<uchar4>(g & 0x0F0F0F0Fu)) * dl + ml;
        v1 = float4(as_type<uchar4>((g >> 4) & 0x0F0F0F0Fu)) * dl + ml;
    }
};

struct Q4IQ1_M {
    static constexpr constant uint LUT_BYTES = 16;
    static constexpr constant uint R1_LUT_BYTES = 16;
    static constexpr constant uint GU_LUT_BYTES = 2048 * 4;
    static constexpr constant float R1_SCALE = 1.0f;
    static void load_lut(threadgroup uchar *, uint, uint) {}
    static void load_r1_lut(threadgroup uchar *, uint, uint) {}
    static void load_gu_lut(threadgroup uchar *lut, uint tid, uint nt) {
        threadgroup uint4 *t = (threadgroup uint4 *)lut;
        const constant uint4 *src = (const constant uint4 *)q4_iq1s_grid;
        for (uint i = tid; i < 512; i += nt) t[i] = src[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static inline float dot32_gu(const device uchar *row, uint ib32, const threadgroup uchar *lut,
                                 float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4 sx4) {
        const threadgroup uint *t = (const threadgroup uint *)lut;
        const device uchar *p = row + ulong(ib32 >> 3) * 56;
        const uint ib = ib32 & 7u;
        const uint sc_shift = 6u * (ib & 1u);
        const ushort4 sc4 = ushort4(*(const device packed_ushort4 *)(p + 48));
        const ushort d_bits = ushort((sc4.x >> 12) | ((sc4.y >> 8) & 0x00F0u) | ((sc4.z >> 4) & 0x0F00u) | (sc4.w & 0xF000u));
        const float d = float(as_type<half>(d_bits));
        const uint scw = uint(sc4[ib >> 1]) >> sc_shift;
        const float dl0 = d * float(2u * (scw & 7u) + 1u);
        const float dl1 = d * float(2u * ((scw >> 3) & 7u) + 1u);
        const uint q4 = q4_u32(p + 4 * ib);
        const uint qh2 = q4_u16(p + 32 + 2 * ib);
        const float d0 = (qh2 & 0x0008u) ? -1.125f : -0.875f;
        const float d1 = (qh2 & 0x0080u) ? -1.125f : -0.875f;
        const float d2 = (qh2 & 0x0800u) ? -1.125f : -0.875f;
        const float d3 = (qh2 & 0x8000u) ? -1.125f : -0.875f;
        const float v0 = q4_iq1_dot8(t[((q4      ) & 255u) | (((qh2      ) & 7u) << 8)], x0, x1) + d0 * sx4.x
                       + q4_iq1_dot8(t[((q4 >>  8) & 255u) | (((qh2 >> 4) & 7u) << 8)], x2, x3) + d1 * sx4.y;
        const float v1 = q4_iq1_dot8(t[((q4 >> 16) & 255u) | (((qh2 >> 8) & 7u) << 8)], x4, x5) + d2 * sx4.z
                       + q4_iq1_dot8(t[((q4 >> 24)       ) | (((qh2 >> 12) & 7u) << 8)], x6, x7) + d3 * sx4.w;
        return dl0 * v0 + dl1 * v1;
    }
    static inline float dot32(const device uchar *row, uint ib32, const threadgroup uchar *,
                              float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4 sx4) {
        const device uchar *p = row + ulong(ib32 >> 3) * 56;
        const uint ib = ib32 & 7u;
        const uint sc_off = 48 + 2 * (ib >> 1), sc_shift = 6u * (ib & 1u);
        const ushort4 sc4 = ushort4(*(const device packed_ushort4 *)(p + 48));
        const ushort d_bits = ushort((sc4.x >> 12) | ((sc4.y >> 8) & 0x00F0u) | ((sc4.z >> 4) & 0x0F00u) | (sc4.w & 0xF000u));
        const float d = float(as_type<half>(d_bits));
        const uint scw = q4_u16(p + sc_off) >> sc_shift;
        const float dl0 = d * float(2u * (scw & 7u) + 1u);
        const float dl1 = d * float(2u * ((scw >> 3) & 7u) + 1u);
        const uint q4 = q4_u32(p + 4 * ib);
        const uint qh2 = q4_u16(p + 32 + 2 * ib);
        const float d0 = (qh2 & 0x0008u) ? -1.125f : -0.875f;
        const float d1 = (qh2 & 0x0080u) ? -1.125f : -0.875f;
        const float d2 = (qh2 & 0x0800u) ? -1.125f : -0.875f;
        const float d3 = (qh2 & 0x8000u) ? -1.125f : -0.875f;
        const float v0 = q4_iq1_dot8(q4_iq1s_grid[((q4      ) & 255u) | (((qh2      ) & 7u) << 8)], x0, x1) + d0 * sx4.x
                       + q4_iq1_dot8(q4_iq1s_grid[((q4 >>  8) & 255u) | (((qh2 >> 4) & 7u) << 8)], x2, x3) + d1 * sx4.y;
        const float v1 = q4_iq1_dot8(q4_iq1s_grid[((q4 >> 16) & 255u) | (((qh2 >> 8) & 7u) << 8)], x4, x5) + d2 * sx4.z
                       + q4_iq1_dot8(q4_iq1s_grid[((q4 >> 24)       ) | (((qh2 >> 12) & 7u) << 8)], x6, x7) + d3 * sx4.w;
        return dl0 * v0 + dl1 * v1;
    }
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        if (n_in >= 1024) {
            const uint nb32 = n_in >> 5;
            for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
                const device float *xp = x + 32 * ib32;
                const float4 x0 = float4(*(const device packed_float4 *)(xp +  0));
                const float4 x1 = float4(*(const device packed_float4 *)(xp +  4));
                const float4 x2 = float4(*(const device packed_float4 *)(xp +  8));
                const float4 x3 = float4(*(const device packed_float4 *)(xp + 12));
                const float4 x4 = float4(*(const device packed_float4 *)(xp + 16));
                const float4 x5 = float4(*(const device packed_float4 *)(xp + 20));
                const float4 x6 = float4(*(const device packed_float4 *)(xp + 24));
                const float4 x7 = float4(*(const device packed_float4 *)(xp + 28));
                const float sx0 = dot(x0 + x1, float4(1.0f));
                const float sx1 = dot(x2 + x3, float4(1.0f));
                const float sx2 = dot(x4 + x5, float4(1.0f));
                const float sx3 = dot(x6 + x7, float4(1.0f));
                const ulong boff = ulong(ib32 >> 3) * 56;
                const uint ib = ib32 & 7u;
                const uint sc_off = 48 + 2 * (ib >> 1), sc_shift = 6u * (ib & 1u);
                for (uint f = 0; f < Q4_R1_OUT; f++) {
                    const device uchar *p = w + ulong(f) * row_bytes + boff;
                    const ushort4 sc4 = ushort4(*(const device packed_ushort4 *)(p + 48));
                    const ushort d_bits = ushort((sc4.x >> 12) | ((sc4.y >> 8) & 0x00F0u) | ((sc4.z >> 4) & 0x0F00u) | (sc4.w & 0xF000u));
                    const float d = float(as_type<half>(d_bits));
                    const uint scw = q4_u16(p + sc_off) >> sc_shift;
                    const float dl0 = d * float(2u * (scw & 7u) + 1u);
                    const float dl1 = d * float(2u * ((scw >> 3) & 7u) + 1u);
                    const uint q4 = q4_u32(p + 4 * ib);
                    const uint qh2 = q4_u16(p + 32 + 2 * ib);
                    const float d0 = (qh2 & 0x0008u) ? -1.125f : -0.875f;
                    const float d1 = (qh2 & 0x0080u) ? -1.125f : -0.875f;
                    const float d2 = (qh2 & 0x0800u) ? -1.125f : -0.875f;
                    const float d3 = (qh2 & 0x8000u) ? -1.125f : -0.875f;
                    const float v0 = q4_iq1_dot8(q4_iq1s_grid[((q4      ) & 255u) | (((qh2      ) & 7u) << 8)], x0, x1) + d0 * sx0
                                   + q4_iq1_dot8(q4_iq1s_grid[((q4 >>  8) & 255u) | (((qh2 >>  4) & 7u) << 8)], x2, x3) + d1 * sx1;
                    const float v1 = q4_iq1_dot8(q4_iq1s_grid[((q4 >> 16) & 255u) | (((qh2 >>  8) & 7u) << 8)], x4, x5) + d2 * sx2
                                   + q4_iq1_dot8(q4_iq1s_grid[((q4 >> 24)       ) | (((qh2 >> 12) & 7u) << 8)], x6, x7) + d3 * sx3;
                    acc[f] += dl0 * v0 + dl1 * v1;
                }
            }
        } else {
            const uint nb = n_in / 256, ib32 = lane >> 2, l = lane & 3u;
            const uint il = l >> 1, half_q = l & 1u;
            const uint qhoff = 32 + 2 * ib32 + il;
            const uint sc_off = 48 + 2 * (ib32 >> 1);
            const uint sc_shift = 6u * (ib32 & 1u) + 3u * il;
            const uint d_bit = 3u + 4u * half_q, h_shift = 4u * half_q;
            for (uint b = 0; b < nb; b++) {
                const uint k = 256 * b + 8 * lane;
                const float4 x0 = float4(*(const device packed_float4 *)(x + k));
                const float4 x1 = float4(*(const device packed_float4 *)(x + k + 4));
                const float sx = dot(x0 + x1, float4(1.0f));
                const ulong boff = ulong(b) * 56;
                for (uint f = 0; f < Q4_R1_OUT; f++) {
                    const device uchar *p = w + ulong(f) * row_bytes + boff;
                    const ushort4 sc4 = ushort4(*(const device packed_ushort4 *)(p + 48));
                    const ushort d_bits = ushort((sc4.x >> 12) | ((sc4.y >> 8) & 0x00F0u) | ((sc4.z >> 4) & 0x0F00u) | (sc4.w & 0xF000u));
                    const float d = float(as_type<half>(d_bits));
                    const uint sc3 = (q4_u16(p + sc_off) >> sc_shift) & 7u;
                    const float dl = d * float(2u * sc3 + 1u);
                    const uint qhb = uint(p[qhoff]);
                    const float delta = ((qhb >> d_bit) & 1u) ? -1.125f : -0.875f;
                    const uint idx = uint(p[lane]) | (((qhb >> h_shift) & 7u) << 8);
                    acc[f] += dl * (q4_iq1_dot8(q4_iq1s_grid[idx], x0, x1) + delta * sx);
                }
            }
        }
    }
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *, thread float4 &v0, thread float4 &v1) {
        const device uchar *p = row + ulong(k >> 8) * 56;
        const uint ib32 = (k >> 5) & 7u, lane_k = (ib32 << 2) | part;
        const uint il = part >> 1, half_q = part & 1u;
        const uint s0 = q4_u16(p + 48), s1 = q4_u16(p + 50), s2 = q4_u16(p + 52), s3 = q4_u16(p + 54);
        const ushort d_bits = ushort((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = float(as_type<half>(d_bits));
        const uint sc3 = (q4_u16(p + 48 + 2 * (ib32 >> 1)) >> (6u * (ib32 & 1u) + 3u * il)) & 7u;
        const float dl = d * float(2u * sc3 + 1u);
        const uint qhb = uint(p[32 + 2 * ib32 + il]);
        const float ml = dl * (((qhb >> (3u + 4u * half_q)) & 1u) ? -1.125f : -0.875f);
        const uint idx = uint(p[lane_k]) | (((qhb >> (4u * half_q)) & 7u) << 8);
        const uint g = q4_iq1s_grid[idx];
        v0 = float4(as_type<uchar4>(g & 0x0F0F0F0Fu)) * dl + ml;
        v1 = float4(as_type<uchar4>((g >> 4) & 0x0F0F0F0Fu)) * dl + ml;
    }
};

template [[host_name("q4_mm_r1_iq2_s")]] kernel void q4_mm_r1<Q4IQ2_S>(
    const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint);
template [[host_name("q4_mm_r1_iq1_s")]] kernel void q4_mm_r1<Q4IQ1_S>(
    const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint);
template [[host_name("q4_mm_r1_iq1_m")]] kernel void q4_mm_r1<Q4IQ1_M>(
    const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint);

// ---------- Q4Mm prompt (rows = 2..512) ----------
// 64x64 output tiles, K=32, 256 threads (8 simdgroups). Decodes each weight block once per 64 rows,
// with vectorized float4 smem stores and direct simdgroup_store on full tiles.

constant uint Q4_PRE_R = 64;
constant uint Q4_PRE_O = 64;
constant uint Q4_PRE_K = 32;
constant uint Q4_PRE_KS = 36;
constant uint Q4_PRE_THREADS = 256;

static inline void q4_store8_ws_row(threadgroup float *ws_row, uint part, float4 v0, float4 v1) {
    threadgroup float4 *dst = (threadgroup float4 *)(ws_row + 8 * part);
    dst[0] = v0;
    dst[1] = v1;
}

template <typename Q>
[[max_total_threads_per_threadgroup(Q4_PRE_THREADS)]]
kernel void q4_mm_pre(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup union {
        struct {
            float xs[Q4_PRE_R * Q4_PRE_KS];
            float ws[Q4_PRE_O * Q4_PRE_KS];
        } k;
        float out[Q4_PRE_R * Q4_PRE_O];
    } smem;
    threadgroup uchar lut[Q::LUT_BYTES];
    Q::load_lut(lut, tid, Q4_PRE_THREADS);

    const uint o0 = tg.x * Q4_PRE_O, r0 = tg.y * Q4_PRE_R;
    const uint wo = tid >> 2, part = tid & 3u;
    const bool w_ok = o0 + wo < p.n_out;
    const device uchar *wrow = w + ulong(w_ok ? (o0 + wo) : 0u) * p.row_bytes;
    const uint sr = 16 * (sg >> 1), so = 32 * (sg & 1u);
    const bool sg_active = (r0 + sr < p.n_rows) && (o0 + so < p.n_out);

    simdgroup_float8x8 acc[2][4];
    if (sg_active) {
        for (uint a = 0; a < 2; a++)
            for (uint c = 0; c < 4; c++) acc[a][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint xr0 = tid >> 3, xc = (tid & 7u) * 4;
    const uint xr1 = xr0 + 32;
    for (uint k = 0; k < p.n_in; k += Q4_PRE_K) {
        const float4 xv0 = (r0 + xr0 < p.n_rows)
            ? float4(*(const device packed_float4 *)(x + ulong(r0 + xr0) * p.n_in + k + xc))
            : float4(0.0f);
        const float4 xv1 = (r0 + xr1 < p.n_rows)
            ? float4(*(const device packed_float4 *)(x + ulong(r0 + xr1) * p.n_in + k + xc))
            : float4(0.0f);
        *(threadgroup float4 *)(smem.k.xs + xr0 * Q4_PRE_KS + xc) = xv0;
        *(threadgroup float4 *)(smem.k.xs + xr1 * Q4_PRE_KS + xc) = xv1;

        float4 wv0 = float4(0.0f), wv1 = float4(0.0f);
        if (w_ok) Q::decode8(wrow, k, part, lut, wv0, wv1);
        q4_store8_ws_row(smem.k.ws + wo * Q4_PRE_KS, part, wv0, wv1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
            for (uint kk = 0; kk < Q4_PRE_K; kk += 8) {
                simdgroup_float8x8 xa[2], wb[4];
                for (uint a = 0; a < 2; a++) simdgroup_load(xa[a], smem.k.xs + (sr + 8 * a) * Q4_PRE_KS + kk, Q4_PRE_KS);
                for (uint c = 0; c < 4; c++) simdgroup_load(wb[c], smem.k.ws + (so + 8 * c) * Q4_PRE_KS + kk, Q4_PRE_KS, ulong2(0, 0), true);
                for (uint a = 0; a < 2; a++)
                    for (uint c = 0; c < 4; c++) simdgroup_multiply_accumulate(acc[a][c], xa[a], wb[c], acc[a][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r0 + Q4_PRE_R <= p.n_rows && o0 + Q4_PRE_O <= p.n_out) {
        for (uint a = 0; a < 2; a++)
            for (uint c = 0; c < 4; c++)
                simdgroup_store(acc[a][c], y + ulong(r0 + sr + 8 * a) * p.n_out + o0 + so + 8 * c, p.n_out);
        return;
    }
    if (sg_active) {
        for (uint a = 0; a < 2; a++)
            for (uint c = 0; c < 4; c++)
                simdgroup_store(acc[a][c], smem.out + (sr + 8 * a) * Q4_PRE_O + so + 8 * c, Q4_PRE_O);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < Q4_PRE_R * Q4_PRE_O; e += Q4_PRE_THREADS) {
        const uint r = e / Q4_PRE_O, c = e % Q4_PRE_O;
        if (r0 + r < p.n_rows && o0 + c < p.n_out) y[ulong(r0 + r) * p.n_out + o0 + c] = smem.out[e];
    }
}

#define Q4_MM_PRE(NAME, Q) \
    template [[host_name("q4_mm_pre_" NAME)]] kernel void q4_mm_pre<Q>( \
        const device uchar *, const device float *, device float *, constant MmParams &, uint2, uint, uint);
Q4_MM_PRE("f32",     Q4F32)
Q4_MM_PRE("bf16",    Q4BF16)
Q4_MM_PRE("q8_0",    Q4Q8_0)
Q4_MM_PRE("iq4_nl",  Q4IQ4_NL)
Q4_MM_PRE("q4_K",    Q4Q4_K)
Q4_MM_PRE("q5_K",    Q4Q5_K)
Q4_MM_PRE("iq2_xxs", Q4IQ2_XXS)
Q4_MM_PRE("iq2_xs",  Q4IQ2_XS)
Q4_MM_PRE("iq2_s",   Q4IQ2_S)
Q4_MM_PRE("iq1_s",   Q4IQ1_S)
Q4_MM_PRE("iq1_m",   Q4IQ1_M)
#undef Q4_MM_PRE

// ---------- Q4Moe kernels ----------

struct Q4TopkParams   { uint n_rows, n_experts, n_used; };
struct Q4MoeR1Params  { uint n_in, n_out, row_bytes, n_experts, n_used, src_by_slot; };
struct Q4MoeRedParams { uint n_rows, n_embd, n_used; };

static inline void q4_better(thread float &bv, thread uint &bi, float v, uint i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

// Softmax over all experts -> top n_used -> renormalise over those n_used.
// Supports up to 1024 experts and up to 16 used experts. One TG of 256 threads per row.
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_moe_topk(
    const device float *logits [[buffer(0)]],
    device uint *out_ids [[buffer(1)]],
    device float *out_weights [[buffer(2)]],
    constant Q4TopkParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.n_rows) return;
    threadgroup float prob[1024];
    threadgroup float pv[8];
    threadgroup uint pi[8];
    threadgroup uint top_id[16];
    threadgroup float top_w[16];
    threadgroup float shared_scalar;

    const device float *z = logits + ulong(row) * p.n_experts;
    float mx = -FLT_MAX;
    for (uint e = tid; e < p.n_experts; e += 256) {
        const float v = z[e];
        prob[e] = v;
        mx = max(mx, v);
    }
    mx = simd_max(mx);
    if (lane == 0) pv[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float m = lane < 8 ? pv[lane] : -FLT_MAX;
        m = simd_max(m);
        if (lane == 0) shared_scalar = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = shared_scalar;

    float sum = 0.0f;
    for (uint e = tid; e < p.n_experts; e += 256) {
        const float ev = precise::exp(prob[e] - row_max);
        prob[e] = ev;
        sum += ev;
    }
    sum = simd_sum(sum);
    if (lane == 0) pv[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = lane < 8 ? pv[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) shared_scalar = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sum = shared_scalar > 0.0f ? (1.0f / shared_scalar) : 0.0f;
    for (uint e = tid; e < p.n_experts; e += 256) prob[e] *= inv_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0; k < p.n_used; k++) {
        float bv = -FLT_MAX;
        uint bi = 0xFFFFFFFFu;
        for (uint e = tid; e < p.n_experts; e += 256) q4_better(bv, bi, prob[e], e);
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_down(bv, o);
            const uint oi = simd_shuffle_down(bi, o);
            q4_better(bv, bi, ov, oi);
        }
        if (lane == 0) { pv[sg] = bv; pi[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            bv = lane < 8 ? pv[lane] : -FLT_MAX;
            bi = lane < 8 ? pi[lane] : 0xFFFFFFFFu;
            for (ushort o = 4; o > 0; o >>= 1) {
                const float ov = simd_shuffle_down(bv, o);
                const uint oi = simd_shuffle_down(bi, o);
                q4_better(bv, bi, ov, oi);
            }
            if (lane == 0) {
                top_id[k] = bi;
                top_w[k] = bv;
                if (bi < p.n_experts) prob[bi] = -1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float tw = 0.0f;
        for (uint k = 0; k < p.n_used; k++) tw += top_w[k];
        const float inv = tw > 0.0f ? (1.0f / tw) : 0.0f;
        for (uint k = 0; k < p.n_used; k++) {
            out_ids[ulong(row) * p.n_used + k] = top_id[k];
            out_weights[ulong(row) * p.n_used + k] = tw > 0.0f ? (top_w[k] * inv) : (1.0f / float(p.n_used));
        }
    }
}

// Single-row fused gate + up + silu(gate)*up across all n_used experts in one dispatch (grid.z = n_used).
template <typename Q>
[[max_total_threads_per_threadgroup(Q4_R1_NSG * 32)]]
kernel void q4_moe_gate_up_r1(
    const device uchar *w_gate [[buffer(0)]],
    const device uchar *w_up [[buffer(1)]],
    const device float *x [[buffer(2)]],
    const device uint *ids [[buffer(3)]],
    device float *mid [[buffer(4)]],
    constant Q4MoeR1Params &p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first = (tg.x * Q4_R1_NSG + sg) * Q4_R1_OUT;
    const uint slot = tg.z;
    if (first >= p.n_out || slot >= p.n_used) return;
    const uint eid = ids[slot];
    if (eid >= p.n_experts) {
        if (lane == 0) {
            for (uint f = 0; f < Q4_R1_OUT; f++) mid[ulong(slot) * p.n_out + first + f] = 0.0f;
        }
        return;
    }
    const ulong exp_off = ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes) + ulong(first) * p.row_bytes;
    float ag[Q4_R1_OUT] = {};
    float au[Q4_R1_OUT] = {};
    Q::r1(w_gate + exp_off, p.row_bytes, x, p.n_in, lane, ag);
    Q::r1(w_up   + exp_off, p.row_bytes, x, p.n_in, lane, au);
    for (uint f = 0; f < Q4_R1_OUT; f++) {
        const float g = simd_sum(ag[f]);
        const float u = simd_sum(au[f]);
        if (lane == 0) mid[ulong(slot) * p.n_out + first + f] = (g / (1.0f + precise::exp(-g))) * u;
    }
}

// Single-row indirect matmul across all n_used experts in one dispatch (grid.z = n_used).
template <typename Q>
[[max_total_threads_per_threadgroup(Q4_R1_NSG * 32)]]
kernel void q4_moe_mat_r1(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *ids [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Q4MoeR1Params &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first = (tg.x * Q4_R1_NSG + sg) * Q4_R1_OUT;
    const uint slot = tg.z;
    if (first >= p.n_out || slot >= p.n_used) return;
    const uint eid = ids[slot];
    if (eid >= p.n_experts) {
        if (lane == 0) {
            for (uint f = 0; f < Q4_R1_OUT; f++) out[ulong(slot) * p.n_out + first + f] = 0.0f;
        }
        return;
    }
    const ulong exp_off = ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes) + ulong(first) * p.row_bytes;
    const device float *x_cur = p.src_by_slot ? (x + ulong(slot) * p.n_in) : x;
    float acc[Q4_R1_OUT] = {};
    Q::r1(w + exp_off, p.row_bytes, x_cur, p.n_in, lane, acc);
    for (uint f = 0; f < Q4_R1_OUT; f++) {
        const float s = simd_sum(acc[f]);
        if (lane == 0) out[ulong(slot) * p.n_out + first + f] = s;
    }
}

kernel void q4_swiglu(
    const device float4 *gate [[buffer(0)]],
    const device float4 *up [[buffer(1)]],
    device float4 *out [[buffer(2)]],
    constant VecParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n / 4) return;
    const float4 g = gate[i];
    out[i] = (g / (1.0f + precise::exp(-g))) * up[i];
}

// Weighted sum over n_used experts: y[row, j] = sum_s weights[row, s] * out_e[row, s, j].
kernel void q4_moe_reduce(
    const device float4 *out_e [[buffer(0)]],
    const device float *weights [[buffer(1)]],
    device float4 *y [[buffer(2)]],
    constant Q4MoeRedParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint n4 = p.n_embd / 4;
    const uint j4 = gid.x, row = gid.y;
    if (j4 >= n4 || row >= p.n_rows) return;
    float4 sum = float4(0.0f);
    const ulong base_slot = ulong(row) * p.n_used;
    for (uint s = 0; s < p.n_used; s++) {
        sum += weights[base_slot + s] * out_e[(base_slot + s) * n4 + j4];
    }
    y[ulong(row) * n4 + j4] = sum;
}

// Fast indirect matmul for IQ types: half-warp K-split (NR0=8, 4 rows/half-warp, 16 rows/TG, grid.x=(n_out+15)/16)
// when n_in == 512 (ffn_down_exps), and 32-weights/lane (NR0=4, 8 rows/TG) otherwise, with smem LUT for <=4 KB tables.
template <typename Q>
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_moe_mat_r1_iq(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *ids [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Q4MoeR1Params &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uchar lut[Q::R1_LUT_BYTES];
    Q::load_r1_lut(lut, tid, 64);

    const uint slot = tg.z;
    if (slot >= p.n_used) return;
    const uint eid = ids[slot];
    const device float *x_cur = p.src_by_slot ? (x + ulong(slot) * p.n_in) : x;

    if (p.n_in == 512u) {
        const uint hw = lane >> 4;
        const uint ib32 = lane & 15u;
        const uint first = (tg.x * 2 + sg) * 8 + hw * 4;
        if (first >= p.n_out) return;
        if (eid >= p.n_experts) {
            if (ib32 == 0u) {
                for (uint f = 0; f < 4; f++) {
                    if (first + f < p.n_out) out[ulong(slot) * p.n_out + first + f] = 0.0f;
                }
            }
            return;
        }
        const device float *xp = x_cur + 32 * ib32;
        const float4 x0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 x1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 x2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 x3 = float4(*(const device packed_float4 *)(xp + 12));
        const float4 x4 = float4(*(const device packed_float4 *)(xp + 16));
        const float4 x5 = float4(*(const device packed_float4 *)(xp + 20));
        const float4 x6 = float4(*(const device packed_float4 *)(xp + 24));
        const float4 x7 = float4(*(const device packed_float4 *)(xp + 28));
        const float4 sx4 = float4(
            dot(x0 + x1, float4(1.0f)),
            dot(x2 + x3, float4(1.0f)),
            dot(x4 + x5, float4(1.0f)),
            dot(x6 + x7, float4(1.0f)));
        const ulong exp_off = ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes) + ulong(first) * p.row_bytes;
        const device uchar *wb = w + exp_off;
        float acc[4];
        #pragma clang loop unroll(full)
        for (uint f = 0; f < 4; f++) {
            const device uchar *wr = (first + f < p.n_out) ? (wb + ulong(f) * p.row_bytes) : wb;
            acc[f] = Q::dot32(wr, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
        }
        #pragma clang loop unroll(full)
        for (uint f = 0; f < 4; f++) {
            float s = acc[f];
            s += simd_shuffle_down(s, 8);
            s += simd_shuffle_down(s, 4);
            s += simd_shuffle_down(s, 2);
            s += simd_shuffle_down(s, 1);
            if (ib32 == 0u && first + f < p.n_out) {
                out[ulong(slot) * p.n_out + first + f] = s * Q::R1_SCALE;
            }
        }
        return;
    }

    const uint first = (tg.x * 2 + sg) * 4;
    if (first >= p.n_out) return;
    if (eid >= p.n_experts) {
        if (lane == 0u) {
            for (uint f = 0; f < 4; f++) {
                if (first + f < p.n_out) out[ulong(slot) * p.n_out + first + f] = 0.0f;
            }
        }
        return;
    }
    const ulong exp_off = ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes) + ulong(first) * p.row_bytes;
    const device uchar *wb = w + exp_off;
    const uint nb32 = p.n_in >> 5;
    float acc[4] = {};
    for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
        const device float *xp = x_cur + 32 * ib32;
        const float4 x0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 x1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 x2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 x3 = float4(*(const device packed_float4 *)(xp + 12));
        const float4 x4 = float4(*(const device packed_float4 *)(xp + 16));
        const float4 x5 = float4(*(const device packed_float4 *)(xp + 20));
        const float4 x6 = float4(*(const device packed_float4 *)(xp + 24));
        const float4 x7 = float4(*(const device packed_float4 *)(xp + 28));
        const float4 sx4 = float4(
            dot(x0 + x1, float4(1.0f)),
            dot(x2 + x3, float4(1.0f)),
            dot(x4 + x5, float4(1.0f)),
            dot(x6 + x7, float4(1.0f)));
        for (uint f = 0; f < 4; f++) {
            const device uchar *wr = (first + f < p.n_out) ? (wb + ulong(f) * p.row_bytes) : wb;
            acc[f] += Q::dot32(wr, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
        }
    }
    for (uint f = 0; f < 4; f++) {
        const float s = simd_sum(acc[f]) * Q::R1_SCALE;
        if (lane == 0u && first + f < p.n_out) out[ulong(slot) * p.n_out + first + f] = s;
    }
}

// Fast fused gate+up+SwiGLU for IQ types: NSG=4 (128 threads/TG), NR0=2 (8 rows/TG, same grid),
// vectorized threadgroup grid LUT (4 uint4/thread for IQ1_S/M, 1 ulong2/thread for IQ2_XXS) to eliminate
// divergent constant-cache serialization, and sequential gate -> up passes for DRAM row-buffer locality.
template <typename Q>
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_moe_gate_up_r1_iq(
    const device uchar *w_gate [[buffer(0)]],
    const device uchar *w_up [[buffer(1)]],
    const device float *x [[buffer(2)]],
    const device uint *ids [[buffer(3)]],
    device float *mid [[buffer(4)]],
    constant Q4MoeR1Params &p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uchar lut[Q::GU_LUT_BYTES];
    Q::load_gu_lut(lut, tid, 128);

    const uint first = (tg.x * 4 + sg) * 2;
    const uint slot = tg.z;
    if (first >= p.n_out || slot >= p.n_used) return;
    const uint eid = ids[slot];
    if (eid >= p.n_experts) {
        if (lane == 0) {
            if (first < p.n_out) mid[ulong(slot) * p.n_out + first] = 0.0f;
            if (first + 1 < p.n_out) mid[ulong(slot) * p.n_out + first + 1] = 0.0f;
        }
        return;
    }
    const ulong exp_off = ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes) + ulong(first) * p.row_bytes;
    const device uchar *wg0 = w_gate + exp_off;
    const device uchar *wg1 = (first + 1 < p.n_out) ? (wg0 + p.row_bytes) : wg0;
    const device uchar *wu0 = w_up + exp_off;
    const device uchar *wu1 = (first + 1 < p.n_out) ? (wu0 + p.row_bytes) : wu0;
    const uint nb32 = p.n_in >> 5;
    float g0 = 0.0f, g1 = 0.0f;
    for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
        const device float *xp = x + 32 * ib32;
        const float4 x0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 x1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 x2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 x3 = float4(*(const device packed_float4 *)(xp + 12));
        const float4 x4 = float4(*(const device packed_float4 *)(xp + 16));
        const float4 x5 = float4(*(const device packed_float4 *)(xp + 20));
        const float4 x6 = float4(*(const device packed_float4 *)(xp + 24));
        const float4 x7 = float4(*(const device packed_float4 *)(xp + 28));
        const float4 sx4 = float4(
            dot(x0 + x1, float4(1.0f)), dot(x2 + x3, float4(1.0f)),
            dot(x4 + x5, float4(1.0f)), dot(x6 + x7, float4(1.0f)));
        g0 += Q::dot32_gu(wg0, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
        g1 += Q::dot32_gu(wg1, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
    }
    float u0 = 0.0f, u1 = 0.0f;
    for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
        const device float *xp = x + 32 * ib32;
        const float4 x0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 x1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 x2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 x3 = float4(*(const device packed_float4 *)(xp + 12));
        const float4 x4 = float4(*(const device packed_float4 *)(xp + 16));
        const float4 x5 = float4(*(const device packed_float4 *)(xp + 20));
        const float4 x6 = float4(*(const device packed_float4 *)(xp + 24));
        const float4 x7 = float4(*(const device packed_float4 *)(xp + 28));
        const float4 sx4 = float4(
            dot(x0 + x1, float4(1.0f)), dot(x2 + x3, float4(1.0f)),
            dot(x4 + x5, float4(1.0f)), dot(x6 + x7, float4(1.0f)));
        u0 += Q::dot32_gu(wu0, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
        u1 += Q::dot32_gu(wu1, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
    }
    const float sg0 = simd_sum(g0) * Q::R1_SCALE;
    const float su0 = simd_sum(u0) * Q::R1_SCALE;
    const float sg1 = simd_sum(g1) * Q::R1_SCALE;
    const float su1 = simd_sum(u1) * Q::R1_SCALE;
    if (lane == 0u) {
        mid[ulong(slot) * p.n_out + first] = (sg0 / (1.0f + precise::exp(-sg0))) * su0;
        if (first + 1 < p.n_out) mid[ulong(slot) * p.n_out + first + 1] = (sg1 / (1.0f + precise::exp(-sg1))) * su1;
    }
}

#define Q4_MOE_R1(NAME, Q) \
    template [[host_name("q4_moe_gate_up_r1_" NAME)]] kernel void q4_moe_gate_up_r1<Q>( \
        const device uchar *, const device uchar *, const device float *, const device uint *, device float *, \
        constant Q4MoeR1Params &, uint3, uint, uint); \
    template [[host_name("q4_moe_mat_r1_" NAME)]] kernel void q4_moe_mat_r1<Q>( \
        const device uchar *, const device float *, const device uint *, device float *, \
        constant Q4MoeR1Params &, uint3, uint, uint);
#define Q4_MOE_R1_IQ(NAME, Q) \
    template [[host_name("q4_moe_gate_up_r1_" NAME)]] kernel void q4_moe_gate_up_r1_iq<Q>( \
        const device uchar *, const device uchar *, const device float *, const device uint *, device float *, \
        constant Q4MoeR1Params &, uint3, uint, uint, uint); \
    template [[host_name("q4_moe_mat_r1_" NAME)]] kernel void q4_moe_mat_r1_iq<Q>( \
        const device uchar *, const device float *, const device uint *, device float *, \
        constant Q4MoeR1Params &, uint3, uint, uint, uint);
Q4_MOE_R1("f32",     Q4F32)
Q4_MOE_R1("bf16",    Q4BF16)
Q4_MOE_R1("q8_0",    Q4Q8_0)
Q4_MOE_R1("iq4_nl",  Q4IQ4_NL)
Q4_MOE_R1("q4_K",    Q4Q4_K)
Q4_MOE_R1("q5_K",    Q4Q5_K)
Q4_MOE_R1_IQ("iq2_xxs", Q4IQ2_XXS)
Q4_MOE_R1_IQ("iq2_xs",  Q4IQ2_XS)
Q4_MOE_R1_IQ("iq2_s",   Q4IQ2_S)
Q4_MOE_R1_IQ("iq1_s",   Q4IQ1_S)
Q4_MOE_R1_IQ("iq1_m",   Q4IQ1_M)
#undef Q4_MOE_R1
#undef Q4_MOE_R1_IQ

// ---------- Q4Moe grouped multi-row (rows = 2..512) ----------

struct Q4GroupParams  { uint n_rows, n_experts, n_used, max_tiles; };
struct Q4MoeGrpParams { uint n_in, n_out, row_bytes, n_experts, n_used, src_by_entry; };

constant uint Q4_MOE_R = 32;
constant uint Q4_MOE_O = 64;
constant uint Q4_MOE_K = 32;
constant uint Q4_MOE_KS = 36;
constant uint Q4_MOE_THREADS = 256;

// Groups (row, slot) entries by expert ID and emits 32-row tile descriptors.
// Single threadgroup of 256 threads; supports up to 1024 experts.
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_moe_group(
    const device uint *ids [[buffer(0)]],
    device uint *tiles [[buffer(1)]],
    device uint *entries [[buffer(2)]],
    constant Q4GroupParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint cnt[1024];
    threadgroup atomic_uint pos[1024];

    for (uint e = tid; e < p.n_experts; e += 256) {
        atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = p.n_rows * p.n_used;
    for (uint idx = tid; idx < total; idx += 256) {
        const uint eid = ids[idx];
        if (eid < p.n_experts) atomic_fetch_add_explicit(&cnt[eid], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint base = 0;
        uint tile = 0;
        for (uint e = 0; e < p.n_experts; e++) {
            const uint n = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            atomic_store_explicit(&pos[e], base, memory_order_relaxed);
            for (uint k = 0; k < n && tile < p.max_tiles; k += Q4_MOE_R) {
                tiles[1 + 3 * tile]     = e;
                tiles[1 + 3 * tile + 1] = base + k;
                tiles[1 + 3 * tile + 2] = min(Q4_MOE_R, n - k);
                tile++;
            }
            base += n;
        }
        tiles[0] = tile;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < total; idx += 256) {
        const uint eid = ids[idx];
        if (eid < p.n_experts) {
            const uint d = atomic_fetch_add_explicit(&pos[eid], 1u, memory_order_relaxed);
            entries[d] = idx;
        }
    }
}

// Grouped MoE matmul: reads each expert's weights once per 32-token tile.
template <typename Q>
[[max_total_threads_per_threadgroup(Q4_MOE_THREADS)]]
kernel void q4_moe_mm_grouped(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *tiles [[buffer(2)]],
    const device uint *entries [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Q4MoeGrpParams &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tg.y >= tiles[0]) return;

    threadgroup union {
        struct {
            float xs[Q4_MOE_R * Q4_MOE_KS];
            float ws[Q4_MOE_O * Q4_MOE_KS];
        } k;
        float out[Q4_MOE_R * Q4_MOE_O];
    } smem;
    threadgroup uchar lut[Q::LUT_BYTES];
    threadgroup uint ent[Q4_MOE_R];

    const uint eid   = tiles[1 + 3 * tg.y];
    const uint ebase = tiles[1 + 3 * tg.y + 1];
    const uint nr    = min(tiles[1 + 3 * tg.y + 2], Q4_MOE_R);
    if (tid < nr) ent[tid] = entries[ebase + tid];
    Q::load_lut(lut, tid, Q4_MOE_THREADS);
    if (Q::LUT_BYTES <= 16) threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint o0 = tg.x * Q4_MOE_O;
    const uint wo = tid >> 2, part = tid & 3u;
    const bool w_ok = (o0 + wo < p.n_out) && (eid < p.n_experts);
    const ulong exp_off = (eid < p.n_experts) ? ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes) : 0UL;
    const device uchar *wrow = w + exp_off + ulong(w_ok ? (o0 + wo) : 0u) * p.row_bytes;

    const uint sr = 8 * (sg >> 1), so = 32 * (sg & 1u);
    const bool sg_active = (sr < nr) && (o0 + so < p.n_out);
    const uint xr = tid >> 3, xc = (tid & 7u) * 4;
    const uint src_row = (xr < nr) ? (p.src_by_entry ? ent[xr] : (ent[xr] / p.n_used)) : 0u;

    simdgroup_float8x8 acc[4];
    if (sg_active) {
        for (uint c = 0; c < 4; c++) acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k = 0; k < p.n_in; k += Q4_MOE_K) {
        const float4 xv = (xr < nr)
            ? float4(*(const device packed_float4 *)(x + ulong(src_row) * p.n_in + k + xc))
            : float4(0.0f);
        *(threadgroup float4 *)(smem.k.xs + xr * Q4_MOE_KS + xc) = xv;

        float4 wv0 = float4(0.0f), wv1 = float4(0.0f);
        if (w_ok) Q::decode8(wrow, k, part, lut, wv0, wv1);
        q4_store8_ws_row(smem.k.ws + wo * Q4_MOE_KS, part, wv0, wv1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            for (uint kk = 0; kk < Q4_MOE_K; kk += 8) {
                simdgroup_float8x8 xa;
                simdgroup_load(xa, smem.k.xs + sr * Q4_MOE_KS + kk, Q4_MOE_KS);
                simdgroup_float8x8 wb[4];
                for (uint c = 0; c < 4; c++) simdgroup_load(wb[c], smem.k.ws + (so + 8 * c) * Q4_MOE_KS + kk, Q4_MOE_KS, ulong2(0, 0), true);
                for (uint c = 0; c < 4; c++) simdgroup_multiply_accumulate(acc[c], xa, wb[c], acc[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        for (uint c = 0; c < 4; c++)
            simdgroup_store(acc[c], smem.out + sr * Q4_MOE_O + so + 8 * c, Q4_MOE_O);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < Q4_MOE_R * Q4_MOE_O; e += Q4_MOE_THREADS) {
        const uint r = e >> 6, c = e & 63u;
        if (r < nr && o0 + c < p.n_out) y[ulong(ent[r]) * p.n_out + o0 + c] = smem.out[e];
    }
}

#define Q4_MOE_GRP(NAME, Q) \
    template [[host_name("q4_moe_grp_" NAME)]] kernel void q4_moe_mm_grouped<Q>( \
        const device uchar *, const device float *, const device uint *, const device uint *, device float *, \
        constant Q4MoeGrpParams &, uint2, uint, uint);
Q4_MOE_GRP("f32",     Q4F32)
Q4_MOE_GRP("bf16",    Q4BF16)
Q4_MOE_GRP("q8_0",    Q4Q8_0)
Q4_MOE_GRP("iq4_nl",  Q4IQ4_NL)
Q4_MOE_GRP("q4_K",    Q4Q4_K)
Q4_MOE_GRP("q5_K",    Q4Q5_K)
Q4_MOE_GRP("iq2_xxs", Q4IQ2_XXS)
Q4_MOE_GRP("iq2_xs",  Q4IQ2_XS)
Q4_MOE_GRP("iq2_s",   Q4IQ2_S)
Q4_MOE_GRP("iq1_s",   Q4IQ1_S)
Q4_MOE_GRP("iq1_m",   Q4IQ1_M)
#undef Q4_MOE_GRP

// ---------- Shared expert sigmoid gate + residual add ----------

struct Q4ShexpParams { uint n_rows, n_embd; };

// Fused routed MoE weighted sum + shared expert sigmoid gate add:
// g = sigmoid(dot(x[row], gate_inp)); y[row] = g * sh_out[row] + sum_s weights[row, s] * out_e[row, s].
struct Q4MoeRedShParams { uint n_rows, n_embd, n_used; };

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_moe_reduce_shexp(
    const device float4 *out_e [[buffer(0)]],
    const device float *weights [[buffer(1)]],
    const device float4 *x [[buffer(2)]],
    const device float4 *gate_inp [[buffer(3)]],
    const device float4 *sh_out [[buffer(4)]],
    device float4 *y [[buffer(5)]],
    constant Q4MoeRedShParams &p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.n_rows) return;
    threadgroup float part[8];
    threadgroup float g_shared;
    const uint n4 = p.n_embd / 4;
    const device float4 *xr = x + ulong(row) * n4;
    float sum = 0.0f;
    for (uint i = tid; i < n4; i += 256) sum += dot(xr[i], gate_inp[i]);
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = lane < 8 ? part[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) g_shared = 1.0f / (1.0f + precise::exp(-s));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g = g_shared;
    const device float4 *sr = sh_out + ulong(row) * n4;
    device float4 *yr = y + ulong(row) * n4;
    const ulong base_slot = ulong(row) * p.n_used;
    for (uint i = tid; i < n4; i += 256) {
        float4 acc = g * sr[i];
        for (uint s = 0; s < p.n_used; s++) {
            acc += weights[base_slot + s] * out_e[(base_slot + s) * n4 + i];
        }
        yr[i] = acc;
    }
}

// Fused MoE routed reduce + sigmoid-gated shared expert + HC residual combine + next HC grouped RMSNorm.
// Eliminates block_out round-trip, one dispatch, and one full-GPU barrier on every non-PLE MoE layer (39/token).
// Grid: [hc, n_rows, 1], threads: [256, 1, 1].
struct Q4MoeHcParams { uint n_rows, n_embd, n_used, hc; float eps; };

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_moe_reduce_shexp_hc_norm(
    const device float4 *out_e [[buffer(0)]],
    const device float *weights [[buffer(1)]],
    const device float4 *x [[buffer(2)]],
    const device float4 *gate_inp [[buffer(3)]],
    const device float4 *sh_out [[buffer(4)]],
    device float4 *h [[buffer(5)]],
    const device float *inject [[buffer(6)]],
    const device float4 *gamma [[buffer(7)]],
    device float4 *xn [[buffer(8)]],
    constant Q4MoeHcParams &p [[buffer(9)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint s = tgpig.x, row = tgpig.y;
    if (s >= p.hc || row >= p.n_rows) return;
    threadgroup float part[8];
    threadgroup float scalar_shared;
    const uint n4 = p.n_embd / 4;

    const device float4 *xr_in = x + ulong(row) * n4;
    float gsum = 0.0f;
    for (uint i = tid; i < n4; i += 256) gsum += dot(xr_in[i], gate_inp[i]);
    gsum = simd_sum(gsum);
    if (lane == 0) part[sg] = gsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float acc = lane < 8 ? part[lane] : 0.0f;
        acc = simd_sum(acc);
        if (lane == 0) scalar_shared = 1.0f / (1.0f + precise::exp(-acc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g = scalar_shared;

    const float w_inj = 2.0f / (1.0f + exp(-inject[ulong(row) * p.hc + s]));
    const ulong base_slot = ulong(row) * p.n_used;
    const ulong off4 = (ulong(row) * p.hc + s) * n4;
    const device float4 *sr = sh_out + ulong(row) * n4;
    device float4 *hr = h + off4;

    float4 reg[4];
    float sq = 0.0f;
    uint k = 0;
    for (uint i = tid; i < n4; i += 256, k++) {
        float4 bo = g * sr[i];
        for (uint u = 0; u < p.n_used; u++) {
            bo += weights[base_slot + u] * out_e[(base_slot + u) * n4 + i];
        }
        const float4 v = hr[i] + bo * w_inj;
        hr[i] = v;
        if (k < 4) reg[k] = v;
        sq += dot(v, v);
    }
    sq = simd_sum(sq);
    if (lane == 0) part[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float acc = lane < 8 ? part[lane] : 0.0f;
        acc = simd_sum(acc);
        if (lane == 0) scalar_shared = rsqrt(acc / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = scalar_shared;

    const device float4 *gr_w = gamma + ulong(s) * n4;
    device float4 *xn_out = xn + off4;
    k = 0;
    for (uint i = tid; i < n4; i += 256, k++) {
        const float4 v = (k < 4) ? reg[k] : hr[i];
        xn_out[i] = v * inv * gr_w[i];
    }
}

// 2-pass parallel argmax over n_vocab logits (ties break to lower token ID).
// Pass 1: 64 TGs x 256 threads -> writes 64 partial (val, idx) pairs to part_val / part_idx.
// Pass 2: 1 TG x 64 threads -> reduces 64 pairs and writes winning uint token ID to out_id[0].
struct Q4ArgmaxParams { uint n_vocab, n_parts; };

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_argmax_part(
    const device float *logits [[buffer(0)]],
    device float *part_val [[buffer(1)]],
    device uint *part_idx [[buffer(2)]],
    constant Q4ArgmaxParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint stride = p.n_parts * 256u;
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = tg * 256u + tid; i < p.n_vocab; i += stride) {
        q4_better(bv, bi, logits[i], i);
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_down(bv, o);
        const uint oi = simd_shuffle_down(bi, o);
        q4_better(bv, bi, ov, oi);
    }
    threadgroup float pv[8];
    threadgroup uint pi[8];
    if (lane == 0) { pv[sg] = bv; pi[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        bv = lane < 8 ? pv[lane] : -INFINITY;
        bi = lane < 8 ? pi[lane] : 0xFFFFFFFFu;
        for (ushort o = 4; o > 0; o >>= 1) {
            const float ov = simd_shuffle_down(bv, o);
            const uint oi = simd_shuffle_down(bi, o);
            q4_better(bv, bi, ov, oi);
        }
        if (lane == 0) {
            part_val[tg] = bv;
            part_idx[tg] = bi;
        }
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4_argmax_final(
    const device float *part_val [[buffer(0)]],
    const device uint *part_idx [[buffer(1)]],
    device uint *out_id [[buffer(2)]],
    constant Q4ArgmaxParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    float bv = tid < p.n_parts ? part_val[tid] : -INFINITY;
    uint bi = tid < p.n_parts ? part_idx[tid] : 0xFFFFFFFFu;
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_down(bv, o);
        const uint oi = simd_shuffle_down(bi, o);
        q4_better(bv, bi, ov, oi);
    }
    threadgroup float pv[2];
    threadgroup uint pi[2];
    if (lane == 0) { pv[sg] = bv; pi[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        bv = pv[0]; bi = pi[0];
        q4_better(bv, bi, pv[1], pi[1]);
        out_id[0] = (bi == 0xFFFFFFFFu) ? 0u : bi;
    }
}

// For each row: g = sigmoid(dot(x[row], gate_inp)); y[row] += g * sh_out[row].
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_shexp_gate_add(
    const device float4 *x [[buffer(0)]],
    const device float4 *gate_inp [[buffer(1)]],
    const device float4 *sh_out [[buffer(2)]],
    device float4 *y [[buffer(3)]],
    constant Q4ShexpParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.n_rows) return;
    threadgroup float part[8];
    threadgroup float g_shared;
    const uint n4 = p.n_embd / 4;
    const device float4 *xr = x + ulong(row) * n4;
    float sum = 0.0f;
    for (uint i = tid; i < n4; i += 256) sum += dot(xr[i], gate_inp[i]);
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = lane < 8 ? part[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) g_shared = 1.0f / (1.0f + precise::exp(-s));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g = g_shared;
    const device float4 *sr = sh_out + ulong(row) * n4;
    device float4 *yr = y + ulong(row) * n4;
    for (uint i = tid; i < n4; i += 256) yr[i] += g * sr[i];
}
