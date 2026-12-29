// Inkling 2 kernels: quantized matrix products, BF16 embed+norm, head+argmax, and routed MoE.
// Quantization block layouts, IQ3_XXS grid, and dequantization formulas ported from llama.cpp (MIT):
//   llama.cpp/ggml-common.h
//   llama.cpp/kernels/dequantize.h
//   llama.cpp/kernels/mul_mv.metal
//   llama.cpp/kernels/mul_mm.metal

static inline float ink_half(const device uchar *p) { return float(*(const device half *)p); }
static inline uint  ink_u16(const device uchar *p)  { return uint(*(const device ushort *)p); }
static inline uint  ink_u32(const device uchar *p)  { return as_type<uint>(ushort2(*(const device packed_ushort2 *)p)); }

static inline uint ink_iq2_signs(uint s7) {
    return s7 | ((popcount(s7) & 1u) << 7);
}

static inline float ink_iq3_dot8(uint g1, uint g2, uint s, float4 x0, float4 x1) {
    const half4 a0 = half4(as_type<uchar4>(g1));
    const half4 a1 = half4(as_type<uchar4>(g2));
    const ushort4 m0 = (ushort4(s) << ushort4(15u, 14u, 13u, 12u)) & 0x8000u;
    const ushort4 m1 = (ushort4(s) << ushort4(11u, 10u,  9u,  8u)) & 0x8000u;
    return dot(float4(as_type<half4>(as_type<ushort4>(a0) | m0)), x0)
         + dot(float4(as_type<half4>(as_type<ushort4>(a1) | m1)), x1);
}

static inline void ink_iq3_decode8(uint g1, uint g2, uint s, float dl, thread float4 &v0, thread float4 &v1) {
    const half4 a0 = half4(as_type<uchar4>(g1));
    const half4 a1 = half4(as_type<uchar4>(g2));
    const ushort4 m0 = (ushort4(s) << ushort4(15u, 14u, 13u, 12u)) & 0x8000u;
    const ushort4 m1 = (ushort4(s) << ushort4(11u, 10u,  9u,  8u)) & 0x8000u;
    v0 = float4(as_type<half4>(as_type<ushort4>(a0) | m0)) * dl;
    v1 = float4(as_type<half4>(as_type<ushort4>(a1) | m1)) * dl;
}

// Ported from llama.cpp (MIT) llama.cpp/ggml-common.h
constant uint ink_iq3xxs_grid[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

// ---------- InkMm decode (rows == 1) ----------

// F32 decode supporting arbitrary n_in (multiple of 4), including n_in = 64 (loop control).
// Grid: [(n_out + 3) / 4, 1, 1], threads: [64, 1, 1] (NSG=2, NR0=2 -> 4 rows/TG).
[[max_total_threads_per_threadgroup(64)]]
kernel void ink_mm_r1_f32(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first = (tg * 2 + sg) * 2;
    if (first >= p.n_out) return;
    const uint n4 = p.n_in >> 2;
    const device float4 *x4 = (const device float4 *)x;
    if (n4 == 16u) {
        const uint hw = lane >> 4;
        const uint il = lane & 15u;
        const uint row = first + hw;
        if (row >= p.n_out) return;
        const device float4 *wr = (const device float4 *)(w + ulong(row) * p.row_bytes);
        float s = dot(wr[il], x4[il]);
        s += simd_shuffle_down(s, 8);
        s += simd_shuffle_down(s, 4);
        s += simd_shuffle_down(s, 2);
        s += simd_shuffle_down(s, 1);
        if (il == 0u) y[row] = s;
        return;
    }
    const device float4 *w0 = (const device float4 *)(w + ulong(first) * p.row_bytes);
    const device float4 *w1 = (first + 1 < p.n_out) ? (const device float4 *)(w + ulong(first + 1) * p.row_bytes) : w0;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint i = lane; i < n4; i += 32) {
        const float4 xv = x4[i];
        s0 += dot(w0[i], xv);
        s1 += dot(w1[i], xv);
    }
    const float r0 = simd_sum(s0);
    const float r1 = simd_sum(s1);
    if (lane == 0u) {
        y[first] = r0;
        if (first + 1 < p.n_out) y[first + 1] = r1;
    }
}

// IQ4_NL decode supporting any n_in multiple of 32 (e.g. 1152 = 9 * 128 -> 0 idle lanes).
// Half-warp (16 lanes) = 4 blocks (128 weights/iter), 2 rows/half-warp -> 4 rows/SG, 8 rows/TG.
// Grid: [(n_out + 7) / 8, 1, 1], threads: [64, 1, 1] (NSG=2).
[[max_total_threads_per_threadgroup(64)]]
kernel void ink_mm_r1_iq4_nl(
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

    const uint hw = lane >> 4;
    const uint hl = lane & 15u;
    const uint first = (tg * 4 + sg * 2 + hw) * 2;
    if (first >= p.n_out) return;
    const uint nb = p.n_in >> 5;
    const uint ib_loc = hl >> 2;
    const uint l = hl & 3u;
    const uint qoff = 2 + 8 * (l & 1u);
    const uint shift = 4u * (l >> 1);

    const device uchar *w0 = w + ulong(first) * p.row_bytes;
    const device uchar *w1 = (first + 1 < p.n_out) ? (w0 + p.row_bytes) : w0;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint ib = ib_loc; ib < nb; ib += 4) {
        const uint k = (ib << 5) + (l << 3);
        const float4 x0 = float4(*(const device packed_float4 *)(x + k));
        const float4 x1 = float4(*(const device packed_float4 *)(x + k + 4));
        const ulong boff = ulong(ib) * 18;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            const device uchar *blk = (r == 0 ? w0 : w1) + boff;
            const uchar4 c0 = as_type<uchar4>((ink_u32(blk + qoff) >> shift) & 0x0F0F0F0Fu);
            const uchar4 c1 = as_type<uchar4>((ink_u32(blk + qoff + 4) >> shift) & 0x0F0F0F0Fu);
            const float4 wv0(ktab[c0.x], ktab[c0.y], ktab[c0.z], ktab[c0.w]);
            const float4 wv1(ktab[c1.x], ktab[c1.y], ktab[c1.z], ktab[c1.w]);
            const float v = ink_half(blk) * (dot(wv0, x0) + dot(wv1, x1));
            if (r == 0) s0 += v;
            else        s1 += v;
        }
    }
    s0 += simd_shuffle_down(s0, 8); s0 += simd_shuffle_down(s0, 4); s0 += simd_shuffle_down(s0, 2); s0 += simd_shuffle_down(s0, 1);
    s1 += simd_shuffle_down(s1, 8); s1 += simd_shuffle_down(s1, 4); s1 += simd_shuffle_down(s1, 2); s1 += simd_shuffle_down(s1, 1);
    if (hl == 0u) {
        y[first] = s0;
        if (first + 1 < p.n_out) y[first + 1] = s1;
    }
}

// Q2_0 (type 42: 64 weights, half d + 16 bytes qs, value = d*(bits-1)) decode for any n_in multiple of 64.
// Grid: [(n_out + 7) / 8, 1, 1], threads: [128, 1, 1] (NSG=4, NR0=2 -> 8 rows/TG).
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_mm_r1_q2_0(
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
    const uint nc = p.n_in >> 4; // 16-weight chunks (4 per Q2_0 block)
    const device uchar *w0 = w + ulong(first) * p.row_bytes;
    const device uchar *w1 = (first + 1 < p.n_out) ? (w0 + p.row_bytes) : w0;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint c = lane; c < nc; c += 32) {
        const device float4 *x4 = (const device float4 *)(x + 16 * c);
        const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        const float4 xt0(x0.x, x1.x, x2.x, x3.x);
        const float4 xt1(x0.y, x1.y, x2.y, x3.y);
        const float4 xt2(x0.z, x1.z, x2.z, x3.z);
        const float4 xt3(x0.w, x1.w, x2.w, x3.w);
        const float sumx = dot((xt0 + xt1) + (xt2 + xt3), float4(1.0f));
        const ulong boff = ulong(c >> 2) * 18;
        const uint qoff = 2 + 4 * (c & 3u);
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            const device uchar *blk = (r == 0 ? w0 : w1) + boff;
            const uint q = ink_u32(blk + qoff);
            const float acc = dot(float4(as_type<uchar4>((q     ) & 0x03030303u)), xt0)
                            + dot(float4(as_type<uchar4>((q >> 2) & 0x03030303u)), xt1)
                            + dot(float4(as_type<uchar4>((q >> 4) & 0x03030303u)), xt2)
                            + dot(float4(as_type<uchar4>((q >> 6) & 0x03030303u)), xt3)
                            - sumx;
            if (r == 0) s0 += ink_half(blk) * acc;
            else        s1 += ink_half(blk) * acc;
        }
    }
    const float r0 = simd_sum(s0);
    const float r1 = simd_sum(s1);
    if (lane == 0u) {
        y[first] = r0;
        if (first + 1 < p.n_out) y[first + 1] = r1;
    }
}

// IQ4_XS (type 23: 256 weights, 136 B) decode.
// 32 lanes = 1 full superblock (8 weights/lane -> 0 idle lanes for nb=9/12, low reg pressure).
// Grid: [(n_out + 7) / 8, 1, 1], threads: [128, 1, 1] (NSG=4, NR0=2 -> 8 rows/TG).
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_mm_r1_iq4_xs(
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

    const uint first = (tg * 4 + sg) * 2;
    if (first >= p.n_out) return;
    const uint nb = p.n_in >> 8;
    const uint ib = lane >> 2;
    const uint l = lane & 3u;
    const uint sc_byte = 4 + (ib >> 1);
    const uint sc_shift = 4u * (ib & 1u);
    const uint sh_shift = 2u * ib;
    const uint q_off = 8 + 16 * ib + 8 * (l & 1u);
    const uint q_shift = 4u * (l >> 1);

    const device uchar *w0 = w + ulong(first) * p.row_bytes;
    const device uchar *w1 = (first + 1 < p.n_out) ? (w0 + p.row_bytes) : w0;
    const device float *xp = x + 8 * lane;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        const float4 x0 = float4(*(const device packed_float4 *)(xp));
        const float4 x1 = float4(*(const device packed_float4 *)(xp + 4));
        const ulong boff = ulong(b) * 136;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            const device uchar *blk = (r == 0 ? w0 : w1) + boff;
            const uchar4 c0 = as_type<uchar4>((ink_u32(blk + q_off) >> q_shift) & 0x0F0F0F0Fu);
            const uchar4 c1 = as_type<uchar4>((ink_u32(blk + q_off + 4) >> q_shift) & 0x0F0F0F0Fu);
            const float4 wv0(ktab[c0.x], ktab[c0.y], ktab[c0.z], ktab[c0.w]);
            const float4 wv1(ktab[c1.x], ktab[c1.y], ktab[c1.z], ktab[c1.w]);
            const uint ls = ((uint(blk[sc_byte]) >> sc_shift) & 15u) | (((ink_u16(blk + 2) >> sh_shift) & 3u) << 4);
            const float dl = ink_half(blk) * float(int(ls) - 32);
            const float v = dl * (dot(wv0, x0) + dot(wv1, x1));
            if (r == 0) s0 += v;
            else        s1 += v;
        }
        xp += 256;
    }
    const float r0 = simd_sum(s0);
    const float r1 = simd_sum(s1);
    if (lane == 0u) {
        y[first] = r0;
        if (first + 1 < p.n_out) y[first + 1] = r1;
    }
}

// Q6_K (type 14: 256 weights, 210 B) decode.
// Grid: [(n_out + 3) / 4, 1, 1], threads: [64, 1, 1] (NSG=2, NR0=2 -> 4 rows/TG).
[[max_total_threads_per_threadgroup(64)]]
kernel void ink_mm_r1_q6_K(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first = (tg * 2 + sg) * 2;
    if (first >= p.n_out) return;
    const uint nb = p.n_in >> 8;
    const uint ix = lane >> 4;
    const uint it = lane & 15u;
    const uint ip = it >> 3;
    const uint il = it & 7u;
    const uint l0 = 4 * il;
    const uint is = 8 * ip + (l0 >> 4);
    const uint q_off_l = 64 * ip + l0;
    const uint q_off_h = 128 + 32 * ip + l0;

    const device uchar *w0 = w + ulong(first) * p.row_bytes;
    const device uchar *w1 = (first + 1 < p.n_out) ? (w0 + p.row_bytes) : w0;
    const device float *yp = x + ix * 256 + 128 * ip + l0;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint ibl = ix; ibl < nb; ibl += 2) {
        const float4 y0 = float4(*(const device packed_float4 *)(yp +  0));
        const float4 y1 = float4(*(const device packed_float4 *)(yp + 32));
        const float4 y2 = float4(*(const device packed_float4 *)(yp + 64));
        const float4 y3 = float4(*(const device packed_float4 *)(yp + 96));
        const ulong boff = ulong(ibl) * 210;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            const device uchar *blk = (r == 0 ? w0 : w1) + boff;
            const uint q1v = ink_u32(blk + q_off_l);
            const uint q2v = ink_u32(blk + q_off_l + 32);
            const uint qhv = ink_u32(blk + q_off_h);
            const device char *sc = (const device char *)(blk + 192 + is);
            const float4 v0 = float4(as_type<char4>((q1v & 0x0F0F0F0Fu) | ((qhv & 0x03030303u) << 4)) - char4(32));
            const float4 v1 = float4(as_type<char4>((q2v & 0x0F0F0F0Fu) | ((qhv & 0x0C0C0C0Cu) << 2)) - char4(32));
            const float4 v2 = float4(as_type<char4>(((q1v >> 4) & 0x0F0F0F0Fu) | (qhv & 0x30303030u)) - char4(32));
            const float4 v3 = float4(as_type<char4>(((q2v >> 4) & 0x0F0F0F0Fu) | ((qhv & 0xC0C0C0C0u) >> 2)) - char4(32));
            const float acc = dot(v0, y0) * float(sc[0])
                            + dot(v1, y1) * float(sc[2])
                            + dot(v2, y2) * float(sc[4])
                            + dot(v3, y3) * float(sc[6]);
            if (r == 0) s0 += ink_half(blk + 208) * acc;
            else        s1 += ink_half(blk + 208) * acc;
        }
        yp += 2 * 256;
    }
    const float r0 = simd_sum(s0);
    const float r1 = simd_sum(s1);
    if (lane == 0u) {
        y[first] = r0;
        if (first + 1 < p.n_out) y[first + 1] = r1;
    }
}

// IQ3_XXS (type 18: 256 weights, 98 B) decode with 1 KB threadgroup grid LUT.
// Grid: [(n_out + 7) / 8, 1, 1], threads: [128, 1, 1] (NSG=4, NR0=2 -> 8 rows/TG).
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_mm_r1_iq3_xxs(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint tab[256];
    tab[tid] = ink_iq3xxs_grid[tid];
    tab[tid + 128] = ink_iq3xxs_grid[tid + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint first = (tg * 4 + sg) * 2;
    if (first >= p.n_out) return;
    const uint nb32 = p.n_in >> 5;
    const device uchar *w0 = w + ulong(first) * p.row_bytes;
    const device uchar *w1 = (first + 1 < p.n_out) ? (w0 + p.row_bytes) : w0;
    float s0 = 0.0f, s1 = 0.0f;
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
        const ulong boff = ulong(ib32 >> 3) * 98;
        const uint ib = ib32 & 7u;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            const device uchar *blk = (r == 0 ? w0 : w1) + boff;
            const ushort4 q4 = ushort4(*(const device packed_ushort4 *)(blk + 2 + 8 * ib));
            const uint qlo = as_type<uint>(q4.xy);
            const uint qhi = as_type<uint>(q4.zw);
            const uint aux32 = ink_u32(blk + 66 + 4 * ib);
            const float dl = ink_half(blk) * (0.5f + float(aux32 >> 28));
            float sum = ink_iq3_dot8(tab[(qlo      ) & 255u], tab[(qlo >>  8) & 255u], ink_iq2_signs((aux32      ) & 127u), x0, x1);
            sum      += ink_iq3_dot8(tab[(qlo >> 16) & 255u], tab[(qlo >> 24)       ], ink_iq2_signs((aux32 >>  7) & 127u), x2, x3);
            sum      += ink_iq3_dot8(tab[(qhi      ) & 255u], tab[(qhi >>  8) & 255u], ink_iq2_signs((aux32 >> 14) & 127u), x4, x5);
            sum      += ink_iq3_dot8(tab[(qhi >> 16) & 255u], tab[(qhi >> 24)       ], ink_iq2_signs((aux32 >> 21) & 127u), x6, x7);
            if (r == 0) s0 += dl * sum;
            else        s1 += dl * sum;
        }
    }
    const float r0 = simd_sum(s0) * 0.5f;
    const float r1 = simd_sum(s1) * 0.5f;
    if (lane == 0u) {
        y[first] = r0;
        if (first + 1 < p.n_out) y[first + 1] = r1;
    }
}

// ---------- InkMm prompt (rows = 2..512) ----------

constant uint INK_PRE_R = 64;
constant uint INK_PRE_O = 64;
constant uint INK_PRE_K = 32;
constant uint INK_PRE_KS = 36;
constant uint INK_PRE_THREADS = 256;

static inline void ink_store8_ws_row(threadgroup float *ws_row, uint part, float4 v0, float4 v1) {
    threadgroup float4 *dst = (threadgroup float4 *)(ws_row + 8 * part);
    dst[0] = v0;
    dst[1] = v1;
}

struct InkF32 {
    static constexpr constant uint LUT_BYTES = 16;
    static void load_lut(threadgroup uchar *, uint, uint) {}
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *, thread float4 &v0, thread float4 &v1) {
        const device float *p = (const device float *)row + k + 8 * part;
        v0 = float4(*(const device packed_float4 *)p);
        v1 = float4(*(const device packed_float4 *)(p + 4));
    }
};

struct InkIQ4_NL {
    static constexpr constant uint LUT_BYTES = 64;
    static void load_lut(threadgroup uchar *lut, uint tid, uint nt) {
        threadgroup float *t = (threadgroup float *)lut;
        for (uint i = tid; i < 16; i += nt) t[i] = q4_kvalues_iq4nl[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *lut, thread float4 &v0, thread float4 &v1) {
        const threadgroup float *t = (const threadgroup float *)lut;
        const device uchar *p = row + ulong(k >> 5) * 18;
        const float d = ink_half(p);
        const uint qoff = 2 + 8 * (part & 1u), shift = 4u * (part >> 1);
        const uchar4 c0 = as_type<uchar4>((ink_u32(p + qoff) >> shift) & 0x0F0F0F0Fu);
        const uchar4 c1 = as_type<uchar4>((ink_u32(p + qoff + 4) >> shift) & 0x0F0F0F0Fu);
        v0 = float4(t[c0.x], t[c0.y], t[c0.z], t[c0.w]) * d;
        v1 = float4(t[c1.x], t[c1.y], t[c1.z], t[c1.w]) * d;
    }
};

struct InkQ2_0 {
    static constexpr constant uint LUT_BYTES = 16;
    static void load_lut(threadgroup uchar *, uint, uint) {}
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *, thread float4 &v0, thread float4 &v1) {
        const device uchar *p = row + ulong(k >> 6) * 18;
        const float d = ink_half(p);
        const uint half64 = (k >> 5) & 1u;
        const uint b0 = uint(p[2 + 8 * half64 + 2 * part]);
        const uint b1 = uint(p[2 + 8 * half64 + 2 * part + 1]);
        v0 = (float4(float(b0 & 3u), float((b0 >> 2) & 3u), float((b0 >> 4) & 3u), float((b0 >> 6) & 3u)) - 1.0f) * d;
        v1 = (float4(float(b1 & 3u), float((b1 >> 2) & 3u), float((b1 >> 4) & 3u), float((b1 >> 6) & 3u)) - 1.0f) * d;
    }
};

struct InkIQ4_XS {
    static constexpr constant uint LUT_BYTES = 64;
    static void load_lut(threadgroup uchar *lut, uint tid, uint nt) {
        threadgroup float *t = (threadgroup float *)lut;
        for (uint i = tid; i < 16; i += nt) t[i] = q4_kvalues_iq4nl[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *lut, thread float4 &v0, thread float4 &v1) {
        const threadgroup float *t = (const threadgroup float *)lut;
        const device uchar *p = row + ulong(k >> 8) * 136;
        const uint ib = (k >> 5) & 7u;
        const uint ls = ((uint(p[4 + (ib >> 1)]) >> (4u * (ib & 1u))) & 15u) | (((ink_u16(p + 2) >> (2u * ib)) & 3u) << 4);
        const float dl = ink_half(p) * float(int(ls) - 32);
        const uint qoff = 8 + 16 * ib + 8 * (part & 1u), shift = 4u * (part >> 1);
        const uchar4 c0 = as_type<uchar4>((ink_u32(p + qoff) >> shift) & 0x0F0F0F0Fu);
        const uchar4 c1 = as_type<uchar4>((ink_u32(p + qoff + 4) >> shift) & 0x0F0F0F0Fu);
        v0 = float4(t[c0.x], t[c0.y], t[c0.z], t[c0.w]) * dl;
        v1 = float4(t[c1.x], t[c1.y], t[c1.z], t[c1.w]) * dl;
    }
};

struct InkQ6_K {
    static constexpr constant uint LUT_BYTES = 16;
    static void load_lut(threadgroup uchar *, uint, uint) {}
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *, thread float4 &v0, thread float4 &v1) {
        const device uchar *p = row + ulong(k >> 8) * 210;
        const uint k256 = k & 255u;
        const uint ip = k256 >> 7;
        const uint quad = (k256 >> 5) & 3u;
        const uint i0 = 8 * part;
        const uint sc_idx = 8 * ip + 2 * quad + (part >> 1);
        const float dl = ink_half(p + 208) * float(((const device char *)(p + 192))[sc_idx]);
        const device uchar *ql = p + 64 * ip + 32 * (quad & 1u) + i0;
        const device uchar *qh = p + 128 + 32 * ip + i0;
        const uint lo_shift = (quad >= 2u) ? 4u : 0u;
        const uint hi_shift = 2u * quad;
        const uint lo0 = (ink_u32(ql) >> lo_shift) & 0x0F0F0F0Fu;
        const uint lo1 = (ink_u32(ql + 4) >> lo_shift) & 0x0F0F0F0Fu;
        const uint hi0 = ((ink_u32(qh) >> hi_shift) & 0x03030303u) << 4;
        const uint hi1 = ((ink_u32(qh + 4) >> hi_shift) & 0x03030303u) << 4;
        v0 = float4(as_type<char4>(lo0 | hi0) - char4(32)) * dl;
        v1 = float4(as_type<char4>(lo1 | hi1) - char4(32)) * dl;
    }
};

struct InkIQ3_XXS {
    static constexpr constant uint LUT_BYTES = 256 * 4;
    static constexpr constant uint GU_LUT_BYTES = 256 * 4;
    static constexpr constant float R1_SCALE = 0.5f;
    static void load_lut(threadgroup uchar *lut, uint tid, uint nt) {
        threadgroup uint *t = (threadgroup uint *)lut;
        for (uint i = tid; i < 256; i += nt) t[i] = ink_iq3xxs_grid[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static void load_gu_lut(threadgroup uchar *lut, uint tid, uint nt) {
        threadgroup uint *t = (threadgroup uint *)lut;
        for (uint i = tid; i < 256; i += nt) t[i] = ink_iq3xxs_grid[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static inline float dot32_gu(const device uchar *row, uint ib32, const threadgroup uchar *lut,
                                 float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4) {
        const threadgroup uint *t = (const threadgroup uint *)lut;
        const device uchar *p = row + ulong(ib32 >> 3) * 98;
        const uint ib = ib32 & 7u;
        const ushort4 q4 = ushort4(*(const device packed_ushort4 *)(p + 2 + 8 * ib));
        const uint qlo = as_type<uint>(q4.xy);
        const uint qhi = as_type<uint>(q4.zw);
        const uint aux32 = ink_u32(p + 66 + 4 * ib);
        const float dl = ink_half(p) * (0.5f + float(aux32 >> 28));
        float sum = ink_iq3_dot8(t[(qlo      ) & 255u], t[(qlo >>  8) & 255u], ink_iq2_signs((aux32      ) & 127u), x0, x1);
        sum      += ink_iq3_dot8(t[(qlo >> 16) & 255u], t[(qlo >> 24)       ], ink_iq2_signs((aux32 >>  7) & 127u), x2, x3);
        sum      += ink_iq3_dot8(t[(qhi      ) & 255u], t[(qhi >>  8) & 255u], ink_iq2_signs((aux32 >> 14) & 127u), x4, x5);
        sum      += ink_iq3_dot8(t[(qhi >> 16) & 255u], t[(qhi >> 24)       ], ink_iq2_signs((aux32 >> 21) & 127u), x6, x7);
        return dl * sum;
    }
    static void decode8(const device uchar *row, uint k, uint part, const threadgroup uchar *lut, thread float4 &v0, thread float4 &v1) {
        const threadgroup uint *t = (const threadgroup uint *)lut;
        const device uchar *p = row + ulong(k >> 8) * 98;
        const uint ib = (k >> 5) & 7u;
        const uint aux32 = ink_u32(p + 66 + 4 * ib);
        const float dl = ink_half(p) * (0.5f + float(aux32 >> 28)) * 0.5f;
        const device uchar *q3 = p + 2 + 8 * ib;
        const uint g1 = t[q3[2 * part]];
        const uint g2 = t[q3[2 * part + 1]];
        const uint s = ink_iq2_signs((aux32 >> (7u * part)) & 127u);
        ink_iq3_decode8(g1, g2, s, dl, v0, v1);
    }
};

template <typename Q>
[[max_total_threads_per_threadgroup(INK_PRE_THREADS)]]
kernel void ink_mm_pre(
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
            float xs[INK_PRE_R * INK_PRE_KS];
            float ws[INK_PRE_O * INK_PRE_KS];
        } k;
        float out[INK_PRE_R * INK_PRE_O];
    } smem;
    threadgroup uchar lut[Q::LUT_BYTES];
    Q::load_lut(lut, tid, INK_PRE_THREADS);

    const uint o0 = tg.x * INK_PRE_O, r0 = tg.y * INK_PRE_R;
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
    for (uint k = 0; k < p.n_in; k += INK_PRE_K) {
        const float4 xv0 = (r0 + xr0 < p.n_rows)
            ? float4(*(const device packed_float4 *)(x + ulong(r0 + xr0) * p.n_in + k + xc))
            : float4(0.0f);
        const float4 xv1 = (r0 + xr1 < p.n_rows)
            ? float4(*(const device packed_float4 *)(x + ulong(r0 + xr1) * p.n_in + k + xc))
            : float4(0.0f);
        *(threadgroup float4 *)(smem.k.xs + xr0 * INK_PRE_KS + xc) = xv0;
        *(threadgroup float4 *)(smem.k.xs + xr1 * INK_PRE_KS + xc) = xv1;

        float4 wv0 = float4(0.0f), wv1 = float4(0.0f);
        if (w_ok) Q::decode8(wrow, k, part, lut, wv0, wv1);
        ink_store8_ws_row(smem.k.ws + wo * INK_PRE_KS, part, wv0, wv1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
            for (uint kk = 0; kk < INK_PRE_K; kk += 8) {
                simdgroup_float8x8 xa[2], wb[4];
                for (uint a = 0; a < 2; a++) simdgroup_load(xa[a], smem.k.xs + (sr + 8 * a) * INK_PRE_KS + kk, INK_PRE_KS);
                for (uint c = 0; c < 4; c++) simdgroup_load(wb[c], smem.k.ws + (so + 8 * c) * INK_PRE_KS + kk, INK_PRE_KS, ulong2(0, 0), true);
                for (uint a = 0; a < 2; a++)
                    for (uint c = 0; c < 4; c++) simdgroup_multiply_accumulate(acc[a][c], xa[a], wb[c], acc[a][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r0 + INK_PRE_R <= p.n_rows && o0 + INK_PRE_O <= p.n_out) {
        for (uint a = 0; a < 2; a++)
            for (uint c = 0; c < 4; c++)
                simdgroup_store(acc[a][c], y + ulong(r0 + sr + 8 * a) * p.n_out + o0 + so + 8 * c, p.n_out);
        return;
    }
    if (sg_active) {
        for (uint a = 0; a < 2; a++)
            for (uint c = 0; c < 4; c++)
                simdgroup_store(acc[a][c], smem.out + (sr + 8 * a) * INK_PRE_O + so + 8 * c, INK_PRE_O);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < INK_PRE_R * INK_PRE_O; e += INK_PRE_THREADS) {
        const uint r = e / INK_PRE_O, c = e % INK_PRE_O;
        if (r0 + r < p.n_rows && o0 + c < p.n_out) y[ulong(r0 + r) * p.n_out + o0 + c] = smem.out[e];
    }
}

#define INK_MM_PRE(NAME, Q) \
    template [[host_name("ink_mm_pre_" NAME)]] kernel void ink_mm_pre<Q>( \
        const device uchar *, const device float *, device float *, constant MmParams &, uint2, uint, uint);
INK_MM_PRE("f32",     InkF32)
INK_MM_PRE("iq4_nl",  InkIQ4_NL)
INK_MM_PRE("q2_0",    InkQ2_0)
INK_MM_PRE("iq4_xs",  InkIQ4_XS)
INK_MM_PRE("q6_K",    InkQ6_K)
INK_MM_PRE("iq3_xxs", InkIQ3_XXS)
#undef INK_MM_PRE

// ---------- InkMm small-batch (rows = 2..8): 2-SG split-K MMA-8 (O=8, R=8, K=32, 64 threads) ----------
// Reads every weight once across all 2..8 rows with zero inner threadgroup barriers (simdgroup_barrier only).
// Grid: [(n_out + 7) / 8, 1, 1], threads: [64, 1, 1].
template <typename Q>
[[max_total_threads_per_threadgroup(64)]]
kernel void ink_mm_sb8(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup union {
        struct {
            float xs[8 * 36];
            float ws[8 * 36];
        } k[2];
        float out[2][8 * 8];
    } smem;
    threadgroup uchar lut[Q::LUT_BYTES];
    Q::load_lut(lut, tid, 64u);

    threadgroup float *xs = smem.k[sg].xs;
    threadgroup float *ws = smem.k[sg].ws;

    const uint o0 = tg * 8u;
    const uint wo = lane >> 2, part = lane & 3u;
    const bool w_ok = (o0 + wo) < p.n_out;
    const device uchar *wrow = w + ulong(w_ok ? (o0 + wo) : 0u) * p.row_bytes;

    const uint xr0 = lane >> 3;
    const uint xc  = (lane & 7u) * 4u;
    const bool r0_ok = xr0 < p.n_rows;
    const bool r1_ok = (xr0 + 4u) < p.n_rows;
    const device float *xptr0 = x + ulong(r0_ok ? xr0 : 0u) * p.n_in + xc;
    const device float *xptr1 = x + ulong(r1_ok ? (xr0 + 4u) : 0u) * p.n_in + xc;

    if (!r0_ok) *(threadgroup float4 *)(xs + xr0 * 36u + xc) = float4(0.0f);
    if (!r1_ok) *(threadgroup float4 *)(xs + (xr0 + 4u) * 36u + xc) = float4(0.0f);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = sg * 32u; k < p.n_in; k += 64u) {
        if (r0_ok) *(threadgroup float4 *)(xs + xr0 * 36u + xc) = float4(*(const device packed_float4 *)(xptr0 + k));
        if (r1_ok) *(threadgroup float4 *)(xs + (xr0 + 4u) * 36u + xc) = float4(*(const device packed_float4 *)(xptr1 + k));

        float4 wv0 = float4(0.0f), wv1 = float4(0.0f);
        if (w_ok) Q::decode8(wrow, k, part, lut, wv0, wv1);
        ink_store8_ws_row(ws + wo * 36u, part, wv0, wv1);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 xa, wb;
            simdgroup_load(xa, xs + kk, 36u);
            simdgroup_load(wb, ws + kk, 36u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, xa, wb, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, smem.out[sg], 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = tid >> 3, c = tid & 7u;
    if (r < p.n_rows && o0 + c < p.n_out) {
        y[ulong(r) * p.n_out + o0 + c] = smem.out[0][tid] + smem.out[1][tid];
    }
}

#define INK_MM_SB8(NAME, Q) \
    template [[host_name("ink_mm_sb8_" NAME)]] kernel void ink_mm_sb8<Q>( \
        const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint, uint);
INK_MM_SB8("f32",     InkF32)
INK_MM_SB8("bf16",    Q4BF16)
INK_MM_SB8("q8_0",    Q4Q8_0)
INK_MM_SB8("iq4_nl",  InkIQ4_NL)
INK_MM_SB8("q4_K",    Q4Q4_K)
INK_MM_SB8("q5_K",    Q4Q5_K)
INK_MM_SB8("q6_K",    InkQ6_K)
INK_MM_SB8("iq4_xs",  InkIQ4_XS)
INK_MM_SB8("iq3_xxs", InkIQ3_XXS)
INK_MM_SB8("q2_0",    InkQ2_0)
INK_MM_SB8("iq2_xxs", Q4IQ2_XXS)
INK_MM_SB8("iq2_xs",  Q4IQ2_XS)
INK_MM_SB8("iq2_s",   Q4IQ2_S)
INK_MM_SB8("iq1_s",   Q4IQ1_S)
INK_MM_SB8("iq1_m",   Q4IQ1_M)
#undef INK_MM_SB8

// ---------- BF16 token embedding lookup + fused RMSNorm * token_embd_norm ----------

struct InkEmbedNormParams { uint n_embd, n_rows, row_bytes, n_vocab; float eps; };

// One threadgroup of 256 threads per row (register-resident up to n_embd=4096).
// Out-of-range token IDs (>= n_vocab) safely produce 0.0f without out-of-bounds reads.
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_embed_bf16_norm(
    const device uint *tokens [[buffer(0)]],
    const device uchar *weight [[buffer(1)]],
    const device float *norm_w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant InkEmbedNormParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.n_rows) return;
    const uint n4 = p.n_embd >> 2;
    device float4 *dst = (device float4 *)(out + ulong(row) * p.n_embd);
    const uint tok = tokens[row];
    if (tok >= p.n_vocab) {
        for (uint i = tid; i < n4; i += 256) dst[i] = float4(0.0f);
        return;
    }

    const device uchar *src = weight + ulong(tok) * p.row_bytes;
    float4 reg[4];
    float sum = 0.0f;
    uint k = 0;
    for (uint i = tid; i < n4; i += 256, k++) {
        const ushort4 u4 = ushort4(*(const device packed_ushort4 *)(src + ulong(i) * 8));
        const float4 v = as_type<float4>(uint4(u4) << 16);
        if (k < 4) reg[k] = v;
        sum += dot(v, v);
    }

    threadgroup float part[8];
    sum = simd_sum(sum);
    if (lane == 0u) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = lane < 8u ? part[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) part[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = rsqrt(part[0] / float(p.n_embd) + p.eps);
    const device float4 *nw = (const device float4 *)norm_w;
    k = 0;
    for (uint i = tid; i < n4; i += 256, k++) {
        float4 v;
        if (k < 4) {
            v = reg[k];
        } else {
            const ushort4 u4 = ushort4(*(const device packed_ushort4 *)(src + ulong(i) * 8));
            v = as_type<float4>(uint4(u4) << 16);
        }
        dst[i] = v * inv * nw[i];
    }
}

// ---------- Final output.weight head product (first vocab rows) + GPU argmax ----------

struct InkHeadParams { uint n_in, vocab, n_rows, row_bytes; float softcap; };
struct InkArgmaxParams { uint n, n_rows; };

static inline float ink_apply_softcap(float v, float cap) {
    if (cap > 0.0f) {
        const float t = clamp(v / cap, -20.0f, 20.0f);
        return cap * precise::tanh(t);
    }
    return v;
}

static inline void ink_better(thread float &bv, thread uint &bi, float v, uint i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

// In-place softcap for arbitrary element count (fallback for non-Q5_K head types).
kernel void ink_softcap(
    device float *logits [[buffer(0)]],
    constant InkHeadParams &p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    const ulong total = ulong(p.n_rows) * ulong(p.vocab);
    if (ulong(gid) >= total) return;
    logits[gid] = ink_apply_softcap(logits[gid], p.softcap);
}

// Exact GPU argmax for arbitrary vocab size (including non-multiple-of-4 such as 200058).
// One threadgroup of 1024 threads per row; ties go to the lower ID.
[[max_total_threads_per_threadgroup(1024)]]
kernel void ink_argmax(
    const device float *logits [[buffer(0)]],
    device uint *tokens [[buffer(1)]],
    constant InkArgmaxParams &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.n_rows) return;
    threadgroup float pv[32];
    threadgroup uint pi[32];

    const device float *z = logits + ulong(row) * p.n;
    const uint n4 = p.n >> 2;
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = tid; i < n4; i += 1024) {
        const float4 v = float4(*(const device packed_float4 *)(z + 4 * i));
        const uint base = 4 * i;
        ink_better(bv, bi, v.x, base);
        ink_better(bv, bi, v.y, base + 1);
        ink_better(bv, bi, v.z, base + 2);
        ink_better(bv, bi, v.w, base + 3);
    }
    const uint tail_start = n4 << 2;
    if (tid < (p.n - tail_start)) {
        const uint idx = tail_start + tid;
        ink_better(bv, bi, z[idx], idx);
    }

    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_down(bv, o);
        const uint oi = simd_shuffle_down(bi, o);
        ink_better(bv, bi, ov, oi);
    }
    if (lane == 0u) { pv[sg] = bv; pi[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        bv = pv[lane];
        bi = pi[lane];
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_down(bv, o);
            const uint oi = simd_shuffle_down(bi, o);
            ink_better(bv, bi, ov, oi);
        }
        if (lane == 0u) tokens[row] = (bi < p.n) ? bi : 0u;
    }
}

// Q5_K 1-row head projection for first `vocab` rows (handles arbitrary vocab e.g. 200058) + optional softcap.
// Grid: [(vocab + 3) / 4, 1, 1], threads: [64, 1, 1] (NSG=2, NR0=2 -> 4 rows/TG).
[[max_total_threads_per_threadgroup(64)]]
kernel void ink_head_r1_q5_K(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *logits [[buffer(2)]],
    constant InkHeadParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first = (tg * 2 + sg) * 2;
    if (first >= p.vocab) return;
    const uint nb = p.n_in >> 8;
    const uint ix = lane >> 3;
    const uint it = lane & 7u;
    const uint iq = it >> 2;
    const uint ir = it & 3u;
    const uint y_off = 64 * iq + 8 * ir;

    const device uchar *w0 = w + ulong(first) * p.row_bytes;
    const device uchar *w1 = (first + 1 < p.vocab) ? (w0 + p.row_bytes) : w0;
    const device float *yp = x + ix * 256 + y_off;
    float s0 = 0.0f, s1 = 0.0f;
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
        const ulong boff = ulong(ib) * 176;
        s0 += q4_q5k_blk_dot(w0 + boff, iq, ir, y0, y1, y2, y3, y4, y5, y6, y7, sumy);
        s1 += q4_q5k_blk_dot(w1 + boff, iq, ir, y0, y1, y2, y3, y4, y5, y6, y7, sumy);
        yp += 4 * 256;
    }
    const float r0 = simd_sum(s0);
    const float r1 = simd_sum(s1);
    if (lane == 0u) {
        logits[first] = ink_apply_softcap(r0, p.softcap);
        if (first + 1 < p.vocab) logits[first + 1] = ink_apply_softcap(r1, p.softcap);
    }
}

// Q5_K small-batch (rows = 2..8) head projection for first `vocab` rows + optional softcap.
// 2-SG split-K MMA-8 (O=8, R=8, K=32, 64 threads/TG), reads each weight once across all 2..8 rows.
// Grid: [(vocab + 7) / 8, 1, 1], threads: [64, 1, 1].
[[max_total_threads_per_threadgroup(64)]]
kernel void ink_head_sb8_q5_K(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *logits [[buffer(2)]],
    constant InkHeadParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup union {
        struct {
            float xs[8 * 36];
            float ws[8 * 36];
        } k[2];
        float out[2][8 * 8];
    } smem;

    threadgroup float *xs = smem.k[sg].xs;
    threadgroup float *ws = smem.k[sg].ws;

    const uint o0 = tg * 8u;
    const uint wo = lane >> 2, part = lane & 3u;
    const bool w_ok = (o0 + wo) < p.vocab;
    const device uchar *wrow = w + ulong(w_ok ? (o0 + wo) : 0u) * p.row_bytes;

    const uint xr0 = lane >> 3;
    const uint xc  = (lane & 7u) * 4u;
    const bool r0_ok = xr0 < p.n_rows;
    const bool r1_ok = (xr0 + 4u) < p.n_rows;
    const device float *xptr0 = x + ulong(r0_ok ? xr0 : 0u) * p.n_in + xc;
    const device float *xptr1 = x + ulong(r1_ok ? (xr0 + 4u) : 0u) * p.n_in + xc;

    if (!r0_ok) *(threadgroup float4 *)(xs + xr0 * 36u + xc) = float4(0.0f);
    if (!r1_ok) *(threadgroup float4 *)(xs + (xr0 + 4u) * 36u + xc) = float4(0.0f);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = sg * 32u; k < p.n_in; k += 64u) {
        if (r0_ok) *(threadgroup float4 *)(xs + xr0 * 36u + xc) = float4(*(const device packed_float4 *)(xptr0 + k));
        if (r1_ok) *(threadgroup float4 *)(xs + (xr0 + 4u) * 36u + xc) = float4(*(const device packed_float4 *)(xptr1 + k));

        float4 wv0 = float4(0.0f), wv1 = float4(0.0f);
        if (w_ok) Q4Q5_K::decode8(wrow, k, part, nullptr, wv0, wv1);
        ink_store8_ws_row(ws + wo * 36u, part, wv0, wv1);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 xa, wb;
            simdgroup_load(xa, xs + kk, 36u);
            simdgroup_load(wb, ws + kk, 36u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, xa, wb, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, smem.out[sg], 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = tid >> 3, c = tid & 7u;
    if (r < p.n_rows && o0 + c < p.vocab) {
        logits[ulong(r) * p.vocab + o0 + c] = ink_apply_softcap(smem.out[0][tid] + smem.out[1][tid], p.softcap);
    }
}

// Q5_K multi-row head projection for first `vocab` rows (handles arbitrary vocab) + optional softcap.
// Grid: [(vocab + 63) / 64, (n_rows + 63) / 64, 1], threads: [256, 1, 1].
[[max_total_threads_per_threadgroup(INK_PRE_THREADS)]]
kernel void ink_head_pre_q5_K(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *logits [[buffer(2)]],
    constant InkHeadParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup union {
        struct {
            float xs[INK_PRE_R * INK_PRE_KS];
            float ws[INK_PRE_O * INK_PRE_KS];
        } k;
        float out[INK_PRE_R * INK_PRE_O];
    } smem;

    const uint o0 = tg.x * INK_PRE_O, r0 = tg.y * INK_PRE_R;
    const uint wo = tid >> 2, part = tid & 3u;
    const bool w_ok = o0 + wo < p.vocab;
    const device uchar *wrow = w + ulong(w_ok ? (o0 + wo) : 0u) * p.row_bytes;
    const uint sr = 16 * (sg >> 1), so = 32 * (sg & 1u);
    const bool sg_active = (r0 + sr < p.n_rows) && (o0 + so < p.vocab);

    simdgroup_float8x8 acc[2][4];
    if (sg_active) {
        for (uint a = 0; a < 2; a++)
            for (uint c = 0; c < 4; c++) acc[a][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint xr0 = tid >> 3, xc = (tid & 7u) * 4;
    const uint xr1 = xr0 + 32;
    for (uint k = 0; k < p.n_in; k += INK_PRE_K) {
        const float4 xv0 = (r0 + xr0 < p.n_rows)
            ? float4(*(const device packed_float4 *)(x + ulong(r0 + xr0) * p.n_in + k + xc))
            : float4(0.0f);
        const float4 xv1 = (r0 + xr1 < p.n_rows)
            ? float4(*(const device packed_float4 *)(x + ulong(r0 + xr1) * p.n_in + k + xc))
            : float4(0.0f);
        *(threadgroup float4 *)(smem.k.xs + xr0 * INK_PRE_KS + xc) = xv0;
        *(threadgroup float4 *)(smem.k.xs + xr1 * INK_PRE_KS + xc) = xv1;

        float4 wv0 = float4(0.0f), wv1 = float4(0.0f);
        if (w_ok) Q4Q5_K::decode8(wrow, k, part, nullptr, wv0, wv1);
        ink_store8_ws_row(smem.k.ws + wo * INK_PRE_KS, part, wv0, wv1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
            for (uint kk = 0; kk < INK_PRE_K; kk += 8) {
                simdgroup_float8x8 xa[2], wb[4];
                for (uint a = 0; a < 2; a++) simdgroup_load(xa[a], smem.k.xs + (sr + 8 * a) * INK_PRE_KS + kk, INK_PRE_KS);
                for (uint c = 0; c < 4; c++) simdgroup_load(wb[c], smem.k.ws + (so + 8 * c) * INK_PRE_KS + kk, INK_PRE_KS, ulong2(0, 0), true);
                for (uint a = 0; a < 2; a++)
                    for (uint c = 0; c < 4; c++) simdgroup_multiply_accumulate(acc[a][c], xa[a], wb[c], acc[a][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.softcap == 0.0f && r0 + INK_PRE_R <= p.n_rows && o0 + INK_PRE_O <= p.vocab) {
        for (uint a = 0; a < 2; a++)
            for (uint c = 0; c < 4; c++)
                simdgroup_store(acc[a][c], logits + ulong(r0 + sr + 8 * a) * p.vocab + o0 + so + 8 * c, p.vocab);
        return;
    }
    if (sg_active) {
        for (uint a = 0; a < 2; a++)
            for (uint c = 0; c < 4; c++)
                simdgroup_store(acc[a][c], smem.out + (sr + 8 * a) * INK_PRE_O + so + 8 * c, INK_PRE_O);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < INK_PRE_R * INK_PRE_O; e += INK_PRE_THREADS) {
        const uint r = e / INK_PRE_O, c = e % INK_PRE_O;
        if (r0 + r < p.n_rows && o0 + c < p.vocab) {
            logits[ulong(r0 + r) * p.vocab + o0 + c] = ink_apply_softcap(smem.out[e], p.softcap);
        }
    }
}

// Fused 1-row Q5_K head + per-TG argmax (32 rows/TG = 4 SGs x 4 passes x 2 rows).
// Eliminates writing 800 KB logits buffer during greedy decode.
// Grid: [(vocab + 31) / 32, 1, 1], threads: [128, 1, 1].
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_head_greedy_r1_q5_K(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *part_vals [[buffer(2)]],
    device uint *part_ids [[buffer(3)]],
    constant InkHeadParams &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint base_row = tg * 32 + sg * 8;
    const uint nb = p.n_in >> 8;
    const uint ix = lane >> 3;
    const uint it = lane & 7u;
    const uint iq = it >> 2;
    const uint ir = it & 3u;
    const uint y_off = 64 * iq + 8 * ir;

    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;

    for (uint sub = 0; sub < 8; sub++) {
        const uint row = base_row + sub;
        if (row >= p.vocab) break;
        const device uchar *wr = w + ulong(row) * p.row_bytes;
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
            sumf += q4_q5k_blk_dot(wr + ulong(ib) * 176, iq, ir, y0, y1, y2, y3, y4, y5, y6, y7, sumy);
            yp += 4 * 256;
        }
        const float r0 = simd_sum(sumf);
        if (lane == 0u) ink_better(bv, bi, r0, row);
    }

    threadgroup float sv[4];
    threadgroup uint si[4];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float tv = sv[0];
        uint ti = si[0];
        ink_better(tv, ti, sv[1], si[1]);
        ink_better(tv, ti, sv[2], si[2]);
        ink_better(tv, ti, sv[3], si[3]);
        part_vals[tg] = tv;
        part_ids[tg] = ti;
    }
}

// Fused small-batch (rows = 2..8) Q5_K head + per-TG argmax (32 vocab rows/TG = 4 SGs x 8 rows).
// Reads output.weight ONCE across all 2..8 rows, unpacks each Q5_K superblock header once per 256 weights,
// uses 5.6 KB smem (5 TGs/core), and eliminates writing the [n_rows, vocab] logits buffer.
// Grid: [(vocab + 31) / 32, 1, 1], threads: [128, 1, 1].
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_head_greedy_sb8_q5_K(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *part_vals [[buffer(2)]],
    device uint *part_ids [[buffer(3)]],
    constant InkHeadParams &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup union {
        struct {
            float xs[8 * 36];
            float ws[4][8 * 36];
        } k;
        float out[4][8 * 8];
    } smem;

    threadgroup float *xs = smem.k.xs;
    threadgroup float *ws = smem.k.ws[sg];

    const uint o0 = tg * 32u + sg * 8u;
    const uint wo = lane >> 2, part = lane & 3u;
    const bool w_ok = (o0 + wo) < p.vocab;
    const device uchar *wrow = w + ulong(w_ok ? (o0 + wo) : 0u) * p.row_bytes;

    const uint xr = tid >> 3, xc = (tid & 7u) * 4u; // for tid < 64: xr in 0..7, xc in 0,4..28
    const bool xr_ok = (tid < 64u) && (xr < p.n_rows);
    if (tid < 64u && xr >= p.n_rows) {
        *(threadgroup float4 *)(xs + xr * 36u + xc) = float4(0.0f);
    }

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint nb = p.n_in >> 8;
    for (uint ib = 0u; ib < nb; ib++) {
        const device uchar *blk = wrow + ulong(ib) * 176UL;
        const float d_blk = w_ok ? q4_half(blk) : 0.0f;
        const float m_blk = w_ok ? q4_half(blk + 2) : 0.0f;
        const uint qh0 = w_ok ? q4_u32(blk + 16u + 8u * part) : 0u;
        const uint qh1 = w_ok ? q4_u32(blk + 20u + 8u * part) : 0u;

        for (uint pair = 0u; pair < 4u; pair++) {
            const uint qs0 = w_ok ? q4_u32(blk + 48u + 32u * pair + 8u * part) : 0u;
            const uint qs1 = w_ok ? q4_u32(blk + 52u + 32u * pair + 8u * part) : 0u;

            #pragma clang loop unroll(full)
            for (uint half_p = 0u; half_p < 2u; half_p++) {
                const uint j = pair * 2u + half_p;
                const uint k = ib * 256u + j * 32u;

                if (xr_ok) {
                    *(threadgroup float4 *)(xs + xr * 36u + xc) =
                        float4(*(const device packed_float4 *)(x + ulong(xr) * p.n_in + k + xc));
                }

                float4 wv0 = float4(0.0f), wv1 = float4(0.0f);
                if (w_ok) {
                    const uint2 sm = q4_k4_scale_min(blk + 4, j);
                    const float dl = d_blk * float(sm.x);
                    const float ml = m_blk * float(sm.y);
                    const uint shift = half_p * 4u;
                    const uint lo0 = (qs0 >> shift) & 0x0F0F0F0Fu;
                    const uint lo1 = (qs1 >> shift) & 0x0F0F0F0Fu;
                    const uint hi0 = ((qh0 >> j) & 0x01010101u) << 4;
                    const uint hi1 = ((qh1 >> j) & 0x01010101u) << 4;
                    wv0 = float4(as_type<uchar4>(lo0 | hi0)) * dl - ml;
                    wv1 = float4(as_type<uchar4>(lo1 | hi1)) * dl - ml;
                }
                ink_store8_ws_row(ws + wo * 36u, part, wv0, wv1);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 xa, wb;
                    simdgroup_load(xa, xs + kk, 36u);
                    simdgroup_load(wb, ws + kk, 36u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, xa, wb, acc);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    simdgroup_store(acc, smem.out[sg], 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < p.n_rows) {
        const uint r = lane;
        const uint n_parts = (p.vocab + 31u) >> 5;
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint sgi = 0u; sgi < 4u; sgi++) {
            const uint base_id = tg * 32u + sgi * 8u;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 8u; c++) {
                const uint id = base_id + c;
                if (id < p.vocab) ink_better(bv, bi, smem.out[sgi][r * 8u + c], id);
            }
        }
        part_vals[ulong(r) * n_parts + tg] = bv;
        part_ids[ulong(r) * n_parts + tg] = bi;
    }
}

// Reduces partial (val, id) pairs from ink_head_greedy_{r1,sb8}_q5_K to n_rows token IDs.
// Grid: [n_rows, 1, 1], threads: [1024, 1, 1].
// Params: p.n = n_parts, p.n_rows = vocab.
[[max_total_threads_per_threadgroup(1024)]]
kernel void ink_argmax_pairs(
    const device float *part_vals [[buffer(0)]],
    const device uint *part_ids [[buffer(1)]],
    device uint *token_out [[buffer(2)]],
    constant InkArgmaxParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float pv[32];
    threadgroup uint pi[32];
    const ulong base = ulong(row) * p.n;
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = tid; i < p.n; i += 1024) {
        ink_better(bv, bi, part_vals[base + i], part_ids[base + i]);
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_down(bv, o);
        const uint oi = simd_shuffle_down(bi, o);
        ink_better(bv, bi, ov, oi);
    }
    if (lane == 0u) { pv[sg] = bv; pi[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        bv = pv[lane];
        bi = pi[lane];
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_down(bv, o);
            const uint oi = simd_shuffle_down(bi, o);
            ink_better(bv, bi, ov, oi);
        }
        if (lane == 0u) token_out[row] = (bi < p.n_rows) ? bi : 0u;
    }
}

// ---------- InkMoe kernels ----------

struct InkTopkParams    { uint n_rows, n_experts, n_used, has_bias; float weight_scale; };
struct InkMoeGuR1Params { uint n_in, n_ff, row_bytes, n_experts, n_used; float beta, lin_beta; };
struct InkMoeDnR1Params { uint n_in, n_out, row_bytes, n_experts, n_used; };
struct InkGroupParams   { uint n_rows, n_experts, n_used, max_tiles; };
struct InkMoeGrpParams  { uint n_in, n_out, row_bytes, n_experts, n_used, src_by_entry; };
struct InkSituParams    { uint n_entries, n_ff; float beta, lin_beta; };
struct InkMoeRedParams  { uint n_rows, n_embd, n_used; };

static inline float ink_situ_scalar(float g, float u, float beta, float lin_beta) {
    const float sg = 1.0f / (1.0f + precise::exp(-g));
    const float tg = beta * precise::tanh(clamp(g / beta, -20.0f, 20.0f));
    const float tu = lin_beta * precise::tanh(clamp(u / lin_beta, -20.0f, 20.0f));
    return tg * sg * tu;
}

// Sigmoid router + bias + top-k + renorm * weight_scale.
// p = sigmoid(logits); choose best n_used of (p + bias), ties -> lower id;
// weight = p / (sum_chosen(p) + 1e-20) * weight_scale.
// One TG of 256 threads per row; supports up to 1024 experts and up to 16 used experts.
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_moe_topk(
    const device float *logits [[buffer(0)]],
    const device float *bias [[buffer(1)]],
    device uint *out_ids [[buffer(2)]],
    device float *out_weights [[buffer(3)]],
    constant InkTopkParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.n_rows) return;
    threadgroup float prob[1024];
    threadgroup float score[1024];
    threadgroup float pv[8];
    threadgroup uint pi[8];
    threadgroup uint top_id[16];
    threadgroup float top_p[16];

    const device float *z = logits + ulong(row) * p.n_experts;
    for (uint e = tid; e < p.n_experts; e += 256) {
        const float pr = 1.0f / (1.0f + precise::exp(-z[e]));
        prob[e] = pr;
        score[e] = p.has_bias ? (pr + bias[e]) : pr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0; k < p.n_used; k++) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint e = tid; e < p.n_experts; e += 256) ink_better(bv, bi, score[e], e);
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_down(bv, o);
            const uint oi = simd_shuffle_down(bi, o);
            ink_better(bv, bi, ov, oi);
        }
        if (lane == 0u) { pv[sg] = bv; pi[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            bv = lane < 8u ? pv[lane] : -INFINITY;
            bi = lane < 8u ? pi[lane] : 0xFFFFFFFFu;
            for (ushort o = 4; o > 0; o >>= 1) {
                const float ov = simd_shuffle_down(bv, o);
                const uint oi = simd_shuffle_down(bi, o);
                ink_better(bv, bi, ov, oi);
            }
            if (lane == 0u) {
                const uint chosen = (bi < p.n_experts) ? bi : 0u;
                top_id[k] = chosen;
                top_p[k] = prob[chosen];
                score[chosen] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float sum_p = 0.0f;
        for (uint k = 0; k < p.n_used; k++) sum_p += top_p[k];
        const float scale = p.weight_scale / (sum_p + 1.0e-20f);
        for (uint k = 0; k < p.n_used; k++) {
            out_ids[ulong(row) * p.n_used + k] = top_id[k];
            out_weights[ulong(row) * p.n_used + k] = top_p[k] * scale;
        }
    }
}

// ---------- Single-row fused MoE gate_up + SiTU (half-warp, 16 weights/lane, 4 pairs/HW) ----------
// 16 lanes = 1 full 256-weight superblock (9 exact iters for n_in = 2304 -> 0 idle lanes).
// 2 half-warps/SG x 4 pairs = 8 pairs/SG; NSG = 4 -> 32 pairs (64 rows)/TG.
// Grid: [(n_ff + 31) / 32, 1, n_used], threads: [128, 1, 1].

// Magic zero-conversion IQ1_S/IQ1_M dot8: maps {0,1,2} -> {1.0h, 1.5h, 2.0h} via ((g & mask) << sh) + 0x3C003C00u.
// Result = 0.5 * sum(grid_i * x_i) + sum(x_i), so multiply by 2*dl and use dp = (delta - 2) * 0.5.
static inline float ink_iq1_dot8_magic(uint g, float2 x02, float2 x13, float2 x46, float2 x57) {
    const half2 w02 = as_type<half2>(((g & 0x00030003u) << 9) + 0x3C003C00u);
    const half2 w13 = as_type<half2>(((g & 0x03000300u) << 1) + 0x3C003C00u);
    const half2 w46 = as_type<half2>(((g & 0x00300030u) << 5) + 0x3C003C00u);
    const half2 w57 = as_type<half2>(((g & 0x30003000u) >> 3) + 0x3C003C00u);
    return (dot(float2(w02), x02) + dot(float2(w13), x13))
         + (dot(float2(w46), x46) + dot(float2(w57), x57));
}

// Packed half2 magic sign-multiply dot8 on pre-expanded half4 (uint2) LUT entries (exact for all 0 <= s <= 255).
static inline float ink_iq_dot8_h4(uint2 g_lo, uint2 g_hi, uint s, float4 x0, float4 x1) {
    const uint m01 = (s * 0x40008000u) & 0x80008000u;
    const uint m23 = (s * 0x10002000u) & 0x80008000u;
    const uint m45 = (s * 0x04000800u) & 0x80008000u;
    const uint m67 = (s * 0x01000200u) & 0x80008000u;
    return (dot(float2(as_type<half2>(g_lo.x | m01)), x0.xy)
          + dot(float2(as_type<half2>(g_lo.y | m23)), x0.zw))
         + (dot(float2(as_type<half2>(g_hi.x | m45)), x1.xy)
          + dot(float2(as_type<half2>(g_hi.y | m67)), x1.zw));
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_gate_up_r1_iq1_s(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *ids [[buffer(2)]],
    device float *mid [[buffer(3)]],
    constant InkMoeGuR1Params &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint lut[2048];
    threadgroup uint4 *t = (threadgroup uint4 *)lut;
    const constant uint4 *src = (const constant uint4 *)q4_iq1s_grid;
    for (uint i = tid; i < 512u; i += 128u) t[i] = src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint slot = tg.z;
    if (slot >= p.n_used) return;
    const uint hw = lane >> 4, hl = lane & 15u, ib = hl >> 1, hi = hl & 1u;
    const uint first = (tg.x * 8u + sg * 2u + hw) * 4u;
    if (first >= p.n_ff) return;
    const uint eid = ids[slot];
    if (eid >= p.n_experts) {
        if (hl < 4u && first + hl < p.n_ff) mid[ulong(slot) * p.n_ff + first + hl] = 0.0f;
        return;
    }

    const ulong exp_base = ulong(eid) * ulong(2u * p.n_ff) * ulong(p.row_bytes);
    const ulong up_delta = ulong(p.n_ff) * ulong(p.row_bytes);
    const device uchar *wg = w + exp_base + ulong(first) * p.row_bytes;
    const device uchar *wu = wg + up_delta;
    const uint nb = p.n_in >> 8, qs_off = 2u + 4u * ib + 2u * hi, qh_off = 34u + 2u * ib;
    const uint h_sh0 = hi ? 6u : 0u, h_sh1 = hi ? 9u : 3u;

    float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const device float *xp = x + 16u * hl;
    for (uint b = 0; b < nb; ++b) {
        const float4 xf0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 xf1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 xf2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 xf3 = float4(*(const device packed_float4 *)(xp + 12));
        const float2 a02(xf0.x, xf0.z), a13(xf0.y, xf0.w), a46(xf1.x, xf1.z), a57(xf1.y, xf1.w);
        const float2 b02(xf2.x, xf2.z), b13(xf2.y, xf2.w), b46(xf3.x, xf3.z), b57(xf3.y, xf3.w);
        const float sx = dot((xf0 + xf1) + (xf2 + xf3), float4(1.0f));
        const ulong boff = ulong(b) * 50UL;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4u; ++r) {
            const device uchar *blk = wg + ulong(first + r < p.n_ff ? r : 0u) * p.row_bytes + boff;
            const uint q2 = ink_u16(blk + qs_off), qhv = ink_u16(blk + qh_off);
            const float dl2 = ink_half(blk) * float(4u * ((qhv >> 12) & 7u) + 2u);
            const float dp = (qhv & 0x8000u) ? -1.5625f : -1.4375f;
            const uint g0 = lut[(q2 & 255u) | (((qhv >> h_sh0) & 7u) << 8)];
            const uint g1 = lut[(q2 >> 8)   | (((qhv >> h_sh1) & 7u) << 8)];
            ga[r] += dl2 * (ink_iq1_dot8_magic(g0, a02, a13, a46, a57)
                          + ink_iq1_dot8_magic(g1, b02, b13, b46, b57) + dp * sx);
        }
        xp += 256u;
    }
    xp = x + 16u * hl;
    for (uint b = 0; b < nb; ++b) {
        const float4 xf0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 xf1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 xf2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 xf3 = float4(*(const device packed_float4 *)(xp + 12));
        const float2 a02(xf0.x, xf0.z), a13(xf0.y, xf0.w), a46(xf1.x, xf1.z), a57(xf1.y, xf1.w);
        const float2 b02(xf2.x, xf2.z), b13(xf2.y, xf2.w), b46(xf3.x, xf3.z), b57(xf3.y, xf3.w);
        const float sx = dot((xf0 + xf1) + (xf2 + xf3), float4(1.0f));
        const ulong boff = ulong(b) * 50UL;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4u; ++r) {
            const device uchar *blk = wu + ulong(first + r < p.n_ff ? r : 0u) * p.row_bytes + boff;
            const uint q2 = ink_u16(blk + qs_off), qhv = ink_u16(blk + qh_off);
            const float dl2 = ink_half(blk) * float(4u * ((qhv >> 12) & 7u) + 2u);
            const float dp = (qhv & 0x8000u) ? -1.5625f : -1.4375f;
            const uint g0 = lut[(q2 & 255u) | (((qhv >> h_sh0) & 7u) << 8)];
            const uint g1 = lut[(q2 >> 8)   | (((qhv >> h_sh1) & 7u) << 8)];
            ua[r] += dl2 * (ink_iq1_dot8_magic(g0, a02, a13, a46, a57)
                          + ink_iq1_dot8_magic(g1, b02, b13, b46, b57) + dp * sx);
        }
        xp += 256u;
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4u; ++r) {
        ga[r] += simd_shuffle_xor(ga[r], 8); ga[r] += simd_shuffle_xor(ga[r], 4); ga[r] += simd_shuffle_xor(ga[r], 2); ga[r] += simd_shuffle_xor(ga[r], 1);
        ua[r] += simd_shuffle_xor(ua[r], 8); ua[r] += simd_shuffle_xor(ua[r], 4); ua[r] += simd_shuffle_xor(ua[r], 2); ua[r] += simd_shuffle_xor(ua[r], 1);
    }
    if (hl < 4u && first + hl < p.n_ff) {
        const float gv = (hl == 0u) ? ga[0] : (hl == 1u) ? ga[1] : (hl == 2u) ? ga[2] : ga[3];
        const float uv = (hl == 0u) ? ua[0] : (hl == 1u) ? ua[1] : (hl == 2u) ? ua[2] : ua[3];
        mid[ulong(slot) * p.n_ff + first + hl] = ink_situ_scalar(gv, uv, p.beta, p.lin_beta);
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_gate_up_r1_iq1_m(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *ids [[buffer(2)]],
    device float *mid [[buffer(3)]],
    constant InkMoeGuR1Params &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint lut[2048];
    threadgroup uint4 *t = (threadgroup uint4 *)lut;
    const constant uint4 *src = (const constant uint4 *)q4_iq1s_grid;
    for (uint i = tid; i < 512u; i += 128u) t[i] = src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint slot = tg.z;
    if (slot >= p.n_used) return;
    const uint hw = lane >> 4, hl = lane & 15u;
    const uint first = (tg.x * 8u + sg * 2u + hw) * 4u;
    if (first >= p.n_ff) return;
    const uint eid = ids[slot];
    if (eid >= p.n_experts) {
        if (hl < 4u && first + hl < p.n_ff) mid[ulong(slot) * p.n_ff + first + hl] = 0.0f;
        return;
    }

    const ulong exp_base = ulong(eid) * ulong(2u * p.n_ff) * ulong(p.row_bytes);
    const ulong up_delta = ulong(p.n_ff) * ulong(p.row_bytes);
    const device uchar *wg = w + exp_base + ulong(first) * p.row_bytes;
    const device uchar *wu = wg + up_delta;
    const uint nb = p.n_in >> 8;
    const uint qs_off = 2u * hl, qh_off = 32u + hl;
    const uint sc_idx = hl >> 2, sc_sh = 3u * (hl & 3u);

    float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const device float *xp = x + 16u * hl;
    for (uint b = 0; b < nb; ++b) {
        const float4 xf0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 xf1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 xf2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 xf3 = float4(*(const device packed_float4 *)(xp + 12));
        const float2 a02(xf0.x, xf0.z), a13(xf0.y, xf0.w), a46(xf1.x, xf1.z), a57(xf1.y, xf1.w);
        const float2 b02(xf2.x, xf2.z), b13(xf2.y, xf2.w), b46(xf3.x, xf3.z), b57(xf3.y, xf3.w);
        const float sx0 = dot(xf0 + xf1, float4(1.0f));
        const float sx1 = dot(xf2 + xf3, float4(1.0f));
        const ulong boff = ulong(b) * 56UL;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4u; ++r) {
            const device uchar *blk = wg + ulong(first + r < p.n_ff ? r : 0u) * p.row_bytes + boff;
            const ushort4 sc4 = ushort4(*(const device packed_ushort4 *)(blk + 48u));
            const ushort d_bits = ushort((sc4.x >> 12) | ((sc4.y >> 8) & 0x00F0u) | ((sc4.z >> 4) & 0x0F00u) | (sc4.w & 0xF000u));
            const float d = float(as_type<half>(d_bits));
            const uint sc = (uint(sc4[sc_idx]) >> sc_sh) & 7u;
            const float dl2 = d * float(4u * sc + 2u);
            const uint q2 = ink_u16(blk + qs_off);
            const uint qhb = uint(blk[qh_off]);
            const float dp0 = (qhb & 0x08u) ? -1.5625f : -1.4375f;
            const float dp1 = (qhb & 0x80u) ? -1.5625f : -1.4375f;
            const uint g0 = lut[(q2 & 255u) | ((qhb & 7u) << 8)];
            const uint g1 = lut[(q2 >> 8)   | (((qhb >> 4) & 7u) << 8)];
            ga[r] += dl2 * ((ink_iq1_dot8_magic(g0, a02, a13, a46, a57) + dp0 * sx0)
                          + (ink_iq1_dot8_magic(g1, b02, b13, b46, b57) + dp1 * sx1));
        }
        xp += 256u;
    }
    xp = x + 16u * hl;
    for (uint b = 0; b < nb; ++b) {
        const float4 xf0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 xf1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 xf2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 xf3 = float4(*(const device packed_float4 *)(xp + 12));
        const float2 a02(xf0.x, xf0.z), a13(xf0.y, xf0.w), a46(xf1.x, xf1.z), a57(xf1.y, xf1.w);
        const float2 b02(xf2.x, xf2.z), b13(xf2.y, xf2.w), b46(xf3.x, xf3.z), b57(xf3.y, xf3.w);
        const float sx0 = dot(xf0 + xf1, float4(1.0f));
        const float sx1 = dot(xf2 + xf3, float4(1.0f));
        const ulong boff = ulong(b) * 56UL;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4u; ++r) {
            const device uchar *blk = wu + ulong(first + r < p.n_ff ? r : 0u) * p.row_bytes + boff;
            const ushort4 sc4 = ushort4(*(const device packed_ushort4 *)(blk + 48u));
            const ushort d_bits = ushort((sc4.x >> 12) | ((sc4.y >> 8) & 0x00F0u) | ((sc4.z >> 4) & 0x0F00u) | (sc4.w & 0xF000u));
            const float d = float(as_type<half>(d_bits));
            const uint sc = (uint(sc4[sc_idx]) >> sc_sh) & 7u;
            const float dl2 = d * float(4u * sc + 2u);
            const uint q2 = ink_u16(blk + qs_off);
            const uint qhb = uint(blk[qh_off]);
            const float dp0 = (qhb & 0x08u) ? -1.5625f : -1.4375f;
            const float dp1 = (qhb & 0x80u) ? -1.5625f : -1.4375f;
            const uint g0 = lut[(q2 & 255u) | ((qhb & 7u) << 8)];
            const uint g1 = lut[(q2 >> 8)   | (((qhb >> 4) & 7u) << 8)];
            ua[r] += dl2 * ((ink_iq1_dot8_magic(g0, a02, a13, a46, a57) + dp0 * sx0)
                          + (ink_iq1_dot8_magic(g1, b02, b13, b46, b57) + dp1 * sx1));
        }
        xp += 256u;
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4u; ++r) {
        ga[r] += simd_shuffle_xor(ga[r], 8); ga[r] += simd_shuffle_xor(ga[r], 4); ga[r] += simd_shuffle_xor(ga[r], 2); ga[r] += simd_shuffle_xor(ga[r], 1);
        ua[r] += simd_shuffle_xor(ua[r], 8); ua[r] += simd_shuffle_xor(ua[r], 4); ua[r] += simd_shuffle_xor(ua[r], 2); ua[r] += simd_shuffle_xor(ua[r], 1);
    }
    if (hl < 4u && first + hl < p.n_ff) {
        const float gv = (hl == 0u) ? ga[0] : (hl == 1u) ? ga[1] : (hl == 2u) ? ga[2] : ga[3];
        const float uv = (hl == 0u) ? ua[0] : (hl == 1u) ? ua[1] : (hl == 2u) ? ua[2] : ua[3];
        mid[ulong(slot) * p.n_ff + first + hl] = ink_situ_scalar(gv, uv, p.beta, p.lin_beta);
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_gate_up_r1_iq2_xxs(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *ids [[buffer(2)]],
    device float *mid [[buffer(3)]],
    constant InkMoeGuR1Params &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint2 lut_lo[256];
    threadgroup uint2 lut_hi[256];
    for (uint i = tid; i < 256u; i += 128u) {
        const ulong g = q4_iq2xxs_grid[i];
        lut_lo[i] = as_type<uint2>(half4(as_type<uchar4>(uint(g))));
        lut_hi[i] = as_type<uint2>(half4(as_type<uchar4>(uint(g >> 32))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint slot = tg.z;
    if (slot >= p.n_used) return;
    const uint hw = lane >> 4, hl = lane & 15u, ib = hl >> 1, hi = hl & 1u;
    const uint first = (tg.x * 8u + sg * 2u + hw) * 4u;
    if (first >= p.n_ff) return;
    const uint eid = ids[slot];
    if (eid >= p.n_experts) {
        if (hl < 4u && first + hl < p.n_ff) mid[ulong(slot) * p.n_ff + first + hl] = 0.0f;
        return;
    }

    const ulong exp_base = ulong(eid) * ulong(2u * p.n_ff) * ulong(p.row_bytes);
    const ulong up_delta = ulong(p.n_ff) * ulong(p.row_bytes);
    const device uchar *wg = w + exp_base + ulong(first) * p.row_bytes;
    const device uchar *wu = wg + up_delta;
    const uint nb = p.n_in >> 8, qp_off = 2u + 8u * ib + 2u * hi, aux_off = 6u + 8u * ib;
    const uint sh_hi = hi ? 14u : 0u;

    float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const device float *xp = x + 16u * hl;
    for (uint b = 0; b < nb; ++b) {
        const float4 xf0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 xf1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 xf2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 xf3 = float4(*(const device packed_float4 *)(xp + 12));
        const ulong boff = ulong(b) * 66UL;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4u; ++r) {
            const device uchar *blk = wg + ulong(first + r < p.n_ff ? r : 0u) * p.row_bytes + boff;
            const uint qpair = ink_u16(blk + qp_off);
            const uint aux32 = ink_u32(blk + aux_off);
            const uint i0 = qpair & 255u, i1 = qpair >> 8;
            const uint aux_h = aux32 >> sh_hi;
            const uint s0 = ink_iq2_signs(aux_h & 127u);
            const uint s1 = ink_iq2_signs((aux_h >> 7) & 127u);
            const float dl = ink_half(blk) * (0.5f + float(aux32 >> 28));
            ga[r] += dl * (ink_iq_dot8_h4(lut_lo[i0], lut_hi[i0], s0, xf0, xf1)
                         + ink_iq_dot8_h4(lut_lo[i1], lut_hi[i1], s1, xf2, xf3));
        }
        xp += 256u;
    }
    xp = x + 16u * hl;
    for (uint b = 0; b < nb; ++b) {
        const float4 xf0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 xf1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 xf2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 xf3 = float4(*(const device packed_float4 *)(xp + 12));
        const ulong boff = ulong(b) * 66UL;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4u; ++r) {
            const device uchar *blk = wu + ulong(first + r < p.n_ff ? r : 0u) * p.row_bytes + boff;
            const uint qpair = ink_u16(blk + qp_off);
            const uint aux32 = ink_u32(blk + aux_off);
            const uint i0 = qpair & 255u, i1 = qpair >> 8;
            const uint aux_h = aux32 >> sh_hi;
            const uint s0 = ink_iq2_signs(aux_h & 127u);
            const uint s1 = ink_iq2_signs((aux_h >> 7) & 127u);
            const float dl = ink_half(blk) * (0.5f + float(aux32 >> 28));
            ua[r] += dl * (ink_iq_dot8_h4(lut_lo[i0], lut_hi[i0], s0, xf0, xf1)
                         + ink_iq_dot8_h4(lut_lo[i1], lut_hi[i1], s1, xf2, xf3));
        }
        xp += 256u;
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4u; ++r) {
        ga[r] += simd_shuffle_xor(ga[r], 8); ga[r] += simd_shuffle_xor(ga[r], 4); ga[r] += simd_shuffle_xor(ga[r], 2); ga[r] += simd_shuffle_xor(ga[r], 1);
        ua[r] += simd_shuffle_xor(ua[r], 8); ua[r] += simd_shuffle_xor(ua[r], 4); ua[r] += simd_shuffle_xor(ua[r], 2); ua[r] += simd_shuffle_xor(ua[r], 1);
    }
    if (hl < 4u && first + hl < p.n_ff) {
        const float gv = ((hl == 0u) ? ga[0] : (hl == 1u) ? ga[1] : (hl == 2u) ? ga[2] : ga[3]) * 0.25f;
        const float uv = ((hl == 0u) ? ua[0] : (hl == 1u) ? ua[1] : (hl == 2u) ? ua[2] : ua[3]) * 0.25f;
        mid[ulong(slot) * p.n_ff + first + hl] = ink_situ_scalar(gv, uv, p.beta, p.lin_beta);
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_gate_up_r1_iq2_xs(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *ids [[buffer(2)]],
    device float *mid [[buffer(3)]],
    constant InkMoeGuR1Params &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint2 lut_lo[512];
    threadgroup uint2 lut_hi[512];
    threadgroup uchar ssigns[128];
    for (uint i = tid; i < 512u; i += 128u) {
        const ulong g = q4_iq2xs_grid[i];
        lut_lo[i] = as_type<uint2>(half4(as_type<uchar4>(uint(g))));
        lut_hi[i] = as_type<uint2>(half4(as_type<uchar4>(uint(g >> 32))));
    }
    ssigns[tid] = uchar(ink_iq2_signs(tid));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint slot = tg.z;
    if (slot >= p.n_used) return;
    const uint hw = lane >> 4, hl = lane & 15u, ib = hl >> 1, hi = hl & 1u;
    const uint first = (tg.x * 8u + sg * 2u + hw) * 4u;
    if (first >= p.n_ff) return;
    const uint eid = ids[slot];
    if (eid >= p.n_experts) {
        if (hl < 4u && first + hl < p.n_ff) mid[ulong(slot) * p.n_ff + first + hl] = 0.0f;
        return;
    }

    const ulong exp_base = ulong(eid) * ulong(2u * p.n_ff) * ulong(p.row_bytes);
    const ulong up_delta = ulong(p.n_ff) * ulong(p.row_bytes);
    const device uchar *wg = w + exp_base + ulong(first) * p.row_bytes;
    const device uchar *wu = wg + up_delta;
    const uint nb = p.n_in >> 8, q_off = 2u + 4u * hl, sc_off = 66u + ib, sc_sh = 4u * hi;

    float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const device float *xp = x + 16u * hl;
    for (uint b = 0; b < nb; ++b) {
        const float4 xf0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 xf1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 xf2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 xf3 = float4(*(const device packed_float4 *)(xp + 12));
        const ulong boff = ulong(b) * 74UL;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4u; ++r) {
            const device uchar *blk = wg + ulong(first + r < p.n_ff ? r : 0u) * p.row_bytes + boff;
            const uint q32 = ink_u32(blk + q_off);
            const uint q0 = q32 & 0xFFFFu, q1 = q32 >> 16;
            const uint i0 = q0 & 511u, i1 = q1 & 511u;
            const uint s0 = uint(ssigns[q0 >> 9]), s1 = uint(ssigns[q1 >> 9]);
            const uint sc = (uint(blk[sc_off]) >> sc_sh) & 15u;
            const float dl = ink_half(blk) * (0.5f + float(sc));
            ga[r] += dl * (ink_iq_dot8_h4(lut_lo[i0], lut_hi[i0], s0, xf0, xf1)
                         + ink_iq_dot8_h4(lut_lo[i1], lut_hi[i1], s1, xf2, xf3));
        }
        xp += 256u;
    }
    xp = x + 16u * hl;
    for (uint b = 0; b < nb; ++b) {
        const float4 xf0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 xf1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 xf2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 xf3 = float4(*(const device packed_float4 *)(xp + 12));
        const ulong boff = ulong(b) * 74UL;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4u; ++r) {
            const device uchar *blk = wu + ulong(first + r < p.n_ff ? r : 0u) * p.row_bytes + boff;
            const uint q32 = ink_u32(blk + q_off);
            const uint q0 = q32 & 0xFFFFu, q1 = q32 >> 16;
            const uint i0 = q0 & 511u, i1 = q1 & 511u;
            const uint s0 = uint(ssigns[q0 >> 9]), s1 = uint(ssigns[q1 >> 9]);
            const uint sc = (uint(blk[sc_off]) >> sc_sh) & 15u;
            const float dl = ink_half(blk) * (0.5f + float(sc));
            ua[r] += dl * (ink_iq_dot8_h4(lut_lo[i0], lut_hi[i0], s0, xf0, xf1)
                         + ink_iq_dot8_h4(lut_lo[i1], lut_hi[i1], s1, xf2, xf3));
        }
        xp += 256u;
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4u; ++r) {
        ga[r] += simd_shuffle_xor(ga[r], 8); ga[r] += simd_shuffle_xor(ga[r], 4); ga[r] += simd_shuffle_xor(ga[r], 2); ga[r] += simd_shuffle_xor(ga[r], 1);
        ua[r] += simd_shuffle_xor(ua[r], 8); ua[r] += simd_shuffle_xor(ua[r], 4); ua[r] += simd_shuffle_xor(ua[r], 2); ua[r] += simd_shuffle_xor(ua[r], 1);
    }
    if (hl < 4u && first + hl < p.n_ff) {
        const float gv = ((hl == 0u) ? ga[0] : (hl == 1u) ? ga[1] : (hl == 2u) ? ga[2] : ga[3]) * 0.25f;
        const float uv = ((hl == 0u) ? ua[0] : (hl == 1u) ? ua[1] : (hl == 2u) ? ua[2] : ua[3]) * 0.25f;
        mid[ulong(slot) * p.n_ff + first + hl] = ink_situ_scalar(gv, uv, p.beta, p.lin_beta);
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_gate_up_r1_iq2_s(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *ids [[buffer(2)]],
    device float *mid [[buffer(3)]],
    constant InkMoeGuR1Params &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint2 lut_lo[1024];
    threadgroup uint2 lut_hi[1024];
    for (uint i = tid; i < 1024u; i += 128u) {
        const ulong g = q4_iq2s_grid[i];
        lut_lo[i] = as_type<uint2>(half4(as_type<uchar4>(uint(g))));
        lut_hi[i] = as_type<uint2>(half4(as_type<uchar4>(uint(g >> 32))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint slot = tg.z;
    if (slot >= p.n_used) return;
    const uint hw = lane >> 4, hl = lane & 15u, ib = hl >> 1, hi = hl & 1u;
    const uint first = (tg.x * 8u + sg * 2u + hw) * 4u;
    if (first >= p.n_ff) return;
    const uint eid = ids[slot];
    if (eid >= p.n_experts) {
        if (hl < 4u && first + hl < p.n_ff) mid[ulong(slot) * p.n_ff + first + hl] = 0.0f;
        return;
    }

    const ulong exp_base = ulong(eid) * ulong(2u * p.n_ff) * ulong(p.row_bytes);
    const ulong up_delta = ulong(p.n_ff) * ulong(p.row_bytes);
    const device uchar *wg = w + exp_base + ulong(first) * p.row_bytes;
    const device uchar *wu = wg + up_delta;
    const uint nb = p.n_in >> 8, qs_off = 2u + 2u * hl, sg_off = 34u + 2u * hl;
    const uint qh_off = 66u + ib, sc_off = 74u + ib, hi_sh = 4u * hi;

    float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const device float *xp = x + 16u * hl;
    for (uint b = 0; b < nb; ++b) {
        const float4 xf0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 xf1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 xf2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 xf3 = float4(*(const device packed_float4 *)(xp + 12));
        const ulong boff = ulong(b) * 82UL;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4u; ++r) {
            const device uchar *blk = wg + ulong(first + r < p.n_ff ? r : 0u) * p.row_bytes + boff;
            const uint q2 = ink_u16(blk + qs_off);
            const uint s2 = ink_u16(blk + sg_off);
            const uint qhb = uint(blk[qh_off]) >> hi_sh;
            const uint i0 = (q2 & 255u) | ((qhb & 3u) << 8);
            const uint i1 = (q2 >> 8)   | (((qhb >> 2) & 3u) << 8);
            const uint sc = (uint(blk[sc_off]) >> hi_sh) & 15u;
            const float dl = ink_half(blk) * (0.5f + float(sc));
            ga[r] += dl * (ink_iq_dot8_h4(lut_lo[i0], lut_hi[i0], s2 & 255u, xf0, xf1)
                         + ink_iq_dot8_h4(lut_lo[i1], lut_hi[i1], s2 >> 8,   xf2, xf3));
        }
        xp += 256u;
    }
    xp = x + 16u * hl;
    for (uint b = 0; b < nb; ++b) {
        const float4 xf0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 xf1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 xf2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 xf3 = float4(*(const device packed_float4 *)(xp + 12));
        const ulong boff = ulong(b) * 82UL;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4u; ++r) {
            const device uchar *blk = wu + ulong(first + r < p.n_ff ? r : 0u) * p.row_bytes + boff;
            const uint q2 = ink_u16(blk + qs_off);
            const uint s2 = ink_u16(blk + sg_off);
            const uint qhb = uint(blk[qh_off]) >> hi_sh;
            const uint i0 = (q2 & 255u) | ((qhb & 3u) << 8);
            const uint i1 = (q2 >> 8)   | (((qhb >> 2) & 3u) << 8);
            const uint sc = (uint(blk[sc_off]) >> hi_sh) & 15u;
            const float dl = ink_half(blk) * (0.5f + float(sc));
            ua[r] += dl * (ink_iq_dot8_h4(lut_lo[i0], lut_hi[i0], s2 & 255u, xf0, xf1)
                         + ink_iq_dot8_h4(lut_lo[i1], lut_hi[i1], s2 >> 8,   xf2, xf3));
        }
        xp += 256u;
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4u; ++r) {
        ga[r] += simd_shuffle_xor(ga[r], 8); ga[r] += simd_shuffle_xor(ga[r], 4); ga[r] += simd_shuffle_xor(ga[r], 2); ga[r] += simd_shuffle_xor(ga[r], 1);
        ua[r] += simd_shuffle_xor(ua[r], 8); ua[r] += simd_shuffle_xor(ua[r], 4); ua[r] += simd_shuffle_xor(ua[r], 2); ua[r] += simd_shuffle_xor(ua[r], 1);
    }
    if (hl < 4u && first + hl < p.n_ff) {
        const float gv = ((hl == 0u) ? ga[0] : (hl == 1u) ? ga[1] : (hl == 2u) ? ga[2] : ga[3]) * 0.25f;
        const float uv = ((hl == 0u) ? ua[0] : (hl == 1u) ? ua[1] : (hl == 2u) ? ua[2] : ua[3]) * 0.25f;
        mid[ulong(slot) * p.n_ff + first + hl] = ink_situ_scalar(gv, uv, p.beta, p.lin_beta);
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_gate_up_r1_iq3_xxs(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *ids [[buffer(2)]],
    device float *mid [[buffer(3)]],
    constant InkMoeGuR1Params &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint2 lut[256];
    threadgroup uchar ssigns[128];
    for (uint i = tid; i < 256u; i += 128u) {
        lut[i] = as_type<uint2>(half4(as_type<uchar4>(ink_iq3xxs_grid[i])));
    }
    ssigns[tid] = uchar(ink_iq2_signs(tid));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint slot = tg.z;
    if (slot >= p.n_used) return;
    const uint hw = lane >> 4, hl = lane & 15u, ib = hl >> 1, hi = hl & 1u;
    const uint first = (tg.x * 8u + sg * 2u + hw) * 4u;
    if (first >= p.n_ff) return;
    const uint eid = ids[slot];
    if (eid >= p.n_experts) {
        if (hl < 4u && first + hl < p.n_ff) mid[ulong(slot) * p.n_ff + first + hl] = 0.0f;
        return;
    }

    const ulong exp_base = ulong(eid) * ulong(2u * p.n_ff) * ulong(p.row_bytes);
    const ulong up_delta = ulong(p.n_ff) * ulong(p.row_bytes);
    const device uchar *wg = w + exp_base + ulong(first) * p.row_bytes;
    const device uchar *wu = wg + up_delta;
    const uint nb = p.n_in >> 8, q_off = 2u + 4u * hl, aux_off = 66u + 4u * ib;
    const uint sh_hi = hi ? 14u : 0u;

    float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const device float *xp = x + 16u * hl;
    for (uint b = 0; b < nb; ++b) {
        const float4 xf0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 xf1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 xf2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 xf3 = float4(*(const device packed_float4 *)(xp + 12));
        const ulong boff = ulong(b) * 98UL;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4u; ++r) {
            const device uchar *blk = wg + ulong(first + r < p.n_ff ? r : 0u) * p.row_bytes + boff;
            const uint q4 = ink_u32(blk + q_off);
            const uint aux32 = ink_u32(blk + aux_off);
            const uint aux_h = aux32 >> sh_hi;
            const uint s0 = uint(ssigns[aux_h & 127u]);
            const uint s1 = uint(ssigns[(aux_h >> 7) & 127u]);
            const float dl = ink_half(blk) * (0.5f + float(aux32 >> 28));
            ga[r] += dl * (ink_iq_dot8_h4(lut[q4 & 255u], lut[(q4 >> 8) & 255u], s0, xf0, xf1)
                         + ink_iq_dot8_h4(lut[(q4 >> 16) & 255u], lut[q4 >> 24], s1, xf2, xf3));
        }
        xp += 256u;
    }
    xp = x + 16u * hl;
    for (uint b = 0; b < nb; ++b) {
        const float4 xf0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 xf1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 xf2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 xf3 = float4(*(const device packed_float4 *)(xp + 12));
        const ulong boff = ulong(b) * 98UL;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4u; ++r) {
            const device uchar *blk = wu + ulong(first + r < p.n_ff ? r : 0u) * p.row_bytes + boff;
            const uint q4 = ink_u32(blk + q_off);
            const uint aux32 = ink_u32(blk + aux_off);
            const uint aux_h = aux32 >> sh_hi;
            const uint s0 = uint(ssigns[aux_h & 127u]);
            const uint s1 = uint(ssigns[(aux_h >> 7) & 127u]);
            const float dl = ink_half(blk) * (0.5f + float(aux32 >> 28));
            ua[r] += dl * (ink_iq_dot8_h4(lut[q4 & 255u], lut[(q4 >> 8) & 255u], s0, xf0, xf1)
                         + ink_iq_dot8_h4(lut[(q4 >> 16) & 255u], lut[q4 >> 24], s1, xf2, xf3));
        }
        xp += 256u;
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4u; ++r) {
        ga[r] += simd_shuffle_xor(ga[r], 8); ga[r] += simd_shuffle_xor(ga[r], 4); ga[r] += simd_shuffle_xor(ga[r], 2); ga[r] += simd_shuffle_xor(ga[r], 1);
        ua[r] += simd_shuffle_xor(ua[r], 8); ua[r] += simd_shuffle_xor(ua[r], 4); ua[r] += simd_shuffle_xor(ua[r], 2); ua[r] += simd_shuffle_xor(ua[r], 1);
    }
    if (hl < 4u && first + hl < p.n_ff) {
        const float gv = ((hl == 0u) ? ga[0] : (hl == 1u) ? ga[1] : (hl == 2u) ? ga[2] : ga[3]) * 0.5f;
        const float uv = ((hl == 0u) ? ua[0] : (hl == 1u) ? ua[1] : (hl == 2u) ? ua[2] : ua[3]) * 0.5f;
        mid[ulong(slot) * p.n_ff + first + hl] = ink_situ_scalar(gv, uv, p.beta, p.lin_beta);
    }
}

// Magic zero-conversion Q2_0 dot16: maps {0,1,2,3} -> {2.0h, 2.5h, 3.0h, 3.5h} via ((q & mask) << sh) + 0x40004000u.
// Actual weight = d * (k - 1) = (2 * d) * ((2.0 + 0.5*k) - 2.5), exact for all k in {0,1,2,3}.
static inline float ink_q2_0_dot16_magic(
    uint q,
    float2 a02, float2 a13, float2 b02, float2 b13,
    float2 c02, float2 c13, float2 d02, float2 d13,
    float sumx25)
{
    const half2 w0a = as_type<half2>(((q & 0x00030003u) << 8) + 0x40004000u);
    const half2 w0b = as_type<half2>(( q & 0x03000300u      ) + 0x40004000u);
    const half2 w1a = as_type<half2>(((q & 0x000C000Cu) << 6) + 0x40004000u);
    const half2 w1b = as_type<half2>(((q & 0x0C000C00u) >> 2) + 0x40004000u);
    const half2 w2a = as_type<half2>(((q & 0x00300030u) << 4) + 0x40004000u);
    const half2 w2b = as_type<half2>(((q & 0x30003000u) >> 4) + 0x40004000u);
    const half2 w3a = as_type<half2>(((q & 0x00C000C0u) << 2) + 0x40004000u);
    const half2 w3b = as_type<half2>(((q & 0xC000C000u) >> 6) + 0x40004000u);
    return ((dot(float2(w0a), a02) + dot(float2(w0b), a13))
          + (dot(float2(w1a), b02) + dot(float2(w1b), b13)))
         + ((dot(float2(w2a), c02) + dot(float2(w2b), c13))
          + (dot(float2(w3a), d02) + dot(float2(w3b), d13)))
         - sumx25;
}

// Single-row fused Q2_0 down projection + weighted sum across all n_used experts into y (no reduce dispatch).
// Quarter-warp (8 lanes) = 8 x 16-weight chunks = 128 weights/iter (9 exact iters for n_in = 1152 -> 0 idle lanes).
// 4 quarter-warps/SG x 4 rows = 16 rows/TG; NSG = 1 -> 0 B TG memory.
// Grid: [(n_out + 15) / 16, 1, 1], threads: [32, 1, 1].
[[max_total_threads_per_threadgroup(32)]]
kernel void ink_moe_down_r1_q2_0(
    const device uchar *w [[buffer(0)]],
    const device float *mid [[buffer(1)]],
    const device uint *ids [[buffer(2)]],
    const device float *weights [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant InkMoeDnR1Params &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint qw = lane >> 3;
    const uint ql = lane & 7u;
    const uint first = (tg * 4u + qw) * 4u;
    if (first >= p.n_out) return;

    const uint nc = p.n_in >> 4;
    const ulong exp_stride = ulong(p.n_out) * ulong(p.row_bytes);
    const ulong row_base = ulong(first) * p.row_bytes;

    float yacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0; s < p.n_used; ++s) {
        const uint eid = ids[s];
        if (eid >= p.n_experts) continue;
        const float wt2 = 2.0f * weights[s];
        const device uchar *wb = w + ulong(eid) * exp_stride + row_base;
        const device float *x_cur = mid + ulong(s) * p.n_in;

        for (uint c = ql; c < nc; c += 8u) {
            const device float4 *x4 = (const device float4 *)(x_cur + 16u * c);
            const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
            const float2 a02(x0.x, x2.x), a13(x1.x, x3.x);
            const float2 b02(x0.y, x2.y), b13(x1.y, x3.y);
            const float2 c02(x0.z, x2.z), c13(x1.z, x3.z);
            const float2 d02(x0.w, x2.w), d13(x1.w, x3.w);
            const float sumx25 = 2.5f * dot((x0 + x1) + (x2 + x3), float4(1.0f));
            const ulong boff = ulong(c >> 2) * 18UL;
            const uint qoff = 2u + 4u * (c & 3u);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4u; ++r) {
                const device uchar *blk = wb + ulong(first + r < p.n_out ? r : 0u) * p.row_bytes + boff;
                const uint q = ink_u32(blk + qoff);
                yacc[r] += (wt2 * ink_half(blk)) * ink_q2_0_dot16_magic(q, a02, a13, b02, b13, c02, c13, d02, d13, sumx25);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4u; ++r) {
        yacc[r] += simd_shuffle_xor(yacc[r], 4);
        yacc[r] += simd_shuffle_xor(yacc[r], 2);
        yacc[r] += simd_shuffle_xor(yacc[r], 1);
    }
    if (ql < 4u && first + ql < p.n_out) {
        const float outv = (ql == 0u) ? yacc[0] : (ql == 1u) ? yacc[1] : (ql == 2u) ? yacc[2] : yacc[3];
        y[first + ql] = outv;
    }
}

// Single-row IQ4_NL down projection across all n_used experts in one dispatch (grid.z = n_used).
// Half-warp (16 lanes) = 4 blocks = 128 weights/iter (9 exact iters for n_in = 1152 -> 0 idle lanes).
// 2 half-warps/SG x 4 rows = 8 rows/SG; NSG = 2 -> 16 rows/TG.
// Grid: [(n_out + 15) / 16, 1, n_used], threads: [64, 1, 1].
[[max_total_threads_per_threadgroup(64)]]
kernel void ink_moe_down_r1_iq4_nl(
    const device uchar *w [[buffer(0)]],
    const device float *mid [[buffer(1)]],
    const device uint *ids [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant InkMoeDnR1Params &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float ktab[16];
    if (sg == 0u && lane < 16u) ktab[lane] = q4_kvalues_iq4nl[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hw = lane >> 4;
    const uint hl = lane & 15u;
    const uint first = (tg.x * 4u + sg * 2u + hw) * 4u;
    const uint slot = tg.z;
    if (first >= p.n_out || slot >= p.n_used) return;
    const uint eid = ids[slot];
    if (eid >= p.n_experts) {
        if (hl < 4u && first + hl < p.n_out) out[ulong(slot) * p.n_out + first + hl] = 0.0f;
        return;
    }
    const device uchar *wb = w + ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes) + ulong(first) * p.row_bytes;
    const device float *x_cur = mid + ulong(slot) * p.n_in;
    const uint nb = p.n_in >> 5;
    const uint ib_loc = hl >> 2;
    const uint l = hl & 3u;
    const uint qoff = 2u + 8u * (l & 1u);
    const uint shift = 4u * (l >> 1);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint ib = ib_loc; ib < nb; ib += 4u) {
        const uint k = (ib << 5) + (l << 3);
        const float4 x0 = float4(*(const device packed_float4 *)(x_cur + k));
        const float4 x1 = float4(*(const device packed_float4 *)(x_cur + k + 4));
        const ulong boff = ulong(ib) * 18UL;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4u; ++r) {
            const device uchar *blk = wb + ulong(first + r < p.n_out ? r : 0u) * p.row_bytes + boff;
            const uchar4 c0 = as_type<uchar4>((ink_u32(blk + qoff) >> shift) & 0x0F0F0F0Fu);
            const uchar4 c1 = as_type<uchar4>((ink_u32(blk + qoff + 4) >> shift) & 0x0F0F0F0Fu);
            const float4 wv0(ktab[c0.x], ktab[c0.y], ktab[c0.z], ktab[c0.w]);
            const float4 wv1(ktab[c1.x], ktab[c1.y], ktab[c1.z], ktab[c1.w]);
            acc[r] += ink_half(blk) * (dot(wv0, x0) + dot(wv1, x1));
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4u; ++r) {
        acc[r] += simd_shuffle_xor(acc[r], 8);
        acc[r] += simd_shuffle_xor(acc[r], 4);
        acc[r] += simd_shuffle_xor(acc[r], 2);
        acc[r] += simd_shuffle_xor(acc[r], 1);
    }
    if (hl < 4u && first + hl < p.n_out) {
        const float outv = (hl == 0u) ? acc[0] : (hl == 1u) ? acc[1] : (hl == 2u) ? acc[2] : acc[3];
        out[ulong(slot) * p.n_out + first + hl] = outv;
    }
}

// Weighted sum over n_used experts: y[row, j] = sum_s weights[row, s] * out_e[row, s, j].
kernel void ink_moe_reduce(
    const device float4 *out_e [[buffer(0)]],
    const device float *weights [[buffer(1)]],
    device float4 *y [[buffer(2)]],
    constant InkMoeRedParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint n4 = p.n_embd >> 2;
    const uint j4 = gid.x, row = gid.y;
    if (j4 >= n4 || row >= p.n_rows) return;
    float4 sum = float4(0.0f);
    const ulong base_slot = ulong(row) * p.n_used;
    for (uint s = 0; s < p.n_used; s++) {
        sum += weights[base_slot + s] * out_e[(base_slot + s) * n4 + j4];
    }
    y[ulong(row) * n4 + j4] = sum;
}

// Split-row SiTU activation for grouped multi-row MoE:
// Reads gate = gu[entry, 0..n_ff-1], up = gu[entry, n_ff..2*n_ff-1], writes mid[entry, 0..n_ff-1].
// Grid: [(n_ff / 4 + 255) / 256, n_entries, 1], threads: [256, 1, 1].
kernel void ink_moe_situ_split(
    const device float4 *gu [[buffer(0)]],
    device float4 *mid [[buffer(1)]],
    constant InkSituParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint n4 = p.n_ff >> 2;
    const uint j4 = gid.x, ent = gid.y;
    if (j4 >= n4 || ent >= p.n_entries) return;
    const ulong gu_base = ulong(ent) * (2u * n4);
    const float4 g = gu[gu_base + j4];
    const float4 u = gu[gu_base + n4 + j4];
    const float4 sg = 1.0f / (1.0f + precise::exp(-g));
    const float4 tg = p.beta * precise::tanh(clamp(g / p.beta, float4(-20.0f), float4(20.0f)));
    const float4 tu = p.lin_beta * precise::tanh(clamp(u / p.lin_beta, float4(-20.0f), float4(20.0f)));
    mid[ulong(ent) * n4 + j4] = tg * sg * tu;
}

// ---------- InkMoe grouped multi-row (rows = 2..512) ----------

constant uint INK_MOE_R = 32;
constant uint INK_MOE_O = 64;
constant uint INK_MOE_K = 32;
constant uint INK_MOE_KS = 36;
constant uint INK_MOE_THREADS = 256;

// Groups (row, slot) entries by expert ID into 32-row tile descriptors.
// Single threadgroup of 256 threads; supports up to 1024 experts.
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_moe_group(
    const device uint *ids [[buffer(0)]],
    device uint *tiles [[buffer(1)]],
    device uint *entries [[buffer(2)]],
    constant InkGroupParams &p [[buffer(3)]],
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

    if (tid == 0u) {
        uint base = 0;
        uint tile = 0;
        for (uint e = 0; e < p.n_experts; e++) {
            const uint n = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            atomic_store_explicit(&pos[e], base, memory_order_relaxed);
            for (uint k = 0; k < n && tile < p.max_tiles; k += INK_MOE_R) {
                tiles[1 + 3 * tile]     = e;
                tiles[1 + 3 * tile + 1] = base + k;
                tiles[1 + 3 * tile + 2] = min(INK_MOE_R, n - k);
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
[[max_total_threads_per_threadgroup(INK_MOE_THREADS)]]
kernel void ink_moe_mm_grouped(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *tiles [[buffer(2)]],
    const device uint *entries [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant InkMoeGrpParams &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tg.y >= tiles[0]) return;

    threadgroup union {
        struct {
            float xs[INK_MOE_R * INK_MOE_KS];
            float ws[INK_MOE_O * INK_MOE_KS];
        } k;
        float out[INK_MOE_R * INK_MOE_O];
    } smem;
    threadgroup uchar lut[Q::LUT_BYTES];
    threadgroup uint ent[INK_MOE_R];

    const uint eid   = tiles[1 + 3 * tg.y];
    const uint ebase = tiles[1 + 3 * tg.y + 1];
    const uint nr    = min(tiles[1 + 3 * tg.y + 2], INK_MOE_R);
    if (tid < nr) ent[tid] = entries[ebase + tid];
    Q::load_lut(lut, tid, INK_MOE_THREADS);
    if (Q::LUT_BYTES <= 16) threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint o0 = tg.x * INK_MOE_O;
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

    for (uint k = 0; k < p.n_in; k += INK_MOE_K) {
        const float4 xv = (xr < nr)
            ? float4(*(const device packed_float4 *)(x + ulong(src_row) * p.n_in + k + xc))
            : float4(0.0f);
        *(threadgroup float4 *)(smem.k.xs + xr * INK_MOE_KS + xc) = xv;

        float4 wv0 = float4(0.0f), wv1 = float4(0.0f);
        if (w_ok) Q::decode8(wrow, k, part, lut, wv0, wv1);
        ink_store8_ws_row(smem.k.ws + wo * INK_MOE_KS, part, wv0, wv1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            for (uint kk = 0; kk < INK_MOE_K; kk += 8) {
                simdgroup_float8x8 xa;
                simdgroup_load(xa, smem.k.xs + sr * INK_MOE_KS + kk, INK_MOE_KS);
                simdgroup_float8x8 wb[4];
                for (uint c = 0; c < 4; c++) simdgroup_load(wb[c], smem.k.ws + (so + 8 * c) * INK_MOE_KS + kk, INK_MOE_KS, ulong2(0, 0), true);
                for (uint c = 0; c < 4; c++) simdgroup_multiply_accumulate(acc[c], xa, wb[c], acc[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        for (uint c = 0; c < 4; c++)
            simdgroup_store(acc[c], smem.out + sr * INK_MOE_O + so + 8 * c, INK_MOE_O);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < INK_MOE_R * INK_MOE_O; e += INK_MOE_THREADS) {
        const uint r = e >> 6, c = e & 63u;
        if (r < nr && o0 + c < p.n_out) y[ulong(ent[r]) * p.n_out + o0 + c] = smem.out[e];
    }
}

#define INK_MOE_GRP(NAME, Q) \
    template [[host_name("ink_moe_grp_" NAME)]] kernel void ink_moe_mm_grouped<Q>( \
        const device uchar *, const device float *, const device uint *, const device uint *, device float *, \
        constant InkMoeGrpParams &, uint2, uint, uint);
INK_MOE_GRP("iq1_s",   Q4IQ1_S)
INK_MOE_GRP("iq1_m",   Q4IQ1_M)
INK_MOE_GRP("iq2_xxs", Q4IQ2_XXS)
INK_MOE_GRP("iq2_xs",  Q4IQ2_XS)
INK_MOE_GRP("iq2_s",   Q4IQ2_S)
INK_MOE_GRP("iq3_xxs", InkIQ3_XXS)
INK_MOE_GRP("q2_0",    InkQ2_0)
INK_MOE_GRP("iq4_nl",  InkIQ4_NL)
#undef INK_MOE_GRP

// ---------- InkMoe small-batch (rows = 2..8): fused top-k + grouping + per-expert LUT GEMV ----------

// Fused sigmoid + bias + top-k + renorm * weight_scale + unique-expert grouping for n_rows = 2..8.
// Produces exact same sc.ids and sc.weights (same order, ties -> lower expert ID) as ink_moe_topk,
// plus compact tiles[] (1 + 3 * n_unique uints) and entries[] listing chosen (row, slot) pairs per expert.
// Grid: [1, 1, 1], threads: [256, 1, 1].
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_moe_topk_group_sb(
    const device float *logits [[buffer(0)]],
    const device float *bias [[buffer(1)]],
    device uint *out_ids [[buffer(2)]],
    device float *out_weights [[buffer(3)]],
    device uint *tiles [[buffer(4)]],
    device uint *entries [[buffer(5)]],
    constant InkTopkParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint cnt[1024];
    threadgroup uint pos[1024];
    threadgroup uint all_ids[128];
    threadgroup uint tg_top_id[8][16];
    threadgroup float tg_top_p[8][16];

    for (uint e = tid; e < p.n_experts; e += 256u) cnt[e] = 0u;

    if (p.n_experts <= 256u && p.n_rows <= 8u) {
        if (sg < p.n_rows) {
            const device float *z = logits + ulong(sg) * p.n_experts;
            float pr[8];
            float sc[8];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; j++) {
                const uint e = lane + 32u * j;
                if (e < p.n_experts) {
                    const float pv = 1.0f / (1.0f + precise::exp(-z[e]));
                    pr[j] = pv;
                    sc[j] = p.has_bias ? (pv + bias[e]) : pv;
                } else {
                    pr[j] = 0.0f;
                    sc[j] = -INFINITY;
                }
            }
            for (uint k = 0; k < p.n_used; k++) {
                float bv = -INFINITY;
                uint bi = 0xFFFFFFFFu;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; j++) {
                    const uint e = lane + 32u * j;
                    if (e < p.n_experts) ink_better(bv, bi, sc[j], e);
                }
                for (ushort o = 16; o > 0; o >>= 1) {
                    const float ov = simd_shuffle_down(bv, o);
                    const uint oi = simd_shuffle_down(bi, o);
                    ink_better(bv, bi, ov, oi);
                }
                const uint chosen_raw = simd_broadcast_first(bi);
                const uint chosen = (chosen_raw < p.n_experts) ? chosen_raw : 0u;
                float my_p = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; j++) {
                    if (lane + 32u * j == chosen) {
                        my_p = pr[j];
                        sc[j] = -INFINITY;
                    }
                }
                const float win_p = simd_sum(my_p);
                if (lane == 0u) {
                    tg_top_id[sg][k] = chosen;
                    tg_top_p[sg][k] = win_p;
                }
            }
            if (lane == 0u) {
                float sum_p = 0.0f;
                for (uint k = 0; k < p.n_used; k++) sum_p += tg_top_p[sg][k];
                const float scale = p.weight_scale / (sum_p + 1.0e-20f);
                const uint base_idx = sg * p.n_used;
                for (uint k = 0; k < p.n_used; k++) {
                    const uint eid = tg_top_id[sg][k];
                    out_ids[base_idx + k] = eid;
                    out_weights[base_idx + k] = tg_top_p[sg][k] * scale;
                    all_ids[base_idx + k] = eid;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        threadgroup float prob[1024];
        threadgroup float score[1024];
        threadgroup float pv[8];
        threadgroup uint pi[8];
        threadgroup uint top_id[16];
        threadgroup float top_p[16];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint row = 0; row < p.n_rows; row++) {
            const device float *z = logits + ulong(row) * p.n_experts;
            for (uint e = tid; e < p.n_experts; e += 256u) {
                const float pr = 1.0f / (1.0f + precise::exp(-z[e]));
                prob[e] = pr;
                score[e] = p.has_bias ? (pr + bias[e]) : pr;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0; k < p.n_used; k++) {
                float bv = -INFINITY;
                uint bi = 0xFFFFFFFFu;
                for (uint e = tid; e < p.n_experts; e += 256u) ink_better(bv, bi, score[e], e);
                for (ushort o = 16; o > 0; o >>= 1) {
                    const float ov = simd_shuffle_down(bv, o);
                    const uint oi = simd_shuffle_down(bi, o);
                    ink_better(bv, bi, ov, oi);
                }
                if (lane == 0u) { pv[sg] = bv; pi[sg] = bi; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    bv = lane < 8u ? pv[lane] : -INFINITY;
                    bi = lane < 8u ? pi[lane] : 0xFFFFFFFFu;
                    for (ushort o = 4; o > 0; o >>= 1) {
                        const float ov = simd_shuffle_down(bv, o);
                        const uint oi = simd_shuffle_down(bi, o);
                        ink_better(bv, bi, ov, oi);
                    }
                    if (lane == 0u) {
                        const uint chosen = (bi < p.n_experts) ? bi : 0u;
                        top_id[k] = chosen;
                        top_p[k] = prob[chosen];
                        score[chosen] = -INFINITY;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (tid == 0u) {
                float sum_p = 0.0f;
                for (uint k = 0; k < p.n_used; k++) sum_p += top_p[k];
                const float scale = p.weight_scale / (sum_p + 1.0e-20f);
                const uint base_idx = row * p.n_used;
                for (uint k = 0; k < p.n_used; k++) {
                    const uint eid = top_id[k];
                    out_ids[base_idx + k] = eid;
                    out_weights[base_idx + k] = top_p[k] * scale;
                    all_ids[base_idx + k] = eid;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        const uint total = p.n_rows * p.n_used;
        for (uint idx = 0; idx < total; idx++) {
            const uint eid = all_ids[idx];
            if (eid < p.n_experts) cnt[eid]++;
        }
        uint base = 0u;
        uint n1 = 0u;
        uint n2 = 0u;
        for (uint e = 0; e < p.n_experts; e++) {
            const uint n = cnt[e];
            pos[e] = base;
            if (n == 1u) {
                tiles[2u + 3u * n1]      = e;
                tiles[2u + 3u * n1 + 1u] = base;
                tiles[2u + 3u * n1 + 2u] = 1u;
                n1++;
            } else if (n > 1u) {
                n2++;
            }
            base += n;
        }
        uint b2 = n1;
        for (uint e = 0; e < p.n_experts; e++) {
            const uint n = cnt[e];
            if (n > 1u) {
                tiles[2u + 3u * b2]      = e;
                tiles[2u + 3u * b2 + 1u] = pos[e];
                tiles[2u + 3u * b2 + 2u] = n;
                b2++;
            }
        }
        tiles[0] = n1;
        tiles[1] = n2;
        for (uint idx = 0; idx < total; idx++) {
            const uint eid = all_ids[idx];
            if (eid < p.n_experts) {
                entries[pos[eid]++] = idx;
            }
        }
    }
}

static inline float ink_hsum16_xor(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

static inline float ink_qsum8_xor(float v) {
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

struct InkSb1IQ1_S {
    static constexpr constant uint LUT_BYTES = 2048u * 4u;
    static constexpr constant float SCALE = 1.0f;
    static void load_lut(threadgroup uchar *lut, uint tid) {
        threadgroup uint4 *t = (threadgroup uint4 *)lut;
        const constant uint4 *src = (const constant uint4 *)q4_iq1s_grid;
        for (uint i = tid; i < 512u; i += 128u) t[i] = src[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static inline float dot16_r1(const device uchar *row, uint b, uint hl, const threadgroup uchar *lut,
                                 float4 xf0, float4 xf1, float4 xf2, float4 xf3) {
        const threadgroup uint *t = (const threadgroup uint *)lut;
        const uint ib = hl >> 1, hi = hl & 1u;
        const device uchar *blk = row + ulong(b) * 50UL;
        const uint q2 = ink_u16(blk + 2u + 4u * ib + 2u * hi);
        const uint qhv = ink_u16(blk + 34u + 2u * ib);
        const float dl2 = ink_half(blk) * float(4u * ((qhv >> 12) & 7u) + 2u);
        const float dp = (qhv & 0x8000u) ? -1.5625f : -1.4375f;
        const uint h_sh0 = hi ? 6u : 0u, h_sh1 = hi ? 9u : 3u;
        const uint g0 = t[(q2 & 255u) | (((qhv >> h_sh0) & 7u) << 8)];
        const uint g1 = t[(q2 >> 8)   | (((qhv >> h_sh1) & 7u) << 8)];
        const float2 a02(xf0.x, xf0.z), a13(xf0.y, xf0.w), a46(xf1.x, xf1.z), a57(xf1.y, xf1.w);
        const float2 b02(xf2.x, xf2.z), b13(xf2.y, xf2.w), b46(xf3.x, xf3.z), b57(xf3.y, xf3.w);
        const float sx = dot((xf0 + xf1) + (xf2 + xf3), float4(1.0f));
        return dl2 * (ink_iq1_dot8_magic(g0, a02, a13, a46, a57)
                    + ink_iq1_dot8_magic(g1, b02, b13, b46, b57) + dp * sx);
    }
};

struct InkSb1IQ1_M {
    static constexpr constant uint LUT_BYTES = 2048u * 4u;
    static constexpr constant float SCALE = 1.0f;
    static void load_lut(threadgroup uchar *lut, uint tid) {
        threadgroup uint4 *t = (threadgroup uint4 *)lut;
        const constant uint4 *src = (const constant uint4 *)q4_iq1s_grid;
        for (uint i = tid; i < 512u; i += 128u) t[i] = src[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static inline float dot16_r1(const device uchar *row, uint b, uint hl, const threadgroup uchar *lut,
                                 float4 xf0, float4 xf1, float4 xf2, float4 xf3) {
        const threadgroup uint *t = (const threadgroup uint *)lut;
        const device uchar *blk = row + ulong(b) * 56UL;
        const ushort4 sc4 = ushort4(*(const device packed_ushort4 *)(blk + 48u));
        const ushort d_bits = ushort((sc4.x >> 12) | ((sc4.y >> 8) & 0x00F0u) | ((sc4.z >> 4) & 0x0F00u) | (sc4.w & 0xF000u));
        const float d = float(as_type<half>(d_bits));
        const uint sc = (uint(sc4[hl >> 2]) >> (3u * (hl & 3u))) & 7u;
        const float dl2 = d * float(4u * sc + 2u);
        const uint q2 = ink_u16(blk + 2u * hl);
        const uint qhb = uint(blk[32u + hl]);
        const float dp0 = (qhb & 0x08u) ? -1.5625f : -1.4375f;
        const float dp1 = (qhb & 0x80u) ? -1.5625f : -1.4375f;
        const uint g0 = t[(q2 & 255u) | ((qhb & 7u) << 8)];
        const uint g1 = t[(q2 >> 8)   | (((qhb >> 4) & 7u) << 8)];
        const float2 a02(xf0.x, xf0.z), a13(xf0.y, xf0.w), a46(xf1.x, xf1.z), a57(xf1.y, xf1.w);
        const float2 b02(xf2.x, xf2.z), b13(xf2.y, xf2.w), b46(xf3.x, xf3.z), b57(xf3.y, xf3.w);
        const float sx0 = dot(xf0 + xf1, float4(1.0f));
        const float sx1 = dot(xf2 + xf3, float4(1.0f));
        return dl2 * ((ink_iq1_dot8_magic(g0, a02, a13, a46, a57) + dp0 * sx0)
                    + (ink_iq1_dot8_magic(g1, b02, b13, b46, b57) + dp1 * sx1));
    }
};

struct InkSb1IQ2_XXS {
    static constexpr constant uint LUT_BYTES = 256u * 16u;
    static constexpr constant float SCALE = 0.25f;
    static void load_lut(threadgroup uchar *lut, uint tid) {
        threadgroup uint2 *lo = (threadgroup uint2 *)lut;
        threadgroup uint2 *hi = lo + 256u;
        for (uint i = tid; i < 256u; i += 128u) {
            const ulong g = q4_iq2xxs_grid[i];
            lo[i] = as_type<uint2>(half4(as_type<uchar4>(uint(g))));
            hi[i] = as_type<uint2>(half4(as_type<uchar4>(uint(g >> 32))));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static inline float dot16_r1(const device uchar *row, uint b, uint hl, const threadgroup uchar *lut,
                                 float4 xf0, float4 xf1, float4 xf2, float4 xf3) {
        const threadgroup uint2 *lo = (const threadgroup uint2 *)lut;
        const threadgroup uint2 *hi = lo + 256u;
        const uint ib = hl >> 1, hi_bit = hl & 1u;
        const device uchar *blk = row + ulong(b) * 66UL;
        const uint qpair = ink_u16(blk + 2u + 8u * ib + 2u * hi_bit);
        const uint aux32 = ink_u32(blk + 6u + 8u * ib);
        const uint i0 = qpair & 255u, i1 = qpair >> 8;
        const uint aux_h = aux32 >> (hi_bit ? 14u : 0u);
        const uint s0 = ink_iq2_signs(aux_h & 127u);
        const uint s1 = ink_iq2_signs((aux_h >> 7) & 127u);
        const float dl = ink_half(blk) * (0.5f + float(aux32 >> 28));
        return dl * (ink_iq_dot8_h4(lo[i0], hi[i0], s0, xf0, xf1)
                   + ink_iq_dot8_h4(lo[i1], hi[i1], s1, xf2, xf3));
    }
};

struct InkSb1IQ2_XS {
    static constexpr constant uint LUT_BYTES = 512u * 16u + 128u;
    static constexpr constant float SCALE = 0.25f;
    static void load_lut(threadgroup uchar *lut, uint tid) {
        threadgroup uint2 *lo = (threadgroup uint2 *)lut;
        threadgroup uint2 *hi = lo + 512u;
        threadgroup uchar *ssigns = lut + 512u * 16u;
        for (uint i = tid; i < 512u; i += 128u) {
            const ulong g = q4_iq2xs_grid[i];
            lo[i] = as_type<uint2>(half4(as_type<uchar4>(uint(g))));
            hi[i] = as_type<uint2>(half4(as_type<uchar4>(uint(g >> 32))));
        }
        ssigns[tid] = uchar(ink_iq2_signs(tid));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static inline float dot16_r1(const device uchar *row, uint b, uint hl, const threadgroup uchar *lut,
                                 float4 xf0, float4 xf1, float4 xf2, float4 xf3) {
        const threadgroup uint2 *lo = (const threadgroup uint2 *)lut;
        const threadgroup uint2 *hi = lo + 512u;
        const threadgroup uchar *ssigns = lut + 512u * 16u;
        const uint ib = hl >> 1, hi_bit = hl & 1u;
        const device uchar *blk = row + ulong(b) * 74UL;
        const uint q32 = ink_u32(blk + 2u + 4u * hl);
        const uint q0 = q32 & 0xFFFFu, q1 = q32 >> 16;
        const uint i0 = q0 & 511u, i1 = q1 & 511u;
        const uint s0 = uint(ssigns[q0 >> 9]), s1 = uint(ssigns[q1 >> 9]);
        const uint sc = (uint(blk[66u + ib]) >> (4u * hi_bit)) & 15u;
        const float dl = ink_half(blk) * (0.5f + float(sc));
        return dl * (ink_iq_dot8_h4(lo[i0], hi[i0], s0, xf0, xf1)
                   + ink_iq_dot8_h4(lo[i1], hi[i1], s1, xf2, xf3));
    }
};

struct InkSb1IQ2_S {
    static constexpr constant uint LUT_BYTES = 1024u * 16u;
    static constexpr constant float SCALE = 0.25f;
    static void load_lut(threadgroup uchar *lut, uint tid) {
        threadgroup uint2 *lo = (threadgroup uint2 *)lut;
        threadgroup uint2 *hi = lo + 1024u;
        for (uint i = tid; i < 1024u; i += 128u) {
            const ulong g = q4_iq2s_grid[i];
            lo[i] = as_type<uint2>(half4(as_type<uchar4>(uint(g))));
            hi[i] = as_type<uint2>(half4(as_type<uchar4>(uint(g >> 32))));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static inline float dot16_r1(const device uchar *row, uint b, uint hl, const threadgroup uchar *lut,
                                 float4 xf0, float4 xf1, float4 xf2, float4 xf3) {
        const threadgroup uint2 *lo = (const threadgroup uint2 *)lut;
        const threadgroup uint2 *hi = lo + 1024u;
        const uint ib = hl >> 1, hi_bit = hl & 1u, hi_sh = 4u * hi_bit;
        const device uchar *blk = row + ulong(b) * 82UL;
        const uint q2 = ink_u16(blk + 2u + 2u * hl);
        const uint s2 = ink_u16(blk + 34u + 2u * hl);
        const uint qhb = uint(blk[66u + ib]) >> hi_sh;
        const uint i0 = (q2 & 255u) | ((qhb & 3u) << 8);
        const uint i1 = (q2 >> 8)   | (((qhb >> 2) & 3u) << 8);
        const uint sc = (uint(blk[74u + ib]) >> hi_sh) & 15u;
        const float dl = ink_half(blk) * (0.5f + float(sc));
        return dl * (ink_iq_dot8_h4(lo[i0], hi[i0], s2 & 255u, xf0, xf1)
                   + ink_iq_dot8_h4(lo[i1], hi[i1], s2 >> 8,   xf2, xf3));
    }
};

struct InkSb1IQ3_XXS {
    static constexpr constant uint LUT_BYTES = 256u * 8u + 128u;
    static constexpr constant float SCALE = 0.5f;
    static void load_lut(threadgroup uchar *lut, uint tid) {
        threadgroup uint2 *t = (threadgroup uint2 *)lut;
        threadgroup uchar *ssigns = lut + 256u * 8u;
        for (uint i = tid; i < 256u; i += 128u) {
            t[i] = as_type<uint2>(half4(as_type<uchar4>(ink_iq3xxs_grid[i])));
        }
        ssigns[tid] = uchar(ink_iq2_signs(tid));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    static inline float dot16_r1(const device uchar *row, uint b, uint hl, const threadgroup uchar *lut,
                                 float4 xf0, float4 xf1, float4 xf2, float4 xf3) {
        const threadgroup uint2 *t = (const threadgroup uint2 *)lut;
        const threadgroup uchar *ssigns = lut + 256u * 8u;
        const uint ib = hl >> 1, hi_bit = hl & 1u;
        const device uchar *blk = row + ulong(b) * 98UL;
        const uint q4 = ink_u32(blk + 2u + 4u * hl);
        const uint aux32 = ink_u32(blk + 66u + 4u * ib);
        const uint aux_h = aux32 >> (hi_bit ? 14u : 0u);
        const uint s0 = uint(ssigns[aux_h & 127u]);
        const uint s1 = uint(ssigns[(aux_h >> 7) & 127u]);
        const float dl = ink_half(blk) * (0.5f + float(aux32 >> 28));
        return dl * (ink_iq_dot8_h4(t[q4 & 255u], t[(q4 >> 8) & 255u], s0, xf0, xf1)
                   + ink_iq_dot8_h4(t[(q4 >> 16) & 255u], t[q4 >> 24], s1, xf2, xf3));
    }
};

// Bucket 0 (nr == 1): zero-spill LUT GEMV fused gate_up + SiTU for experts chosen by 1 row.
// Grid: [(n_ff + 31) / 32, max_n1, 1], threads: [128, 1, 1].
template <typename Q>
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_gu_sb1(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *tiles [[buffer(2)]],
    const device uint *entries [[buffer(3)]],
    device float *mid [[buffer(4)]],
    constant InkMoeGuR1Params &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= tiles[0]) return;

    threadgroup uchar lut[Q::LUT_BYTES];
    Q::load_lut(lut, tid);

    const uint eid   = tiles[2u + 3u * tg.y];
    const uint ebase = tiles[2u + 3u * tg.y + 1u];
    const uint e0    = entries[ebase];
    const uint r0    = e0 / p.n_used;

    const uint hw = lane >> 4, hl = lane & 15u;
    const uint first = (tg.x * 8u + sg * 2u + hw) * 4u;
    if (first >= p.n_ff) return;

    if (eid >= p.n_experts) {
        if (hl < 4u && first + hl < p.n_ff) mid[ulong(e0) * p.n_ff + first + hl] = 0.0f;
        return;
    }

    const ulong exp_base = ulong(eid) * ulong(2u * p.n_ff) * ulong(p.row_bytes);
    const ulong up_delta = ulong(p.n_ff) * ulong(p.row_bytes);
    const device uchar *wg = w + exp_base + ulong(first) * p.row_bytes;
    const device uchar *wu = wg + up_delta;
    const uint nb = p.n_in >> 8;

    float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device float *xr = x + ulong(r0) * p.n_in + 16u * hl;
    const device float *xp = xr;
    for (uint b = 0; b < nb; ++b) {
        const float4 xf0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 xf1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 xf2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 xf3 = float4(*(const device packed_float4 *)(xp + 12));
        #pragma clang loop unroll(full)
        for (uint f = 0; f < 4u; ++f) {
            const device uchar *wrow = wg + ulong(first + f < p.n_ff ? f : 0u) * p.row_bytes;
            ga[f] += Q::dot16_r1(wrow, b, hl, lut, xf0, xf1, xf2, xf3);
        }
        xp += 256u;
    }
    xp = xr;
    for (uint b = 0; b < nb; ++b) {
        const float4 xf0 = float4(*(const device packed_float4 *)(xp +  0));
        const float4 xf1 = float4(*(const device packed_float4 *)(xp +  4));
        const float4 xf2 = float4(*(const device packed_float4 *)(xp +  8));
        const float4 xf3 = float4(*(const device packed_float4 *)(xp + 12));
        #pragma clang loop unroll(full)
        for (uint f = 0; f < 4u; ++f) {
            const device uchar *wrow = wu + ulong(first + f < p.n_ff ? f : 0u) * p.row_bytes;
            ua[f] += Q::dot16_r1(wrow, b, hl, lut, xf0, xf1, xf2, xf3);
        }
        xp += 256u;
    }
    #pragma clang loop unroll(full)
    for (uint f = 0; f < 4u; ++f) {
        ga[f] = ink_hsum16_xor(ga[f]);
        ua[f] = ink_hsum16_xor(ua[f]);
    }
    if (hl < 4u && first + hl < p.n_ff) {
        const float gv = ((hl == 0u) ? ga[0] : (hl == 1u) ? ga[1] : (hl == 2u) ? ga[2] : ga[3]) * Q::SCALE;
        const float uv = ((hl == 0u) ? ua[0] : (hl == 1u) ? ua[1] : (hl == 2u) ? ua[2] : ua[3]) * Q::SCALE;
        mid[ulong(e0) * p.n_ff + first + hl] = ink_situ_scalar(gv, uv, p.beta, p.lin_beta);
    }
}

#define INK_MOE_GU_SB1(NAME, Q) \
    template [[host_name("ink_moe_gu_sb1_" NAME)]] kernel void ink_moe_gu_sb1<Q>( \
        const device uchar *, const device float *, const device uint *, const device uint *, device float *, \
        constant InkMoeGuR1Params &, uint2, uint, uint, uint);
INK_MOE_GU_SB1("iq1_s",   InkSb1IQ1_S)
INK_MOE_GU_SB1("iq1_m",   InkSb1IQ1_M)
INK_MOE_GU_SB1("iq2_xxs", InkSb1IQ2_XXS)
INK_MOE_GU_SB1("iq2_xs",  InkSb1IQ2_XS)
INK_MOE_GU_SB1("iq2_s",   InkSb1IQ2_S)
INK_MOE_GU_SB1("iq3_xxs", InkSb1IQ3_XXS)
#undef INK_MOE_GU_SB1

// Bucket 0 (nr == 1): zero-spill Q2_0 down projection.
// Grid: [(n_out + 15) / 16, max_n1, 1], threads: [32, 1, 1].
[[max_total_threads_per_threadgroup(32)]]
kernel void ink_moe_down_sb1_q2_0(
    const device uchar *w [[buffer(0)]],
    const device float *mid [[buffer(1)]],
    const device uint *tiles [[buffer(2)]],
    const device uint *entries [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant InkMoeDnR1Params &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= tiles[0]) return;
    const uint eid   = tiles[2u + 3u * tg.y];
    const uint ebase = tiles[2u + 3u * tg.y + 1u];
    const uint e0    = entries[ebase];

    const uint qw = lane >> 3, ql = lane & 7u;
    const uint first = (tg.x * 4u + qw) * 4u;
    if (first >= p.n_out) return;

    if (eid >= p.n_experts) {
        if (ql < 4u && first + ql < p.n_out) out[ulong(e0) * p.n_out + first + ql] = 0.0f;
        return;
    }

    const uint nc = p.n_in >> 4;
    const device uchar *wb = w + ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes) + ulong(first) * p.row_bytes;
    const device float *x_cur = mid + ulong(e0) * p.n_in;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = ql; c < nc; c += 8u) {
        const device float4 *x4 = (const device float4 *)(x_cur + 16u * c);
        const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        const float2 a02(x0.x, x2.x), a13(x1.x, x3.x);
        const float2 b02(x0.y, x2.y), b13(x1.y, x3.y);
        const float2 c02(x0.z, x2.z), c13(x1.z, x3.z);
        const float2 d02(x0.w, x2.w), d13(x1.w, x3.w);
        const float sumx25 = 2.5f * dot((x0 + x1) + (x2 + x3), float4(1.0f));
        const ulong boff = ulong(c >> 2) * 18UL;
        const uint qoff = 2u + 4u * (c & 3u);
        #pragma clang loop unroll(full)
        for (uint f = 0; f < 4u; ++f) {
            const device uchar *blk = wb + ulong(first + f < p.n_out ? f : 0u) * p.row_bytes + boff;
            const uint q = ink_u32(blk + qoff);
            acc[f] += (2.0f * ink_half(blk)) * ink_q2_0_dot16_magic(q, a02, a13, b02, b13, c02, c13, d02, d13, sumx25);
        }
    }
    #pragma clang loop unroll(full)
    for (uint f = 0; f < 4u; ++f) acc[f] = ink_qsum8_xor(acc[f]);
    if (ql < 4u && first + ql < p.n_out) {
        const float outv = (ql == 0u) ? acc[0] : (ql == 1u) ? acc[1] : (ql == 2u) ? acc[2] : acc[3];
        out[ulong(e0) * p.n_out + first + ql] = outv;
    }
}

// Bucket 0 (nr == 1): zero-spill IQ4_NL down projection.
// Grid: [(n_out + 15) / 16, max_n1, 1], threads: [64, 1, 1].
[[max_total_threads_per_threadgroup(64)]]
kernel void ink_moe_down_sb1_iq4_nl(
    const device uchar *w [[buffer(0)]],
    const device float *mid [[buffer(1)]],
    const device uint *tiles [[buffer(2)]],
    const device uint *entries [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant InkMoeDnR1Params &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= tiles[0]) return;
    threadgroup float ktab[16];
    if (sg == 0u && lane < 16u) ktab[lane] = q4_kvalues_iq4nl[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint eid   = tiles[2u + 3u * tg.y];
    const uint ebase = tiles[2u + 3u * tg.y + 1u];
    const uint e0    = entries[ebase];

    const uint hw = lane >> 4, hl = lane & 15u;
    const uint first = (tg.x * 4u + sg * 2u + hw) * 4u;
    if (first >= p.n_out) return;

    if (eid >= p.n_experts) {
        if (hl < 4u && first + hl < p.n_out) out[ulong(e0) * p.n_out + first + hl] = 0.0f;
        return;
    }

    const device uchar *wb = w + ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes) + ulong(first) * p.row_bytes;
    const uint nb = p.n_in >> 5;
    const uint ib_loc = hl >> 2, l = hl & 3u;
    const uint qoff = 2u + 8u * (l & 1u);
    const uint shift = 4u * (l >> 1);
    const device float *x_cur = mid + ulong(e0) * p.n_in;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint ib = ib_loc; ib < nb; ib += 4u) {
        const uint k = (ib << 5) + (l << 3);
        const float4 x0 = float4(*(const device packed_float4 *)(x_cur + k));
        const float4 x1 = float4(*(const device packed_float4 *)(x_cur + k + 4));
        const ulong boff = ulong(ib) * 18UL;
        #pragma clang loop unroll(full)
        for (uint f = 0; f < 4u; ++f) {
            const device uchar *blk = wb + ulong(first + f < p.n_out ? f : 0u) * p.row_bytes + boff;
            const uchar4 c0 = as_type<uchar4>((ink_u32(blk + qoff) >> shift) & 0x0F0F0F0Fu);
            const uchar4 c1 = as_type<uchar4>((ink_u32(blk + qoff + 4) >> shift) & 0x0F0F0F0Fu);
            const float4 wv0(ktab[c0.x], ktab[c0.y], ktab[c0.z], ktab[c0.w]);
            const float4 wv1(ktab[c1.x], ktab[c1.y], ktab[c1.z], ktab[c1.w]);
            acc[f] += ink_half(blk) * (dot(wv0, x0) + dot(wv1, x1));
        }
    }
    #pragma clang loop unroll(full)
    for (uint f = 0; f < 4u; ++f) acc[f] = ink_hsum16_xor(acc[f]);
    if (hl < 4u && first + hl < p.n_out) {
        const float outv = (hl == 0u) ? acc[0] : (hl == 1u) ? acc[1] : (hl == 2u) ? acc[2] : acc[3];
        out[ulong(e0) * p.n_out + first + hl] = outv;
    }
}

// Bucket 1 (nr = 2..8): MMA-8 fused gate_up + SiTU (8 rows x 32 cols x K=32, 4 SGs = 128 threads).
// Every SG is 100% active on its 8x8 output tile; xs[8][36] and xa registers are reused for both gate and up,
// with dual ws_g/ws_u buffers so each K=32 step needs only 2 barriers.
// Grid: [(n_ff + 31) / 32, max_n2, 1], threads: [128, 1, 1].
constant uint INK_SB8_R = 8;
constant uint INK_SB8_O = 32;
constant uint INK_SB8_K = 32;
constant uint INK_SB8_KS = 36;
constant uint INK_SB8_THREADS = 128;

template <typename Q>
[[max_total_threads_per_threadgroup(INK_SB8_THREADS)]]
kernel void ink_moe_gu_sb8(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *tiles [[buffer(2)]],
    const device uint *entries [[buffer(3)]],
    device float *mid [[buffer(4)]],
    constant InkMoeGuR1Params &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tg.y >= tiles[1]) return;

    threadgroup union {
        struct {
            float xs[INK_SB8_R * INK_SB8_KS];
            float ws_g[INK_SB8_O * INK_SB8_KS];
            float ws_u[INK_SB8_O * INK_SB8_KS];
        } k;
        struct {
            float g[INK_SB8_R * INK_SB8_O];
            float u[INK_SB8_R * INK_SB8_O];
        } out;
    } smem;
    threadgroup uchar lut[Q::LUT_BYTES];
    threadgroup uint ent[INK_SB8_R];

    const uint tidx  = tiles[0] + tg.y;
    const uint eid   = tiles[2u + 3u * tidx];
    const uint ebase = tiles[2u + 3u * tidx + 1u];
    const uint nr    = min(tiles[2u + 3u * tidx + 2u], INK_SB8_R);
    if (tid < nr) ent[tid] = entries[ebase + tid];
    Q::load_lut(lut, tid, INK_SB8_THREADS);
    if (Q::LUT_BYTES <= 16) threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint o0 = tg.x * INK_SB8_O;
    const uint wo = tid >> 2, part = tid & 3u;
    const bool w_ok = (o0 + wo < p.n_ff) && (eid < p.n_experts);
    const ulong exp_base = (eid < p.n_experts) ? ulong(eid) * ulong(2u * p.n_ff) * ulong(p.row_bytes) : 0UL;
    const ulong up_delta = ulong(p.n_ff) * ulong(p.row_bytes);
    const device uchar *wg_row = w + exp_base + ulong(w_ok ? (o0 + wo) : 0u) * p.row_bytes;
    const device uchar *wu_row = wg_row + up_delta;

    const uint so = 8u * sg;
    const bool sg_active = (o0 + so < p.n_ff);
    const uint xr = tid >> 3, xc = (tid & 7u) * 4u;
    const uint src_row = (tid < 64u && xr < nr) ? (ent[xr] / p.n_used) : 0u;

    simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n_in; k += INK_SB8_K) {
        if (tid < 64u) {
            const float4 xv = (xr < nr)
                ? float4(*(const device packed_float4 *)(x + ulong(src_row) * p.n_in + k + xc))
                : float4(0.0f);
            *(threadgroup float4 *)(smem.k.xs + xr * INK_SB8_KS + xc) = xv;
        }
        float4 g0 = float4(0.0f), g1 = float4(0.0f);
        float4 u0 = float4(0.0f), u1 = float4(0.0f);
        if (w_ok) {
            Q::decode8(wg_row, k, part, lut, g0, g1);
            Q::decode8(wu_row, k, part, lut, u0, u1);
        }
        ink_store8_ws_row(smem.k.ws_g + wo * INK_SB8_KS, part, g0, g1);
        ink_store8_ws_row(smem.k.ws_u + wo * INK_SB8_KS, part, u0, u1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < INK_SB8_K; kk += 8u) {
                simdgroup_float8x8 xa, wg_m, wu_m;
                simdgroup_load(xa, smem.k.xs + kk, INK_SB8_KS);
                simdgroup_load(wg_m, smem.k.ws_g + so * INK_SB8_KS + kk, INK_SB8_KS, ulong2(0, 0), true);
                simdgroup_load(wu_m, smem.k.ws_u + so * INK_SB8_KS + kk, INK_SB8_KS, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_g, xa, wg_m, acc_g);
                simdgroup_multiply_accumulate(acc_u, xa, wu_m, acc_u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        simdgroup_store(acc_g, smem.out.g + so, INK_SB8_O);
        simdgroup_store(acc_u, smem.out.u + so, INK_SB8_O);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < INK_SB8_R * INK_SB8_O; e += INK_SB8_THREADS) {
        const uint r = e >> 5, c = e & 31u;
        if (r < nr && o0 + c < p.n_ff) {
            mid[ulong(ent[r]) * p.n_ff + o0 + c] = ink_situ_scalar(smem.out.g[e], smem.out.u[e], p.beta, p.lin_beta);
        }
    }
}

#define INK_MOE_GU_SB8(NAME, Q) \
    template [[host_name("ink_moe_gu_sb8_" NAME)]] kernel void ink_moe_gu_sb8<Q>( \
        const device uchar *, const device float *, const device uint *, const device uint *, device float *, \
        constant InkMoeGuR1Params &, uint2, uint, uint);
INK_MOE_GU_SB8("iq1_s",   Q4IQ1_S)
INK_MOE_GU_SB8("iq1_m",   Q4IQ1_M)
INK_MOE_GU_SB8("iq2_xxs", Q4IQ2_XXS)
INK_MOE_GU_SB8("iq2_xs",  Q4IQ2_XS)
INK_MOE_GU_SB8("iq2_s",   Q4IQ2_S)
INK_MOE_GU_SB8("iq3_xxs", InkIQ3_XXS)
#undef INK_MOE_GU_SB8

// Bucket 1 (nr = 2..8): MMA-8 down projection (8 rows x 64 cols x K=32, 8 SGs = 256 threads).
// All 8 SGs are 100% active on 8x8 output tiles; mid[8][36] is loaded once per 64 output rows.
// Grid: [(n_out + 63) / 64, max_n2, 1], threads: [256, 1, 1].
constant uint INK_DN8_O = 64;
constant uint INK_DN8_THREADS = 256;

template <typename Q>
[[max_total_threads_per_threadgroup(INK_DN8_THREADS)]]
kernel void ink_moe_down_sb8(
    const device uchar *w [[buffer(0)]],
    const device float *mid [[buffer(1)]],
    const device uint *tiles [[buffer(2)]],
    const device uint *entries [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant InkMoeDnR1Params &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tg.y >= tiles[1]) return;

    threadgroup union {
        struct {
            float xs[INK_SB8_R * INK_SB8_KS];
            float ws[INK_DN8_O * INK_SB8_KS];
        } k;
        float out[INK_SB8_R * INK_DN8_O];
    } smem;
    threadgroup uchar lut[Q::LUT_BYTES];
    threadgroup uint ent[INK_SB8_R];

    const uint tidx  = tiles[0] + tg.y;
    const uint eid   = tiles[2u + 3u * tidx];
    const uint ebase = tiles[2u + 3u * tidx + 1u];
    const uint nr    = min(tiles[2u + 3u * tidx + 2u], INK_SB8_R);
    if (tid < nr) ent[tid] = entries[ebase + tid];
    Q::load_lut(lut, tid, INK_DN8_THREADS);
    if (Q::LUT_BYTES <= 16) threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint o0 = tg.x * INK_DN8_O;
    const uint wo = tid >> 2, part = tid & 3u;
    const bool w_ok = (o0 + wo < p.n_out) && (eid < p.n_experts);
    const ulong exp_base = (eid < p.n_experts) ? ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes) : 0UL;
    const device uchar *wrow = w + exp_base + ulong(w_ok ? (o0 + wo) : 0u) * p.row_bytes;

    const uint so = 8u * sg;
    const bool sg_active = (o0 + so < p.n_out);
    const uint xr = tid >> 3, xc = (tid & 7u) * 4u;
    const uint src_ent = (tid < 64u && xr < nr) ? ent[xr] : 0u;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n_in; k += INK_SB8_K) {
        if (tid < 64u) {
            const float4 xv = (xr < nr)
                ? float4(*(const device packed_float4 *)(mid + ulong(src_ent) * p.n_in + k + xc))
                : float4(0.0f);
            *(threadgroup float4 *)(smem.k.xs + xr * INK_SB8_KS + xc) = xv;
        }
        float4 wv0 = float4(0.0f), wv1 = float4(0.0f);
        if (w_ok) Q::decode8(wrow, k, part, lut, wv0, wv1);
        ink_store8_ws_row(smem.k.ws + wo * INK_SB8_KS, part, wv0, wv1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < INK_SB8_K; kk += 8u) {
                simdgroup_float8x8 xa, wb;
                simdgroup_load(xa, smem.k.xs + kk, INK_SB8_KS);
                simdgroup_load(wb, smem.k.ws + so * INK_SB8_KS + kk, INK_SB8_KS, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, xa, wb, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        simdgroup_store(acc, smem.out + so, INK_DN8_O);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < INK_SB8_R * INK_DN8_O; e += INK_DN8_THREADS) {
        const uint r = e >> 6, c = e & 63u;
        if (r < nr && o0 + c < p.n_out) {
            out[ulong(ent[r]) * p.n_out + o0 + c] = smem.out[e];
        }
    }
}

#define INK_MOE_DN_SB8(NAME, Q) \
    template [[host_name("ink_moe_down_sb8_" NAME)]] kernel void ink_moe_down_sb8<Q>( \
        const device uchar *, const device float *, const device uint *, const device uint *, device float *, \
        constant InkMoeDnR1Params &, uint2, uint, uint);
INK_MOE_DN_SB8("q2_0",   InkQ2_0)
INK_MOE_DN_SB8("iq4_nl", InkIQ4_NL)
#undef INK_MOE_DN_SB8
