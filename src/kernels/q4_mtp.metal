// Qwen4 small-batch (rows = 2..5) GEMV, grouped MoE, and MTP kernels.
// Quantization block layouts ported from llama.cpp (MIT): llama.cpp/ggml-common.h, mul_mv.metal.
// MTP preparation and head formulas ported from llama.cpp (MIT): llama.cpp/src/models/qwen4exp.cpp.

// ---------- Small-batch (rows = 2..5) dense matmuls: read & unpack every weight once ----------

// Helper: dot one unpacked float4 weight vector against Q4_NR rows without spilling registers.
template <uint Q4_NR>
static inline void q4_sb_dot4(float4 w, const device float *x, uint n_in, uint k, thread float *s) {
    s[0] += dot(w, float4(*(const device packed_float4 *)(x + k)));
    if (Q4_NR > 1) s[1] += dot(w, float4(*(const device packed_float4 *)(x + ulong(n_in) + k)));
    if (Q4_NR > 2) s[2] += dot(w, float4(*(const device packed_float4 *)(x + 2UL * n_in + k)));
    if (Q4_NR > 3) s[3] += dot(w, float4(*(const device packed_float4 *)(x + 3UL * n_in + k)));
    if (Q4_NR > 4) s[4] += dot(w, float4(*(const device packed_float4 *)(x + 4UL * n_in + k)));
    if (Q4_NR > 5) s[5] += dot(w, float4(*(const device packed_float4 *)(x + 5UL * n_in + k)));
    if (Q4_NR > 6) s[6] += dot(w, float4(*(const device packed_float4 *)(x + 6UL * n_in + k)));
    if (Q4_NR > 7) s[7] += dot(w, float4(*(const device packed_float4 *)(x + 7UL * n_in + k)));
}

// Helper: dot one unpacked float4 weight vector against Q4_NR rows staged in threadgroup memory.
template <uint Q4_NR>
static inline void q4_sb_dot4_tg(float4 w, const threadgroup float *xs, uint k, thread float *s) {
    s[0] += dot(w, *(const threadgroup float4 *)(xs + k));
    if (Q4_NR > 1) s[1] += dot(w, *(const threadgroup float4 *)(xs + 512 + k));
    if (Q4_NR > 2) s[2] += dot(w, *(const threadgroup float4 *)(xs + 1024 + k));
    if (Q4_NR > 3) s[3] += dot(w, *(const threadgroup float4 *)(xs + 1536 + k));
    if (Q4_NR > 4) s[4] += dot(w, *(const threadgroup float4 *)(xs + 2048 + k));
}

// Q4_K small-batch GEMV for NR = 2, 3: 0 barriers, 0 TG SRAM, 0 spills, 32-lane coalesced super-block read.
// NSG=4, NR0=4 (16 rows/TG, grid=(n_out+15)/16, threads=128).
template <uint Q4_NR>
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_mm_sb_q4_K(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)tid;
    const uint first = (tg * 4 + sg) * 4;
    if (first >= p.n_out) return;
    const uint nb = p.n_in >> 8;
    const uint sub_pair = lane >> 3;
    const uint iq = sub_pair & 1u;
    const uint hi_half = sub_pair >> 1;
    const uint ir = lane & 7u;
    const uint q_off = 16u + sub_pair * 32u + ir * 4u;
    const uint k_lo_off = sub_pair * 64u + ir * 4u;
    const uint k_hi_off = k_lo_off + 32u;

    const device uchar *wr0 = w + ulong(first) * p.row_bytes;
    const device uchar *wr1 = (first + 1 < p.n_out) ? (wr0 + p.row_bytes) : wr0;
    const device uchar *wr2 = (first + 2 < p.n_out) ? (wr0 + 2UL * p.row_bytes) : wr0;
    const device uchar *wr3 = (first + 3 < p.n_out) ? (wr0 + 3UL * p.row_bytes) : wr0;

    float s0[Q4_NR], s1[Q4_NR], s2[Q4_NR], s3[Q4_NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) { s0[r] = 0.0f; s1[r] = 0.0f; s2[r] = 0.0f; s3[r] = 0.0f; }

    for (uint ib = 0; ib < nb; ib++) {
        const uint k_lo = ib * 256u + k_lo_off;
        const uint k_hi = ib * 256u + k_hi_off;
        float4 xl[Q4_NR], xh[Q4_NR];
        float sl[Q4_NR], sh[Q4_NR];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < Q4_NR; r++) {
            const device float *xr = x + ulong(r) * p.n_in;
            xl[r] = float4(*(const device packed_float4 *)(xr + k_lo));
            xh[r] = float4(*(const device packed_float4 *)(xr + k_hi));
            sl[r] = dot(xl[r], float4(1.0f));
            sh[r] = dot(xh[r], float4(1.0f));
        }

        const ulong boff = ulong(ib) * 144UL;
        #pragma clang loop unroll(full)
        for (uint f = 0; f < 4; f++) {
            const device uchar *blk = ((f == 0) ? wr0 : (f == 1) ? wr1 : (f == 2) ? wr2 : wr3) + boff;
            const half2 d2 = half2(*(const device packed_half2 *)blk);
            const float d = float(d2.x), dm = float(d2.y);
            const device ushort *sc = (const device ushort *)(blk + 4) + iq;
            const ushort sc0 = sc[0], sc2 = sc[2], sc4 = sc[4];
            const ushort sv = hi_half ? ((sc4 & 0x0f0fu) | ((sc0 & 0xc0c0u) >> 2)) : (sc0 & 0x3f3fu);
            const ushort mv = hi_half ? (((sc4 >> 4) & 0x0f0fu) | ((sc2 & 0xc0c0u) >> 2)) : (sc2 & 0x3f3fu);
            const float ds0 = d * float(sv & 0xFFu), ms0 = dm * float(mv & 0xFFu);
            const float ds1 = d * float(sv >> 8),    ms1 = dm * float(mv >> 8);
            const uint qb = q4_u32(blk + q_off);
            const float4 wl = float4(as_type<uchar4>(qb & 0x0F0F0F0Fu));
            const float4 wh = float4(as_type<uchar4>((qb >> 4) & 0x0F0F0F0Fu));
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) {
                const float v = (ds0 * dot(wl, xl[r]) - ms0 * sl[r]) + (ds1 * dot(wh, xh[r]) - ms1 * sh[r]);
                if (f == 0)      s0[r] += v;
                else if (f == 1) s1[r] += v;
                else if (f == 2) s2[r] += v;
                else             s3[r] += v;
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) {
        const float r0 = simd_sum(s0[r]);
        const float r1 = simd_sum(s1[r]);
        const float r2 = simd_sum(s2[r]);
        const float r3 = simd_sum(s3[r]);
        if (lane == 0u) {
            device float *yr = y + ulong(r) * p.n_out + first;
            yr[0] = r0;
            if (first + 1 < p.n_out) yr[1] = r1;
            if (first + 2 < p.n_out) yr[2] = r2;
            if (first + 3 < p.n_out) yr[3] = r3;
        }
    }
}

// Q4_K small-batch GEMM for NR = 4..8: 2-simdgroup split-K (64 threads/TG, zero inner TG barriers)
// simdgroup_float8x8 tile O=8, R=8 (padded), K=32. Grid: [(n_out+7)/8, 1, 1].
// Uses 4.5 KB smem, 57-64 regs, 0 spills, 4x SGs on n_out=2048/512 vs O=16 NSG=1.
template <uint Q4_NR>
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_mm_sb_mma_q4_K(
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

    threadgroup float *xs = smem.k[sg].xs;
    threadgroup float *ws = smem.k[sg].ws;

    const uint o0 = tg * 8u;
    const uint wo = lane >> 2;           // 0..7
    const uint part = lane & 3u;
    const bool ok = (o0 + wo) < p.n_out;
    const device uchar *wrow = w + ulong(ok ? (o0 + wo) : 0u) * p.row_bytes;

    const uint xr0 = lane >> 3;          // 0..3
    const uint xc = (lane & 7u) * 4u;    // 0, 4, ..., 28
    const device float *xrow0 = x + ulong(xr0) * p.n_in + xc;

    *(threadgroup float4 *)(xs + (xr0 + 4u) * 36u + xc) = float4(0.0f);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint nb = p.n_in >> 8;
    for (uint ib = sg; ib < nb; ib += 2u) {
        const device uchar *b = wrow + ulong(ib) * 144UL;

        float d = 0.0f, dm = 0.0f;
        ushort a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0;
        if (ok) {
            const half2 h2 = half2(*(const device packed_half2 *)b);
            d = float(h2.x); dm = float(h2.y);
            const device ushort *a = (const device ushort *)(b + 4);
            a0 = a[0]; a1 = a[1]; a2 = a[2]; a3 = a[3]; a4 = a[4]; a5 = a[5];
        }

        #pragma clang loop unroll(full)
        for (uint sp = 0; sp < 4u; sp++) {
            const uint iq = sp & 1u;
            const uint hi_half = sp >> 1;
            const ushort s0 = iq ? a1 : a0, s2 = iq ? a3 : a2, s4 = iq ? a5 : a4;
            const ushort sv = hi_half ? ((s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) : (s0 & 0x3f3fu);
            const ushort mv = hi_half ? (((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) : (s2 & 0x3f3fu);
            const uint2 qv = ok ? uint2(*(const device packed_uint2 *)(b + 16u + sp * 32u + part * 8u)) : uint2(0u);
            const uint k0 = ib * 256u + sp * 64u;

            *(threadgroup float4 *)(xs + xr0 * 36u + xc) = float4(*(const device packed_float4 *)(xrow0 + k0));
            if (Q4_NR > 4u && (xr0 + 4u) < Q4_NR) {
                *(threadgroup float4 *)(xs + (xr0 + 4u) * 36u + xc) =
                    float4(*(const device packed_float4 *)(x + ulong(xr0 + 4u) * p.n_in + k0 + xc));
            }
            {
                const float ds = d * float(sv & 0xFFu), ms = dm * float(mv & 0xFFu);
                threadgroup float4 *wd = (threadgroup float4 *)(ws + wo * 36u + part * 8u);
                wd[0] = ok ? (float4(as_type<uchar4>(qv.x & 0x0F0F0F0Fu)) * ds - ms) : float4(0.0f);
                wd[1] = ok ? (float4(as_type<uchar4>(qv.y & 0x0F0F0F0Fu)) * ds - ms) : float4(0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_float8x8 xa, wb;
                simdgroup_load(xa, xs + kk, 36u);
                simdgroup_load(wb, ws + kk, 36u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, xa, wb, acc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            *(threadgroup float4 *)(xs + xr0 * 36u + xc) = float4(*(const device packed_float4 *)(xrow0 + k0 + 32u));
            if (Q4_NR > 4u && (xr0 + 4u) < Q4_NR) {
                *(threadgroup float4 *)(xs + (xr0 + 4u) * 36u + xc) =
                    float4(*(const device packed_float4 *)(x + ulong(xr0 + 4u) * p.n_in + k0 + 32u + xc));
            }
            {
                const float ds = d * float(sv >> 8), ms = dm * float(mv >> 8);
                threadgroup float4 *wd = (threadgroup float4 *)(ws + wo * 36u + part * 8u);
                wd[0] = ok ? (float4(as_type<uchar4>((qv.x >> 4) & 0x0F0F0F0Fu)) * ds - ms) : float4(0.0f);
                wd[1] = ok ? (float4(as_type<uchar4>((qv.y >> 4) & 0x0F0F0F0Fu)) * ds - ms) : float4(0.0f);
            }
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
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, smem.out[sg], 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < Q4_NR * 8u) {
        const uint r = tid >> 3;
        const uint c = tid & 7u;
        if (o0 + c < p.n_out) {
            y[ulong(r) * p.n_out + o0 + c] = smem.out[0][tid] + smem.out[1][tid];
        }
    }
}

// Q8_0 small-batch K-split GEMV (NSG=4, 1 row/TG, grid=n_out, threads=128).
template <uint Q4_NR>
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_mm_sb_q8_0(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg;
    if (row >= p.n_out) return;
    const uint nb = p.n_in >> 5;
    const uint ix = lane >> 2;
    const uint il = lane & 3u;
    const device uchar *wrow = w + ulong(row) * p.row_bytes;

    float s[Q4_NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) s[r] = 0.0f;

    for (uint ib = sg * 8 + ix; ib < nb; ib += 32) {
        const uint k = (ib << 5) + (il << 3);
        const device uchar *blk = wrow + ulong(ib) * 34;
        const float d = q4_half(blk);
        const ushort4 q0 = ushort4(*(const device packed_ushort4 *)(blk + 2 + 8 * il));
        q4_sb_dot4<Q4_NR>(float4(as_type<char4>(q0.xy)) * d, x, p.n_in, k, s);
        q4_sb_dot4<Q4_NR>(float4(as_type<char4>(q0.zw)) * d, x, p.n_in, k + 4, s);
    }
    threadgroup float sh[Q4_NR][4];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) {
        const float rs = simd_sum(s[r]);
        if (lane == 0u) sh[r][sg] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < Q4_NR) {
        y[ulong(lane) * p.n_out + row] = sh[lane][0] + sh[lane][1] + sh[lane][2] + sh[lane][3];
    }
}

// Fused Q8_0 small-batch K-split + HC /hc + SiLU split (NSG=4, 1 row/TG, grid=n_out, threads=128).
template <uint Q4_NR>
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_mm_sb_q8_0_hc_low(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *lo [[buffer(2)]],
    device float *inject [[buffer(3)]],
    constant Q4HcDownParams &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint col = tg;
    if (col >= p.n_out) return;
    const uint nb = p.n_in >> 5;
    const uint ix = lane >> 2;
    const uint il = lane & 3u;
    const device uchar *wrow = w + ulong(col) * p.row_bytes;

    float s[Q4_NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) s[r] = 0.0f;

    for (uint ib = sg * 8 + ix; ib < nb; ib += 32) {
        const uint k = (ib << 5) + (il << 3);
        const device uchar *blk = wrow + ulong(ib) * 34;
        const float d = q4_half(blk);
        const ushort4 q0 = ushort4(*(const device packed_ushort4 *)(blk + 2 + 8 * il));
        q4_sb_dot4<Q4_NR>(float4(as_type<char4>(q0.xy)) * d, x, p.n_in, k, s);
        q4_sb_dot4<Q4_NR>(float4(as_type<char4>(q0.zw)) * d, x, p.n_in, k + 4, s);
    }
    threadgroup float sh[Q4_NR][4];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) {
        const float rs = simd_sum(s[r]);
        if (lane == 0u) sh[r][sg] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < Q4_NR) {
        const float v = (sh[lane][0] + sh[lane][1] + sh[lane][2] + sh[lane][3]) / float(p.hc);
        if (col < p.low_rank) {
            lo[ulong(lane) * p.low_rank + col] = v / (1.0f + exp(-v));
        } else if (col - p.low_rank < p.n_inject) {
            inject[ulong(lane) * p.n_inject + (col - p.low_rank)] = v;
        }
    }
}

// Fused Q4_K small-batch HC up + stream sigmoid-gated mean (n_in==256, hc==4, 2 cols x 4 streams = 8 weight rows/TG).
// Grid: [(n_embd+1)/2, 1, 1], threads: [64, 1, 1] (2 simdgroups split K=256 into 128+128 via simdgroup_float8x8).
template <uint Q4_NR>
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_mm_sb_q4_K_hc_mix(
    const device uchar *w [[buffer(0)]],
    const device float *hc_lo [[buffer(1)]],
    const device float *xn [[buffer(2)]],
    device float *mixed [[buffer(3)]],
    constant Q4HcUpMixParams &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup struct {
        float xs[8 * 36];
        float ws[8 * 36];
    } smem_k[2];
    threadgroup float smem_out[2][64];

    threadgroup float *xs = smem_k[sg].xs;
    threadgroup float *ws = smem_k[sg].ws;

    const uint wo = lane >> 2;          // 0..7: dl = wo >> 2 (0..1), s = wo & 3 (0..3)
    const uint part = lane & 3u;
    const uint dl_w = wo >> 2;
    const uint s_w = wo & 3u;
    const uint d0_w = tg * 2u + dl_w;
    const bool ok = d0_w < p.n_embd;
    const device uchar *blk = w + (ok ? (ulong(s_w) * p.n_embd + d0_w) : 0UL) * p.row_bytes;

    const uint xr = lane >> 3;          // 0..3
    const uint xc = (lane & 7u) * 4u;   // 0, 4, ..., 28

    // Zero unused rows in xs (rows Q4_NR..7).
    *(threadgroup float4 *)(xs + (xr + 4u) * 36u + xc) = float4(0.0f);
    if (Q4_NR < 4u && xr >= Q4_NR) {
        *(threadgroup float4 *)(xs + xr * 36u + xc) = float4(0.0f);
    }

    float d = 0.0f, dm = 0.0f;
    ushort a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0;
    if (ok) {
        const half2 h2 = half2(*(const device packed_half2 *)blk);
        d = float(h2.x); dm = float(h2.y);
        const device ushort *a = (const device ushort *)(blk + 4);
        a0 = a[0]; a1 = a[1]; a2 = a[2]; a3 = a[3]; a4 = a[4]; a5 = a[5];
    }

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sp_base = sg * 2u;

    #pragma clang loop unroll(full)
    for (uint sub = 0; sub < 2u; sub++) {
        const uint sp = sp_base + sub;
        const ushort s0 = sub ? a1 : a0;
        const ushort s2 = sub ? a3 : a2;
        const ushort s4 = sub ? a5 : a4;
        const ushort sv = sg ? ((s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) : (s0 & 0x3f3fu);
        const ushort mv = sg ? (((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) : (s2 & 0x3f3fu);
        const uint2 qv = ok ? uint2(*(const device packed_uint2 *)(blk + 16u + sp * 32u + part * 8u)) : uint2(0u);
        const uint k0 = sp * 64u;

        // First 32 elements (low nibbles)
        if (Q4_NR >= 4u || xr < Q4_NR) {
            *(threadgroup float4 *)(xs + xr * 36u + xc) = float4(*(const device packed_float4 *)(hc_lo + ulong(xr) * p.n_in + k0 + xc));
        }
        if (Q4_NR > 4u && (xr + 4u) < Q4_NR) {
            *(threadgroup float4 *)(xs + (xr + 4u) * 36u + xc) =
                float4(*(const device packed_float4 *)(hc_lo + ulong(xr + 4u) * p.n_in + k0 + xc));
        }
        {
            const float ds = d * float(sv & 0xFFu), ms = dm * float(mv & 0xFFu);
            threadgroup float4 *wd = (threadgroup float4 *)(ws + wo * 36u + part * 8u);
            wd[0] = ok ? (float4(as_type<uchar4>(qv.x & 0x0F0F0F0Fu)) * ds - ms) : float4(0.0f);
            wd[1] = ok ? (float4(as_type<uchar4>(qv.y & 0x0F0F0F0Fu)) * ds - ms) : float4(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 xa, wb;
            simdgroup_load(xa, xs + kk, 36u);
            simdgroup_load(wb, ws + kk, 36u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, xa, wb, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Second 32 elements (high nibbles)
        if (Q4_NR >= 4u || xr < Q4_NR) {
            *(threadgroup float4 *)(xs + xr * 36u + xc) = float4(*(const device packed_float4 *)(hc_lo + ulong(xr) * p.n_in + k0 + 32u + xc));
        }
        if (Q4_NR > 4u && (xr + 4u) < Q4_NR) {
            *(threadgroup float4 *)(xs + (xr + 4u) * 36u + xc) =
                float4(*(const device packed_float4 *)(hc_lo + ulong(xr + 4u) * p.n_in + k0 + 32u + xc));
        }
        {
            const float ds = d * float(sv >> 8), ms = dm * float(mv >> 8);
            threadgroup float4 *wd = (threadgroup float4 *)(ws + wo * 36u + part * 8u);
            wd[0] = ok ? (float4(as_type<uchar4>((qv.x >> 4) & 0x0F0F0F0Fu)) * ds - ms) : float4(0.0f);
            wd[1] = ok ? (float4(as_type<uchar4>((qv.y >> 4) & 0x0F0F0F0Fu)) * ds - ms) : float4(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 xa, wb;
            simdgroup_load(xa, xs + kk, 36u);
            simdgroup_load(wb, ws + kk, 36u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, xa, wb, acc);
        }
        if (sub == 0u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, smem_out[sg], 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = sg * 32u + lane;
    if (tid < Q4_NR * 2u) {
        const uint r = tid >> 1;
        const uint dl = tid & 1u;
        const uint d0 = tg * 2u + dl;
        if (d0 < p.n_embd) {
            const ulong base_x = ulong(r) * ulong(p.hc) * p.n_embd + d0;
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint s = 0; s < 4u; s++) {
                const uint idx = r * 8u + dl * 4u + s;
                const float g = smem_out[0][idx] + smem_out[1][idx];
                sum += xn[base_x + ulong(s) * p.n_embd] * (1.0f / (1.0f + exp(-g)));
            }
            mixed[ulong(r) * p.n_embd + d0] = sum * 0.25f;
        }
    }
}

// Q5_K small-batch GEMV for NR = 2, 3: 0 barriers, 0 TG SRAM, 0 spills, 32-lane coalesced super-block read.
// NSG=4, NR0=4 (16 rows/TG, grid=(n_out+15)/16, threads=128).
template <uint Q4_NR>
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_mm_sb_q5_K(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)tid;
    const uint first = (tg * 4 + sg) * 4;
    if (first >= p.n_out) return;
    const uint nb = p.n_in >> 8;
    const uint sub_pair = lane >> 3;
    const uint iq = sub_pair & 1u;
    const uint hi_half = sub_pair >> 1;
    const uint ir = lane & 7u;
    const uint q_off = 48u + sub_pair * 32u + ir * 4u;
    const uint qh_off = 16u + ir * 4u;
    const uint qh_sh0 = sub_pair * 2u;
    const uint qh_sh1 = qh_sh0 + 1u;
    const uint k_lo_off = sub_pair * 64u + ir * 4u;
    const uint k_hi_off = k_lo_off + 32u;

    const device uchar *wr0 = w + ulong(first) * p.row_bytes;
    const device uchar *wr1 = (first + 1 < p.n_out) ? (wr0 + p.row_bytes) : wr0;
    const device uchar *wr2 = (first + 2 < p.n_out) ? (wr0 + 2UL * p.row_bytes) : wr0;
    const device uchar *wr3 = (first + 3 < p.n_out) ? (wr0 + 3UL * p.row_bytes) : wr0;

    float s0[Q4_NR], s1[Q4_NR], s2[Q4_NR], s3[Q4_NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) { s0[r] = 0.0f; s1[r] = 0.0f; s2[r] = 0.0f; s3[r] = 0.0f; }

    for (uint ib = 0; ib < nb; ib++) {
        const uint k_lo = ib * 256u + k_lo_off;
        const uint k_hi = ib * 256u + k_hi_off;
        float4 xl[Q4_NR], xh[Q4_NR];
        float sl[Q4_NR], sh[Q4_NR];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < Q4_NR; r++) {
            const device float *xr = x + ulong(r) * p.n_in;
            xl[r] = float4(*(const device packed_float4 *)(xr + k_lo));
            xh[r] = float4(*(const device packed_float4 *)(xr + k_hi));
            sl[r] = dot(xl[r], float4(1.0f));
            sh[r] = dot(xh[r], float4(1.0f));
        }

        const ulong boff = ulong(ib) * 176UL;
        #pragma clang loop unroll(full)
        for (uint f = 0; f < 4; f++) {
            const device uchar *blk = ((f == 0) ? wr0 : (f == 1) ? wr1 : (f == 2) ? wr2 : wr3) + boff;
            const half2 d2 = half2(*(const device packed_half2 *)blk);
            const float d = float(d2.x), dm = float(d2.y);
            const device ushort *a = (const device ushort *)(blk + 4) + iq;
            const ushort a0 = a[0], a2 = a[2], a4 = a[4];
            const ushort sv = hi_half ? ((a4 & 0x0f0fu) | ((a0 & 0xc0c0u) >> 2)) : (a0 & 0x3f3fu);
            const ushort mv = hi_half ? (((a4 >> 4) & 0x0f0fu) | ((a2 & 0xc0c0u) >> 2)) : (a2 & 0x3f3fu);
            const float ds0 = d * float(sv & 0xFFu), ms0 = dm * float(mv & 0xFFu);
            const float ds1 = d * float(sv >> 8),    ms1 = dm * float(mv >> 8);
            const uint qb = q4_u32(blk + q_off);
            const uint qhb = q4_u32(blk + qh_off);
            const float4 wl = float4(as_type<uchar4>((qb & 0x0F0F0F0Fu) | (((qhb >> qh_sh0) & 0x01010101u) << 4)));
            const float4 wh = float4(as_type<uchar4>(((qb >> 4) & 0x0F0F0F0Fu) | (((qhb >> qh_sh1) & 0x01010101u) << 4)));
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) {
                const float v = (ds0 * dot(wl, xl[r]) - ms0 * sl[r]) + (ds1 * dot(wh, xh[r]) - ms1 * sh[r]);
                if (f == 0)      s0[r] += v;
                else if (f == 1) s1[r] += v;
                else if (f == 2) s2[r] += v;
                else             s3[r] += v;
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) {
        const float r0 = simd_sum(s0[r]);
        const float r1 = simd_sum(s1[r]);
        const float r2 = simd_sum(s2[r]);
        const float r3 = simd_sum(s3[r]);
        if (lane == 0u) {
            device float *yr = y + ulong(r) * p.n_out + first;
            yr[0] = r0;
            if (first + 1 < p.n_out) yr[1] = r1;
            if (first + 2 < p.n_out) yr[2] = r2;
            if (first + 3 < p.n_out) yr[3] = r3;
        }
    }
}

// Q5_K small-batch GEMM for NR = 4, 5: 2-simdgroup split-K (64 threads/TG, zero inner TG barriers)
// simdgroup_float8x8 tile O=8, R=8 (padded), K=32. Grid: [(n_out+7)/8, 1, 1].
// Uses 4.5 KB smem, 59-66 regs, 0 spills, 4x SGs on n_out=2048/512 vs O=16 NSG=1.
template <uint Q4_NR>
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_mm_sb_mma_q5_K(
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

    threadgroup float *xs = smem.k[sg].xs;
    threadgroup float *ws = smem.k[sg].ws;

    const uint o0 = tg * 8u;
    const uint wo = lane >> 2;           // 0..7
    const uint part = lane & 3u;
    const bool ok = (o0 + wo) < p.n_out;
    const device uchar *wrow = w + ulong(ok ? (o0 + wo) : 0u) * p.row_bytes;

    const uint xr0 = lane >> 3;          // 0..3
    const uint xc = (lane & 7u) * 4u;    // 0, 4, ..., 28
    const device float *xrow0 = x + ulong(xr0) * p.n_in + xc;

    *(threadgroup float4 *)(xs + (xr0 + 4u) * 36u + xc) = float4(0.0f);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint nb = p.n_in >> 8;
    for (uint ib = sg; ib < nb; ib += 2u) {
        const device uchar *b = wrow + ulong(ib) * 176UL;

        float d = 0.0f, dm = 0.0f;
        ushort a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0;
        uint2 qhv = uint2(0u);
        if (ok) {
            const half2 h2 = half2(*(const device packed_half2 *)b);
            d = float(h2.x); dm = float(h2.y);
            const device ushort *a = (const device ushort *)(b + 4);
            a0 = a[0]; a1 = a[1]; a2 = a[2]; a3 = a[3]; a4 = a[4]; a5 = a[5];
            qhv = uint2(*(const device packed_uint2 *)(b + 16u + part * 8u));
        }

        #pragma clang loop unroll(full)
        for (uint sp = 0; sp < 4u; sp++) {
            const uint iq = sp & 1u;
            const uint hi_half = sp >> 1;
            const uint qh_sh0 = sp * 2u;
            const uint qh_sh1 = qh_sh0 + 1u;
            const ushort s0 = iq ? a1 : a0, s2 = iq ? a3 : a2, s4 = iq ? a5 : a4;
            const ushort sv = hi_half ? ((s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) : (s0 & 0x3f3fu);
            const ushort mv = hi_half ? (((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) : (s2 & 0x3f3fu);
            const uint2 qv = ok ? uint2(*(const device packed_uint2 *)(b + 48u + sp * 32u + part * 8u)) : uint2(0u);
            const uint k0 = ib * 256u + sp * 64u;

            *(threadgroup float4 *)(xs + xr0 * 36u + xc) = float4(*(const device packed_float4 *)(xrow0 + k0));
            if (Q4_NR > 4u && (xr0 + 4u) < Q4_NR) {
                *(threadgroup float4 *)(xs + (xr0 + 4u) * 36u + xc) =
                    float4(*(const device packed_float4 *)(x + ulong(xr0 + 4u) * p.n_in + k0 + xc));
            }
            {
                const float ds = d * float(sv & 0xFFu), ms = dm * float(mv & 0xFFu);
                threadgroup float4 *wd = (threadgroup float4 *)(ws + wo * 36u + part * 8u);
                wd[0] = ok ? (float4(as_type<uchar4>((qv.x & 0x0F0F0F0Fu) | (((qhv.x >> qh_sh0) & 0x01010101u) << 4))) * ds - ms) : float4(0.0f);
                wd[1] = ok ? (float4(as_type<uchar4>((qv.y & 0x0F0F0F0Fu) | (((qhv.y >> qh_sh0) & 0x01010101u) << 4))) * ds - ms) : float4(0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_float8x8 xa, wb;
                simdgroup_load(xa, xs + kk, 36u);
                simdgroup_load(wb, ws + kk, 36u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, xa, wb, acc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            *(threadgroup float4 *)(xs + xr0 * 36u + xc) = float4(*(const device packed_float4 *)(xrow0 + k0 + 32u));
            if (Q4_NR > 4u && (xr0 + 4u) < Q4_NR) {
                *(threadgroup float4 *)(xs + (xr0 + 4u) * 36u + xc) =
                    float4(*(const device packed_float4 *)(x + ulong(xr0 + 4u) * p.n_in + k0 + 32u + xc));
            }
            {
                const float ds = d * float(sv >> 8), ms = dm * float(mv >> 8);
                threadgroup float4 *wd = (threadgroup float4 *)(ws + wo * 36u + part * 8u);
                wd[0] = ok ? (float4(as_type<uchar4>(((qv.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> qh_sh1) & 0x01010101u) << 4))) * ds - ms) : float4(0.0f);
                wd[1] = ok ? (float4(as_type<uchar4>(((qv.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> qh_sh1) & 0x01010101u) << 4))) * ds - ms) : float4(0.0f);
            }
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
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, smem.out[sg], 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < Q4_NR * 8u) {
        const uint r = tid >> 3;
        const uint c = tid & 7u;
        if (o0 + c < p.n_out) {
            y[ulong(r) * p.n_out + o0 + c] = smem.out[0][tid] + smem.out[1][tid];
        }
    }
}

// BF16 small-batch GEMV (NSG=2, 1 row/SG = 2 rows/TG, grid=(n_out+1)/2, threads=64).
template <uint Q4_NR>
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_mm_sb_bf16(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg * 2 + sg;
    if (row >= p.n_out) return;
    const uint nb = p.n_in >> 8;
    const device uchar *wrow = w + ulong(row) * p.row_bytes;
    float acc[Q4_NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) acc[r] = 0.0f;

    for (uint b = 0; b < nb; b++) {
        const uint k = 256 * b + 8 * lane;
        const device uchar *wp = wrow + 2 * ulong(k);
        q4_sb_dot4<Q4_NR>(as_type<float4>(uint4(ushort4(*(const device packed_ushort4 *)wp)) << 16), x, p.n_in, k, acc);
        q4_sb_dot4<Q4_NR>(as_type<float4>(uint4(ushort4(*(const device packed_ushort4 *)(wp + 8))) << 16), x, p.n_in, k + 4, acc);
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) {
        const float res = simd_sum(acc[r]);
        if (lane == 0u) y[ulong(r) * p.n_out + row] = res;
    }
}

// F32 small-batch K-split GEMV (NSG=4, 1 row/TG, grid=n_out, threads=128).
template <uint Q4_NR>
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_mm_sb_f32(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg;
    if (row >= p.n_out) return;
    const uint n4 = p.n_in >> 2;
    const uint tid = sg * 32 + lane;
    const device float4 *w4 = (const device float4 *)(w + ulong(row) * p.row_bytes);
    const device float4 *x4 = (const device float4 *)x;
    float s[Q4_NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) s[r] = 0.0f;

    for (uint i = tid; i < n4; i += 128) {
        const float4 wv = w4[i];
        s[0] += dot(wv, x4[i]);
        if (Q4_NR > 1) s[1] += dot(wv, x4[ulong(n4) + i]);
        if (Q4_NR > 2) s[2] += dot(wv, x4[2UL * n4 + i]);
        if (Q4_NR > 3) s[3] += dot(wv, x4[3UL * n4 + i]);
        if (Q4_NR > 4) s[4] += dot(wv, x4[4UL * n4 + i]);
        if (Q4_NR > 5) s[5] += dot(wv, x4[5UL * n4 + i]);
        if (Q4_NR > 6) s[6] += dot(wv, x4[6UL * n4 + i]);
        if (Q4_NR > 7) s[7] += dot(wv, x4[7UL * n4 + i]);
    }
    threadgroup float sh[Q4_NR][4];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) {
        const float rs = simd_sum(s[r]);
        if (lane == 0u) sh[r][sg] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < Q4_NR) {
        y[ulong(lane) * p.n_out + row] = sh[lane][0] + sh[lane][1] + sh[lane][2] + sh[lane][3];
    }
}

#define Q4_MM_SB_INST_LO(NR) \
    template [[host_name("q4_mm_sb" #NR "_q4_K")]] kernel void q4_mm_sb_q4_K<NR>(const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint, uint); \
    template [[host_name("q4_mm_sb" #NR "_q8_0")]] kernel void q4_mm_sb_q8_0<NR>(const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint); \
    template [[host_name("q4_mm_sb" #NR "_q5_K")]] kernel void q4_mm_sb_q5_K<NR>(const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint, uint); \
    template [[host_name("q4_mm_sb" #NR "_bf16")]] kernel void q4_mm_sb_bf16<NR>(const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint); \
    template [[host_name("q4_mm_sb" #NR "_f32")]]  kernel void q4_mm_sb_f32<NR>(const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint); \
    template [[host_name("q4_mm_sb" #NR "_q8_0_hc_low")]] kernel void q4_mm_sb_q8_0_hc_low<NR>(const device uchar *, const device float *, device float *, device float *, constant Q4HcDownParams &, uint, uint, uint); \
    template [[host_name("q4_mm_sb" #NR "_q4_K_hc_mix")]] kernel void q4_mm_sb_q4_K_hc_mix<NR>(const device uchar *, const device float *, const device float *, device float *, constant Q4HcUpMixParams &, uint, uint, uint);

#define Q4_MM_SB_INST_HI(NR) \
    template [[host_name("q4_mm_sb" #NR "_q4_K")]] kernel void q4_mm_sb_mma_q4_K<NR>(const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint, uint); \
    template [[host_name("q4_mm_sb" #NR "_q8_0")]] kernel void q4_mm_sb_q8_0<NR>(const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint); \
    template [[host_name("q4_mm_sb" #NR "_q5_K")]] kernel void q4_mm_sb_mma_q5_K<NR>(const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint, uint); \
    template [[host_name("q4_mm_sb" #NR "_bf16")]] kernel void q4_mm_sb_bf16<NR>(const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint); \
    template [[host_name("q4_mm_sb" #NR "_f32")]]  kernel void q4_mm_sb_f32<NR>(const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint); \
    template [[host_name("q4_mm_sb" #NR "_q8_0_hc_low")]] kernel void q4_mm_sb_q8_0_hc_low<NR>(const device uchar *, const device float *, device float *, device float *, constant Q4HcDownParams &, uint, uint, uint); \
    template [[host_name("q4_mm_sb" #NR "_q4_K_hc_mix")]] kernel void q4_mm_sb_q4_K_hc_mix<NR>(const device uchar *, const device float *, const device float *, device float *, constant Q4HcUpMixParams &, uint, uint, uint);

Q4_MM_SB_INST_LO(2)
Q4_MM_SB_INST_LO(3)
Q4_MM_SB_INST_HI(4)
Q4_MM_SB_INST_HI(5)
Q4_MM_SB_INST_HI(6)
Q4_MM_SB_INST_HI(7)
Q4_MM_SB_INST_HI(8)
#undef Q4_MM_SB_INST_LO
#undef Q4_MM_SB_INST_HI

// ---------- Small-batch (rows = 2..5) grouped MoE GEMV ----------
// Uses explicit scalar accumulators (a0..a4) with zero thread-local array indexing and a fast nr==1 path.

constant uint Q4_MOE_SB_MAX = 5;

struct Q4SbAcc5 { float a0, a1, a2, a3, a4; };

static inline void q4_sb_acc8_scalars(float4 w0, float4 w1, const device float *x, uint n_in, uint k_off,
                                      uint r0, uint r1, uint r2, uint r3, uint r4, uint nr, thread Q4SbAcc5 &a) {
    {
        const device float *xp = x + ulong(r0) * n_in + k_off;
        a.a0 += dot(w0, float4(*(const device packed_float4 *)xp)) + dot(w1, float4(*(const device packed_float4 *)(xp + 4)));
    }
    if (nr > 1u) {
        const device float *xp = x + ulong(r1) * n_in + k_off;
        a.a1 += dot(w0, float4(*(const device packed_float4 *)xp)) + dot(w1, float4(*(const device packed_float4 *)(xp + 4)));
    }
    if (nr > 2u) {
        const device float *xp = x + ulong(r2) * n_in + k_off;
        a.a2 += dot(w0, float4(*(const device packed_float4 *)xp)) + dot(w1, float4(*(const device packed_float4 *)(xp + 4)));
    }
    if (nr > 3u) {
        const device float *xp = x + ulong(r3) * n_in + k_off;
        a.a3 += dot(w0, float4(*(const device packed_float4 *)xp)) + dot(w1, float4(*(const device packed_float4 *)(xp + 4)));
    }
    if (nr > 4u) {
        const device float *xp = x + ulong(r4) * n_in + k_off;
        a.a4 += dot(w0, float4(*(const device packed_float4 *)xp)) + dot(w1, float4(*(const device packed_float4 *)(xp + 4)));
    }
}

static inline void q4_sb_iq2_acc8(ulong g, uint s, float dl, const device float *x, uint n_in, uint k_off,
                                  uint r0, uint r1, uint r2, uint r3, uint r4, uint nr, thread Q4SbAcc5 &a) {
    float4 w0, w1;
    q4_iq2_decode8(g, s, dl, w0, w1);
    q4_sb_acc8_scalars(w0, w1, x, n_in, k_off, r0, r1, r2, r3, r4, nr, a);
}

static inline void q4_sb_iq1_acc8(uint g, float dl, float ml, const device float *x, uint n_in, uint k_off,
                                  uint r0, uint r1, uint r2, uint r3, uint r4, uint nr, thread Q4SbAcc5 &a) {
    const float4 w0 = float4(as_type<uchar4>(g & 0x0F0F0F0Fu)) * dl + ml;
    const float4 w1 = float4(as_type<uchar4>((g >> 4) & 0x0F0F0F0Fu)) * dl + ml;
    q4_sb_acc8_scalars(w0, w1, x, n_in, k_off, r0, r1, r2, r3, r4, nr, a);
}

struct Q4SbIQ2_XXS {
    static constexpr constant uint GU_LUT_BYTES = 256 * 8;
    static constexpr constant float R1_SCALE = 0.25f;
    static void load_gu_lut(threadgroup uchar *lut, uint tid, uint nt) { Q4IQ2_XXS::load_gu_lut(lut, tid, nt); }
    static inline float dot32_1(const device uchar *row, uint ib32, const threadgroup uchar *lut, bool use_lut,
                                float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4 sx4) {
        return use_lut ? Q4IQ2_XXS::dot32_gu(row, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4)
                       : Q4IQ2_XXS::dot32(row, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
    }
    static inline void acc32(const device uchar *row, uint ib32, const threadgroup uchar *lut, bool use_lut,
                             const device float *x, uint n_in, uint r0, uint r1, uint r2, uint r3, uint r4, uint nr, thread Q4SbAcc5 &a) {
        const device uchar *p = row + ulong(ib32 >> 3) * 66;
        const uint qoff = 2 + 8 * (ib32 & 7u);
        const ushort4 q2 = ushort4(*(const device packed_ushort4 *)(p + qoff));
        const uint qidx = as_type<uint>(q2.xy);
        const uint aux32 = as_type<uint>(q2.zw);
        const float dl = q4_half(p) * (0.5f + float(aux32 >> 28));
        const threadgroup ulong *tl = (const threadgroup ulong *)lut;
        const uint k0 = 32 * ib32;
        q4_sb_iq2_acc8(use_lut ? tl[(qidx      ) & 255u] : q4_iq2xxs_grid[(qidx      ) & 255u], q4_iq2_signs((aux32      ) & 127u), dl, x, n_in, k0 +  0, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq2_acc8(use_lut ? tl[(qidx >>  8) & 255u] : q4_iq2xxs_grid[(qidx >>  8) & 255u], q4_iq2_signs((aux32 >>  7) & 127u), dl, x, n_in, k0 +  8, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq2_acc8(use_lut ? tl[(qidx >> 16) & 255u] : q4_iq2xxs_grid[(qidx >> 16) & 255u], q4_iq2_signs((aux32 >> 14) & 127u), dl, x, n_in, k0 + 16, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq2_acc8(use_lut ? tl[(qidx >> 24)       ] : q4_iq2xxs_grid[(qidx >> 24)       ], q4_iq2_signs((aux32 >> 21) & 127u), dl, x, n_in, k0 + 24, r0, r1, r2, r3, r4, nr, a);
    }
};

struct Q4SbIQ2_XS {
    static constexpr constant uint GU_LUT_BYTES = 512 * 8;
    static constexpr constant float R1_SCALE = 0.25f;
    static void load_gu_lut(threadgroup uchar *lut, uint tid, uint nt) { Q4IQ2_XS::load_gu_lut(lut, tid, nt); }
    static inline float dot32_1(const device uchar *row, uint ib32, const threadgroup uchar *lut, bool use_lut,
                                float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4 sx4) {
        return use_lut ? Q4IQ2_XS::dot32_gu(row, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4)
                       : Q4IQ2_XS::dot32(row, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
    }
    static inline void acc32(const device uchar *row, uint ib32, const threadgroup uchar *lut, bool use_lut,
                             const device float *x, uint n_in, uint r0, uint r1, uint r2, uint r3, uint r4, uint nr, thread Q4SbAcc5 &a) {
        const device uchar *p = row + ulong(ib32 >> 3) * 74;
        const uint ib = ib32 & 7u, qoff = 2 + 8 * ib;
        const ushort4 q4 = ushort4(*(const device packed_ushort4 *)(p + qoff));
        const uint scb = uint(p[66 + ib]);
        const float d = q4_half(p);
        const float dl0 = d * (0.5f + float(scb & 15u));
        const float dl1 = d * (0.5f + float(scb >> 4));
        const threadgroup ulong *tl = (const threadgroup ulong *)lut;
        const uint k0 = 32 * ib32;
        q4_sb_iq2_acc8(use_lut ? tl[q4.x & 511u] : q4_iq2xs_grid[q4.x & 511u], q4_iq2_signs(q4.x >> 9), dl0, x, n_in, k0 +  0, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq2_acc8(use_lut ? tl[q4.y & 511u] : q4_iq2xs_grid[q4.y & 511u], q4_iq2_signs(q4.y >> 9), dl0, x, n_in, k0 +  8, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq2_acc8(use_lut ? tl[q4.z & 511u] : q4_iq2xs_grid[q4.z & 511u], q4_iq2_signs(q4.z >> 9), dl1, x, n_in, k0 + 16, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq2_acc8(use_lut ? tl[q4.w & 511u] : q4_iq2xs_grid[q4.w & 511u], q4_iq2_signs(q4.w >> 9), dl1, x, n_in, k0 + 24, r0, r1, r2, r3, r4, nr, a);
    }
};

struct Q4SbIQ2_S {
    static constexpr constant uint GU_LUT_BYTES = 1024 * 8;
    static constexpr constant float R1_SCALE = 0.25f;
    static void load_gu_lut(threadgroup uchar *lut, uint tid, uint nt) { Q4IQ2_S::load_gu_lut(lut, tid, nt); }
    static inline float dot32_1(const device uchar *row, uint ib32, const threadgroup uchar *lut, bool use_lut,
                                float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4 sx4) {
        return use_lut ? Q4IQ2_S::dot32_gu(row, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4)
                       : Q4IQ2_S::dot32(row, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
    }
    static inline void acc32(const device uchar *row, uint ib32, const threadgroup uchar *lut, bool use_lut,
                             const device float *x, uint n_in, uint r0, uint r1, uint r2, uint r3, uint r4, uint nr, thread Q4SbAcc5 &a) {
        const device uchar *p = row + ulong(ib32 >> 3) * 82;
        const uint ib = ib32 & 7u;
        const uint q4 = q4_u32(p + 2 + 4 * ib);
        const uint s4 = q4_u32(p + 34 + 4 * ib);
        const uint qhb = uint(p[66 + ib]);
        const uint scb = uint(p[74 + ib]);
        const float d = q4_half(p);
        const float dl0 = d * (0.5f + float(scb & 15u));
        const float dl1 = d * (0.5f + float(scb >> 4));
        const threadgroup ulong *tl = (const threadgroup ulong *)lut;
        const uint i0 = ((q4      ) & 255u) | (((qhb     ) & 3u) << 8);
        const uint i1 = ((q4 >>  8) & 255u) | (((qhb >> 2) & 3u) << 8);
        const uint i2 = ((q4 >> 16) & 255u) | (((qhb >> 4) & 3u) << 8);
        const uint i3 = ((q4 >> 24)       ) | (((qhb >> 6) & 3u) << 8);
        const uint k0 = 32 * ib32;
        q4_sb_iq2_acc8(use_lut ? tl[i0] : q4_iq2s_grid[i0], (s4      ) & 255u, dl0, x, n_in, k0 +  0, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq2_acc8(use_lut ? tl[i1] : q4_iq2s_grid[i1], (s4 >>  8) & 255u, dl0, x, n_in, k0 +  8, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq2_acc8(use_lut ? tl[i2] : q4_iq2s_grid[i2], (s4 >> 16) & 255u, dl1, x, n_in, k0 + 16, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq2_acc8(use_lut ? tl[i3] : q4_iq2s_grid[i3], (s4 >> 24)       , dl1, x, n_in, k0 + 24, r0, r1, r2, r3, r4, nr, a);
    }
};

struct Q4SbIQ1_S {
    static constexpr constant uint GU_LUT_BYTES = 2048 * 4;
    static constexpr constant float R1_SCALE = 1.0f;
    static void load_gu_lut(threadgroup uchar *lut, uint tid, uint nt) { Q4IQ1_S::load_gu_lut(lut, tid, nt); }
    static inline float dot32_1(const device uchar *row, uint ib32, const threadgroup uchar *lut, bool use_lut,
                                float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4 sx4) {
        return use_lut ? Q4IQ1_S::dot32_gu(row, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4)
                       : Q4IQ1_S::dot32(row, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
    }
    static inline void acc32(const device uchar *row, uint ib32, const threadgroup uchar *lut, bool use_lut,
                             const device float *x, uint n_in, uint r0, uint r1, uint r2, uint r3, uint r4, uint nr, thread Q4SbAcc5 &a) {
        const device uchar *p = row + ulong(ib32 >> 3) * 50;
        const uint ib = ib32 & 7u;
        const uint qhv = q4_u16(p + 34 + 2 * ib);
        const float dl = q4_half(p) * float(2u * ((qhv >> 12) & 7u) + 1u);
        const float ml = dl * ((qhv & 0x8000u) ? -1.125f : -0.875f);
        const uint q4 = q4_u32(p + 2 + 4 * ib);
        const threadgroup uint *tl = (const threadgroup uint *)lut;
        const uint i0 = ((q4      ) & 255u) | (((qhv     ) & 7u) << 8);
        const uint i1 = ((q4 >>  8) & 255u) | (((qhv >> 3) & 7u) << 8);
        const uint i2 = ((q4 >> 16) & 255u) | (((qhv >> 6) & 7u) << 8);
        const uint i3 = ((q4 >> 24)       ) | (((qhv >> 9) & 7u) << 8);
        const uint k0 = 32 * ib32;
        q4_sb_iq1_acc8(use_lut ? tl[i0] : q4_iq1s_grid[i0], dl, ml, x, n_in, k0 +  0, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq1_acc8(use_lut ? tl[i1] : q4_iq1s_grid[i1], dl, ml, x, n_in, k0 +  8, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq1_acc8(use_lut ? tl[i2] : q4_iq1s_grid[i2], dl, ml, x, n_in, k0 + 16, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq1_acc8(use_lut ? tl[i3] : q4_iq1s_grid[i3], dl, ml, x, n_in, k0 + 24, r0, r1, r2, r3, r4, nr, a);
    }
};

struct Q4SbIQ1_M {
    static constexpr constant uint GU_LUT_BYTES = 2048 * 4;
    static constexpr constant float R1_SCALE = 1.0f;
    static void load_gu_lut(threadgroup uchar *lut, uint tid, uint nt) { Q4IQ1_M::load_gu_lut(lut, tid, nt); }
    static inline float dot32_1(const device uchar *row, uint ib32, const threadgroup uchar *lut, bool use_lut,
                                float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7, float4 sx4) {
        return use_lut ? Q4IQ1_M::dot32_gu(row, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4)
                       : Q4IQ1_M::dot32(row, ib32, lut, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
    }
    static inline void acc32(const device uchar *row, uint ib32, const threadgroup uchar *lut, bool use_lut,
                             const device float *x, uint n_in, uint r0, uint r1, uint r2, uint r3, uint r4, uint nr, thread Q4SbAcc5 &a) {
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
        const float ml0 = dl0 * ((qh2 & 0x0008u) ? -1.125f : -0.875f);
        const float ml1 = dl0 * ((qh2 & 0x0080u) ? -1.125f : -0.875f);
        const float ml2 = dl1 * ((qh2 & 0x0800u) ? -1.125f : -0.875f);
        const float ml3 = dl1 * ((qh2 & 0x8000u) ? -1.125f : -0.875f);
        const threadgroup uint *tl = (const threadgroup uint *)lut;
        const uint i0 = ((q4      ) & 255u) | (((qh2      ) & 7u) << 8);
        const uint i1 = ((q4 >>  8) & 255u) | (((qh2 >>  4) & 7u) << 8);
        const uint i2 = ((q4 >> 16) & 255u) | (((qh2 >>  8) & 7u) << 8);
        const uint i3 = ((q4 >> 24)       ) | (((qh2 >> 12) & 7u) << 8);
        const uint k0 = 32 * ib32;
        q4_sb_iq1_acc8(use_lut ? tl[i0] : q4_iq1s_grid[i0], dl0, ml0, x, n_in, k0 +  0, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq1_acc8(use_lut ? tl[i1] : q4_iq1s_grid[i1], dl0, ml1, x, n_in, k0 +  8, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq1_acc8(use_lut ? tl[i2] : q4_iq1s_grid[i2], dl1, ml2, x, n_in, k0 + 16, r0, r1, r2, r3, r4, nr, a);
        q4_sb_iq1_acc8(use_lut ? tl[i3] : q4_iq1s_grid[i3], dl1, ml3, x, n_in, k0 + 24, r0, r1, r2, r3, r4, nr, a);
    }
};

// Small-batch grouped MoE fused gate+up+SwiGLU for IQ types: NSG=4, NR0=2 (8 rows/TG, grid=[(n_out+7)/8, max_tiles, 1]).
// Loads IQ grid LUT once per TG into threadgroup SRAM (fast 1-cycle lookup across all 8 rows and nr tokens).
template <typename Q>
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_moe_gu_sb_iq(
    const device uchar *w_gate [[buffer(0)]],
    const device uchar *w_up [[buffer(1)]],
    const device float *x [[buffer(2)]],
    const device uint *tiles [[buffer(3)]],
    const device uint *entries [[buffer(4)]],
    device float *mid [[buffer(5)]],
    constant Q4MoeGrpParams &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= tiles[0]) return;
    threadgroup uchar lut[Q::GU_LUT_BYTES];
    const uint eid   = tiles[1 + 3 * tg.y];
    const uint ebase = tiles[1 + 3 * tg.y + 1];
    const uint nr    = min(tiles[1 + 3 * tg.y + 2], Q4_MOE_SB_MAX);
    Q::load_gu_lut(lut, tid, 128);

    const uint first = (tg.x * 4 + sg) * 2;
    if (first >= p.n_out) return;
    const uint e0 = entries[ebase];
    const uint r0 = e0 / p.n_used;
    const uint e1 = (nr > 1u) ? entries[ebase + 1] : 0u;
    const uint r1 = e1 / p.n_used;
    const uint e2 = (nr > 2u) ? entries[ebase + 2] : 0u;
    const uint r2 = e2 / p.n_used;
    const uint e3 = (nr > 3u) ? entries[ebase + 3] : 0u;
    const uint r3 = e3 / p.n_used;
    const uint e4 = (nr > 4u) ? entries[ebase + 4] : 0u;
    const uint r4 = e4 / p.n_used;

    if (eid >= p.n_experts) {
        if (lane == 0u) {
            mid[ulong(e0) * p.n_out + first] = 0.0f;
            if (first + 1 < p.n_out) mid[ulong(e0) * p.n_out + first + 1] = 0.0f;
            if (nr > 1u) { mid[ulong(e1) * p.n_out + first] = 0.0f; if (first + 1 < p.n_out) mid[ulong(e1) * p.n_out + first + 1] = 0.0f; }
            if (nr > 2u) { mid[ulong(e2) * p.n_out + first] = 0.0f; if (first + 1 < p.n_out) mid[ulong(e2) * p.n_out + first + 1] = 0.0f; }
            if (nr > 3u) { mid[ulong(e3) * p.n_out + first] = 0.0f; if (first + 1 < p.n_out) mid[ulong(e3) * p.n_out + first + 1] = 0.0f; }
            if (nr > 4u) { mid[ulong(e4) * p.n_out + first] = 0.0f; if (first + 1 < p.n_out) mid[ulong(e4) * p.n_out + first + 1] = 0.0f; }
        }
        return;
    }

    const ulong exp_off = ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes) + ulong(first) * p.row_bytes;
    const device uchar *wg0 = w_gate + exp_off;
    const device uchar *wg1 = (first + 1 < p.n_out) ? (wg0 + p.row_bytes) : wg0;
    const device uchar *wu0 = w_up + exp_off;
    const device uchar *wu1 = (first + 1 < p.n_out) ? (wu0 + p.row_bytes) : wu0;
    const uint nb32 = p.n_in >> 5;

    if (nr == 1u) {
        const device float *xr = x + ulong(r0) * p.n_in;
        float g0 = 0.0f, g1 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f;
        for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
            const device float *xp = xr + 32 * ib32;
            const float4 x0 = float4(*(const device packed_float4 *)(xp +  0));
            const float4 x1 = float4(*(const device packed_float4 *)(xp +  4));
            const float4 x2 = float4(*(const device packed_float4 *)(xp +  8));
            const float4 x3 = float4(*(const device packed_float4 *)(xp + 12));
            const float4 x4 = float4(*(const device packed_float4 *)(xp + 16));
            const float4 x5 = float4(*(const device packed_float4 *)(xp + 20));
            const float4 x6 = float4(*(const device packed_float4 *)(xp + 24));
            const float4 x7 = float4(*(const device packed_float4 *)(xp + 28));
            const float4 sx4 = float4(dot(x0 + x1, float4(1.0f)), dot(x2 + x3, float4(1.0f)),
                                      dot(x4 + x5, float4(1.0f)), dot(x6 + x7, float4(1.0f)));
            g0 += Q::dot32_1(wg0, ib32, lut, true, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
            g1 += Q::dot32_1(wg1, ib32, lut, true, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
            u0 += Q::dot32_1(wu0, ib32, lut, true, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
            u1 += Q::dot32_1(wu1, ib32, lut, true, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
        }
        const float sg0 = simd_sum(g0) * Q::R1_SCALE, su0 = simd_sum(u0) * Q::R1_SCALE;
        const float sg1 = simd_sum(g1) * Q::R1_SCALE, su1 = simd_sum(u1) * Q::R1_SCALE;
        if (lane == 0u) {
            mid[ulong(e0) * p.n_out + first] = (sg0 / (1.0f + precise::exp(-sg0))) * su0;
            if (first + 1 < p.n_out) mid[ulong(e0) * p.n_out + first + 1] = (sg1 / (1.0f + precise::exp(-sg1))) * su1;
        }
        return;
    }

    for (uint f = 0; f < 2; f++) {
        const uint row = first + f;
        if (row >= p.n_out) break;
        const device uchar *wg = (f == 0) ? wg0 : wg1;
        const device uchar *wu = (f == 0) ? wu0 : wu1;
        Q4SbAcc5 g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q4SbAcc5 u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
            Q::acc32(wg, ib32, lut, true, x, p.n_in, r0, r1, r2, r3, r4, nr, g);
        }
        for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
            Q::acc32(wu, ib32, lut, true, x, p.n_in, r0, r1, r2, r3, r4, nr, u);
        }
        {
            const float sgv = simd_sum(g.a0) * Q::R1_SCALE, suv = simd_sum(u.a0) * Q::R1_SCALE;
            if (lane == 0u) mid[ulong(e0) * p.n_out + row] = (sgv / (1.0f + precise::exp(-sgv))) * suv;
        }
        if (nr > 1u) {
            const float sgv = simd_sum(g.a1) * Q::R1_SCALE, suv = simd_sum(u.a1) * Q::R1_SCALE;
            if (lane == 0u) mid[ulong(e1) * p.n_out + row] = (sgv / (1.0f + precise::exp(-sgv))) * suv;
        }
        if (nr > 2u) {
            const float sgv = simd_sum(g.a2) * Q::R1_SCALE, suv = simd_sum(u.a2) * Q::R1_SCALE;
            if (lane == 0u) mid[ulong(e2) * p.n_out + row] = (sgv / (1.0f + precise::exp(-sgv))) * suv;
        }
        if (nr > 3u) {
            const float sgv = simd_sum(g.a3) * Q::R1_SCALE, suv = simd_sum(u.a3) * Q::R1_SCALE;
            if (lane == 0u) mid[ulong(e3) * p.n_out + row] = (sgv / (1.0f + precise::exp(-sgv))) * suv;
        }
        if (nr > 4u) {
            const float sgv = simd_sum(g.a4) * Q::R1_SCALE, suv = simd_sum(u.a4) * Q::R1_SCALE;
            if (lane == 0u) mid[ulong(e4) * p.n_out + row] = (sgv / (1.0f + precise::exp(-sgv))) * suv;
        }
    }
}

static inline float q4_hw_sum(float s) {
    s += simd_shuffle_down(s, 8);
    s += simd_shuffle_down(s, 4);
    s += simd_shuffle_down(s, 2);
    s += simd_shuffle_down(s, 1);
    return s;
}

// Small-batch grouped MoE down (or single mat) for IQ types (NSG=2, 64 threads/TG).
// Half-warp split with 4 rows/half-warp (16 rows/TG, grid.x=(n_out+15)/16) when n_in==512 (matching r1!).
template <typename Q>
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_moe_mat_sb_iq(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *tiles [[buffer(2)]],
    const device uint *entries [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Q4MoeGrpParams &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= tiles[0]) return;
    const uint eid   = tiles[1 + 3 * tg.y];
    const uint ebase = tiles[1 + 3 * tg.y + 1];
    const uint nr    = min(tiles[1 + 3 * tg.y + 2], Q4_MOE_SB_MAX);
    const uint e0 = entries[ebase];
    const uint r0 = p.src_by_entry ? e0 : (e0 / p.n_used);
    const uint e1 = (nr > 1u) ? entries[ebase + 1] : 0u;
    const uint r1 = p.src_by_entry ? e1 : (e1 / p.n_used);
    const uint e2 = (nr > 2u) ? entries[ebase + 2] : 0u;
    const uint r2 = p.src_by_entry ? e2 : (e2 / p.n_used);
    const uint e3 = (nr > 3u) ? entries[ebase + 3] : 0u;
    const uint r3 = p.src_by_entry ? e3 : (e3 / p.n_used);
    const uint e4 = (nr > 4u) ? entries[ebase + 4] : 0u;
    const uint r4 = p.src_by_entry ? e4 : (e4 / p.n_used);

    const ulong exp_base = ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes);

    if (p.n_in == 512u) {
        const uint hw = lane >> 4;
        const uint ib32 = lane & 15u;
        const uint first = (tg.x * 2 + sg) * 8 + hw * 4;
        if (first >= p.n_out) return;
        if (eid >= p.n_experts) {
            if (ib32 == 0u) {
                for (uint f = 0; f < 4 && first + f < p.n_out; f++) {
                    out[ulong(e0) * p.n_out + first + f] = 0.0f;
                    if (nr > 1u) out[ulong(e1) * p.n_out + first + f] = 0.0f;
                    if (nr > 2u) out[ulong(e2) * p.n_out + first + f] = 0.0f;
                    if (nr > 3u) out[ulong(e3) * p.n_out + first + f] = 0.0f;
                    if (nr > 4u) out[ulong(e4) * p.n_out + first + f] = 0.0f;
                }
            }
            return;
        }
        if (nr == 1u) {
            const device float *xp = x + ulong(r0) * p.n_in + 32 * ib32;
            const float4 x0 = float4(*(const device packed_float4 *)(xp +  0));
            const float4 x1 = float4(*(const device packed_float4 *)(xp +  4));
            const float4 x2 = float4(*(const device packed_float4 *)(xp +  8));
            const float4 x3 = float4(*(const device packed_float4 *)(xp + 12));
            const float4 x4 = float4(*(const device packed_float4 *)(xp + 16));
            const float4 x5 = float4(*(const device packed_float4 *)(xp + 20));
            const float4 x6 = float4(*(const device packed_float4 *)(xp + 24));
            const float4 x7 = float4(*(const device packed_float4 *)(xp + 28));
            const float4 sx4 = float4(dot(x0 + x1, float4(1.0f)), dot(x2 + x3, float4(1.0f)),
                                      dot(x4 + x5, float4(1.0f)), dot(x6 + x7, float4(1.0f)));
            const device uchar *wb = w + exp_base + ulong(first) * p.row_bytes;
            float a0 = Q::dot32_1(wb, ib32, nullptr, false, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
            float a1 = Q::dot32_1((first + 1 < p.n_out) ? (wb + p.row_bytes) : wb, ib32, nullptr, false, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
            float a2 = Q::dot32_1((first + 2 < p.n_out) ? (wb + 2UL * p.row_bytes) : wb, ib32, nullptr, false, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
            float a3 = Q::dot32_1((first + 3 < p.n_out) ? (wb + 3UL * p.row_bytes) : wb, ib32, nullptr, false, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
            a0 = q4_hw_sum(a0); a1 = q4_hw_sum(a1); a2 = q4_hw_sum(a2); a3 = q4_hw_sum(a3);
            if (ib32 == 0u) {
                out[ulong(e0) * p.n_out + first] = a0 * Q::R1_SCALE;
                if (first + 1 < p.n_out) out[ulong(e0) * p.n_out + first + 1] = a1 * Q::R1_SCALE;
                if (first + 2 < p.n_out) out[ulong(e0) * p.n_out + first + 2] = a2 * Q::R1_SCALE;
                if (first + 3 < p.n_out) out[ulong(e0) * p.n_out + first + 3] = a3 * Q::R1_SCALE;
            }
            return;
        }
        for (uint f = 0; f < 4; f++) {
            const uint row = first + f;
            if (row >= p.n_out) break;
            Q4SbAcc5 a = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Q::acc32(w + exp_base + ulong(row) * p.row_bytes, ib32, nullptr, false, x, p.n_in, r0, r1, r2, r3, r4, nr, a);
            const float s0 = q4_hw_sum(a.a0);
            if (ib32 == 0u) out[ulong(e0) * p.n_out + row] = s0 * Q::R1_SCALE;
            if (nr > 1u) { const float s1 = q4_hw_sum(a.a1); if (ib32 == 0u) out[ulong(e1) * p.n_out + row] = s1 * Q::R1_SCALE; }
            if (nr > 2u) { const float s2 = q4_hw_sum(a.a2); if (ib32 == 0u) out[ulong(e2) * p.n_out + row] = s2 * Q::R1_SCALE; }
            if (nr > 3u) { const float s3 = q4_hw_sum(a.a3); if (ib32 == 0u) out[ulong(e3) * p.n_out + row] = s3 * Q::R1_SCALE; }
            if (nr > 4u) { const float s4 = q4_hw_sum(a.a4); if (ib32 == 0u) out[ulong(e4) * p.n_out + row] = s4 * Q::R1_SCALE; }
        }
        return;
    }

    const uint row = tg.x * 2 + sg;
    if (row >= p.n_out) return;
    if (eid >= p.n_experts) {
        if (lane == 0u) {
            out[ulong(e0) * p.n_out + row] = 0.0f;
            if (nr > 1u) out[ulong(e1) * p.n_out + row] = 0.0f;
            if (nr > 2u) out[ulong(e2) * p.n_out + row] = 0.0f;
            if (nr > 3u) out[ulong(e3) * p.n_out + row] = 0.0f;
            if (nr > 4u) out[ulong(e4) * p.n_out + row] = 0.0f;
        }
        return;
    }
    const uint nb32 = p.n_in >> 5;
    Q4SbAcc5 a = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
        Q::acc32(w + exp_base + ulong(row) * p.row_bytes, ib32, nullptr, false, x, p.n_in, r0, r1, r2, r3, r4, nr, a);
    }
    { const float s0 = simd_sum(a.a0) * Q::R1_SCALE; if (lane == 0u) out[ulong(e0) * p.n_out + row] = s0; }
    if (nr > 1u) { const float s1 = simd_sum(a.a1) * Q::R1_SCALE; if (lane == 0u) out[ulong(e1) * p.n_out + row] = s1; }
    if (nr > 2u) { const float s2 = simd_sum(a.a2) * Q::R1_SCALE; if (lane == 0u) out[ulong(e2) * p.n_out + row] = s2; }
    if (nr > 3u) { const float s3 = simd_sum(a.a3) * Q::R1_SCALE; if (lane == 0u) out[ulong(e3) * p.n_out + row] = s3; }
    if (nr > 4u) { const float s4 = simd_sum(a.a4) * Q::R1_SCALE; if (lane == 0u) out[ulong(e4) * p.n_out + row] = s4; }
}

// Generic small-batch grouped MoE kernels for non-IQ types (F32, BF16, Q8_0, IQ4_NL, Q4_K, Q5_K).
template <typename Q>
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_moe_gu_sb_gen(
    const device uchar *w_gate [[buffer(0)]],
    const device uchar *w_up [[buffer(1)]],
    const device float *x [[buffer(2)]],
    const device uint *tiles [[buffer(3)]],
    const device uint *entries [[buffer(4)]],
    device float *mid [[buffer(5)]],
    constant Q4MoeGrpParams &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= tiles[0]) return;
    threadgroup uchar lut[Q::LUT_BYTES];
    const uint eid   = tiles[1 + 3 * tg.y];
    const uint ebase = tiles[1 + 3 * tg.y + 1];
    const uint nr    = min(tiles[1 + 3 * tg.y + 2], Q4_MOE_SB_MAX);
    Q::load_lut(lut, tid, 128);
    if (Q::LUT_BYTES <= 16) threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint first = (tg.x * 4 + sg) * 2;
    if (first >= p.n_out) return;
    const uint e0 = entries[ebase], r0 = e0 / p.n_used;
    const uint e1 = (nr > 1u) ? entries[ebase + 1] : 0u, r1 = e1 / p.n_used;
    const uint e2 = (nr > 2u) ? entries[ebase + 2] : 0u, r2 = e2 / p.n_used;
    const uint e3 = (nr > 3u) ? entries[ebase + 3] : 0u, r3 = e3 / p.n_used;
    const uint e4 = (nr > 4u) ? entries[ebase + 4] : 0u, r4 = e4 / p.n_used;

    if (eid >= p.n_experts) {
        if (lane == 0u) {
            for (uint f = 0; f < 2 && first + f < p.n_out; f++) {
                mid[ulong(e0) * p.n_out + first + f] = 0.0f;
                if (nr > 1u) mid[ulong(e1) * p.n_out + first + f] = 0.0f;
                if (nr > 2u) mid[ulong(e2) * p.n_out + first + f] = 0.0f;
                if (nr > 3u) mid[ulong(e3) * p.n_out + first + f] = 0.0f;
                if (nr > 4u) mid[ulong(e4) * p.n_out + first + f] = 0.0f;
            }
        }
        return;
    }
    const ulong exp_base = ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes);
    const uint nb = p.n_in >> 8;
    const uint ib32 = lane >> 2, part = lane & 3u;
    for (uint f = 0; f < 2; f++) {
        const uint row = first + f;
        if (row >= p.n_out) break;
        const ulong row_off = exp_base + ulong(row) * p.row_bytes;
        const device uchar *wg = w_gate + row_off;
        const device uchar *wu = w_up + row_off;
        Q4SbAcc5 g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Q4SbAcc5 u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint b = 0; b < nb; b++) {
            const uint k32 = 256 * b + 32 * ib32;
            const uint k = k32 + 8 * part;
            float4 wg0, wg1, wu0, wu1;
            Q::decode8(wg, k32, part, lut, wg0, wg1);
            Q::decode8(wu, k32, part, lut, wu0, wu1);
            q4_sb_acc8_scalars(wg0, wg1, x, p.n_in, k, r0, r1, r2, r3, r4, nr, g);
            q4_sb_acc8_scalars(wu0, wu1, x, p.n_in, k, r0, r1, r2, r3, r4, nr, u);
        }
        { const float sgv = simd_sum(g.a0), suv = simd_sum(u.a0); if (lane == 0u) mid[ulong(e0) * p.n_out + row] = (sgv / (1.0f + precise::exp(-sgv))) * suv; }
        if (nr > 1u) { const float sgv = simd_sum(g.a1), suv = simd_sum(u.a1); if (lane == 0u) mid[ulong(e1) * p.n_out + row] = (sgv / (1.0f + precise::exp(-sgv))) * suv; }
        if (nr > 2u) { const float sgv = simd_sum(g.a2), suv = simd_sum(u.a2); if (lane == 0u) mid[ulong(e2) * p.n_out + row] = (sgv / (1.0f + precise::exp(-sgv))) * suv; }
        if (nr > 3u) { const float sgv = simd_sum(g.a3), suv = simd_sum(u.a3); if (lane == 0u) mid[ulong(e3) * p.n_out + row] = (sgv / (1.0f + precise::exp(-sgv))) * suv; }
        if (nr > 4u) { const float sgv = simd_sum(g.a4), suv = simd_sum(u.a4); if (lane == 0u) mid[ulong(e4) * p.n_out + row] = (sgv / (1.0f + precise::exp(-sgv))) * suv; }
    }
}

template <typename Q>
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_moe_mat_sb_gen(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *tiles [[buffer(2)]],
    const device uint *entries [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Q4MoeGrpParams &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= tiles[0]) return;
    threadgroup uchar lut[Q::LUT_BYTES];
    const uint eid   = tiles[1 + 3 * tg.y];
    const uint ebase = tiles[1 + 3 * tg.y + 1];
    const uint nr    = min(tiles[1 + 3 * tg.y + 2], Q4_MOE_SB_MAX);
    Q::load_lut(lut, tid, 64);
    if (Q::LUT_BYTES <= 16) threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tg.x * 2 + sg;
    if (row >= p.n_out) return;
    const uint e0 = entries[ebase], r0 = p.src_by_entry ? e0 : (e0 / p.n_used);
    const uint e1 = (nr > 1u) ? entries[ebase + 1] : 0u, r1 = p.src_by_entry ? e1 : (e1 / p.n_used);
    const uint e2 = (nr > 2u) ? entries[ebase + 2] : 0u, r2 = p.src_by_entry ? e2 : (e2 / p.n_used);
    const uint e3 = (nr > 3u) ? entries[ebase + 3] : 0u, r3 = p.src_by_entry ? e3 : (e3 / p.n_used);
    const uint e4 = (nr > 4u) ? entries[ebase + 4] : 0u, r4 = p.src_by_entry ? e4 : (e4 / p.n_used);

    if (eid >= p.n_experts) {
        if (lane == 0u) {
            out[ulong(e0) * p.n_out + row] = 0.0f;
            if (nr > 1u) out[ulong(e1) * p.n_out + row] = 0.0f;
            if (nr > 2u) out[ulong(e2) * p.n_out + row] = 0.0f;
            if (nr > 3u) out[ulong(e3) * p.n_out + row] = 0.0f;
            if (nr > 4u) out[ulong(e4) * p.n_out + row] = 0.0f;
        }
        return;
    }
    const ulong exp_off = ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes) + ulong(row) * p.row_bytes;
    const device uchar *wr = w + exp_off;
    const uint nb = p.n_in >> 8;
    const uint ib32 = lane >> 2, part = lane & 3u;
    Q4SbAcc5 a = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = 0; b < nb; b++) {
        const uint k32 = 256 * b + 32 * ib32;
        const uint k = k32 + 8 * part;
        float4 w0, w1;
        Q::decode8(wr, k32, part, lut, w0, w1);
        q4_sb_acc8_scalars(w0, w1, x, p.n_in, k, r0, r1, r2, r3, r4, nr, a);
    }
    { const float s0 = simd_sum(a.a0); if (lane == 0u) out[ulong(e0) * p.n_out + row] = s0; }
    if (nr > 1u) { const float s1 = simd_sum(a.a1); if (lane == 0u) out[ulong(e1) * p.n_out + row] = s1; }
    if (nr > 2u) { const float s2 = simd_sum(a.a2); if (lane == 0u) out[ulong(e2) * p.n_out + row] = s2; }
    if (nr > 3u) { const float s3 = simd_sum(a.a3); if (lane == 0u) out[ulong(e3) * p.n_out + row] = s3; }
    if (nr > 4u) { const float s4 = simd_sum(a.a4); if (lane == 0u) out[ulong(e4) * p.n_out + row] = s4; }
}

#define Q4_MOE_SB_GEN(NAME, Q) \
    template [[host_name("q4_moe_gu_sb_" NAME)]] kernel void q4_moe_gu_sb_gen<Q>( \
        const device uchar *, const device uchar *, const device float *, const device uint *, const device uint *, device float *, \
        constant Q4MoeGrpParams &, uint2, uint, uint, uint); \
    template [[host_name("q4_moe_mat_sb_" NAME)]] kernel void q4_moe_mat_sb_gen<Q>( \
        const device uchar *, const device float *, const device uint *, const device uint *, device float *, \
        constant Q4MoeGrpParams &, uint2, uint, uint, uint);
#define Q4_MOE_SB_IQ(NAME, Q) \
    template [[host_name("q4_moe_gu_sb_" NAME)]] kernel void q4_moe_gu_sb_iq<Q>( \
        const device uchar *, const device uchar *, const device float *, const device uint *, const device uint *, device float *, \
        constant Q4MoeGrpParams &, uint2, uint, uint, uint); \
    template [[host_name("q4_moe_mat_sb_" NAME)]] kernel void q4_moe_mat_sb_iq<Q>( \
        const device uchar *, const device float *, const device uint *, const device uint *, device float *, \
        constant Q4MoeGrpParams &, uint2, uint, uint, uint);

Q4_MOE_SB_GEN("f32",     Q4F32)
Q4_MOE_SB_GEN("bf16",    Q4BF16)
Q4_MOE_SB_GEN("q8_0",    Q4Q8_0)
Q4_MOE_SB_GEN("iq4_nl",  Q4IQ4_NL)
Q4_MOE_SB_GEN("q4_K",    Q4Q4_K)
Q4_MOE_SB_GEN("q5_K",    Q4Q5_K)
Q4_MOE_SB_IQ("iq2_xxs",  Q4SbIQ2_XXS)
Q4_MOE_SB_IQ("iq2_xs",   Q4SbIQ2_XS)
Q4_MOE_SB_IQ("iq2_s",    Q4SbIQ2_S)
Q4_MOE_SB_IQ("iq1_s",    Q4SbIQ1_S)
Q4_MOE_SB_IQ("iq1_m",    Q4SbIQ1_M)
#undef Q4_MOE_SB_GEN
#undef Q4_MOE_SB_IQ

// ---------- Bucketed small-batch (rows = 2..5) expert grouping & specialized NR=1..5 kernels ----------
// Tile buffer layout (6 + 2 * total_tiles uint32s <= 1 + 3 * max_tiles for max_tiles >= 5):
//   tiles[0..5] = prefix tile counts: bucket k (nr = k, k in 1..5) spans [tiles[k-1], tiles[k])
//   tiles[6 + 2*t + 0] = eid, tiles[6 + 2*t + 1] = ebase (start index in entries[], length is k)

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_moe_group_sb(
    const device uint *ids [[buffer(0)]],
    device uint *tiles [[buffer(1)]],
    device uint *entries [[buffer(2)]],
    constant Q4GroupParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint cnt[1024];
    threadgroup uint pos[1024];
    const uint total = p.n_rows * p.n_used;
    for (uint e = tid; e < p.n_experts; e += 256) cnt[e] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        for (uint idx = 0; idx < total; idx++) {
            const uint eid = ids[idx];
            if (eid < p.n_experts) cnt[eid]++;
        }
        uint bcnt[5] = {0u, 0u, 0u, 0u, 0u};
        uint base = 0u;
        for (uint e = 0; e < p.n_experts; e++) {
            const uint n = cnt[e];
            pos[e] = base;
            base += n;
            for (uint k = 0; k < n; k += Q4_MOE_SB_MAX) {
                const uint nr = min(Q4_MOE_SB_MAX, n - k);
                bcnt[nr - 1u]++;
            }
        }
        uint boff[5];
        uint acc = 0u;
        tiles[0] = 0u;
        for (uint b = 0; b < 5; b++) {
            boff[b] = acc;
            acc += bcnt[b];
            tiles[b + 1u] = acc;
        }
        base = 0u;
        for (uint e = 0; e < p.n_experts; e++) {
            const uint n = cnt[e];
            for (uint k = 0; k < n; k += Q4_MOE_SB_MAX) {
                const uint nr = min(Q4_MOE_SB_MAX, n - k);
                const uint t = boff[nr - 1u]++;
                tiles[6u + 2u * t]     = e;
                tiles[6u + 2u * t + 1] = base + k;
            }
            base += n;
        }
        for (uint idx = 0; idx < total; idx++) {
            const uint eid = ids[idx];
            if (eid < p.n_experts) {
                entries[pos[eid]++] = idx;
            }
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_moe_topk_group_sb(
    const device float *logits [[buffer(0)]],
    device uint *out_ids [[buffer(1)]],
    device float *out_weights [[buffer(2)]],
    device uint *tiles [[buffer(3)]],
    device uint *entries [[buffer(4)]],
    constant Q4TopkParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint cnt[1024];
    threadgroup uint pos[1024];
    threadgroup uint all_ids[128];
    threadgroup uint uniq[128];
    threadgroup uint tg_top_id[8][16];
    threadgroup float tg_top_w[8][16];

    for (uint e = tid; e < p.n_experts; e += 256) cnt[e] = 0u;

    if (p.n_experts <= 256u && p.n_rows <= 8u) {
        // Fast parallel path: one simdgroup (32 lanes) per row runs softmax + top-k in registers
        // with ZERO threadgroup barriers across all n_rows concurrently!
        if (sg < p.n_rows) {
            const device float *z = logits + ulong(sg) * p.n_experts;
            float pr[8];
            float mx = -FLT_MAX;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; j++) {
                const uint e = lane + 32u * j;
                const float v = (e < p.n_experts) ? z[e] : -FLT_MAX;
                pr[j] = v;
                mx = max(mx, v);
            }
            const float row_max = simd_max(mx);
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; j++) {
                const uint e = lane + 32u * j;
                const float ev = (e < p.n_experts) ? precise::exp(pr[j] - row_max) : 0.0f;
                pr[j] = ev;
                sum += ev;
            }
            const float row_sum = simd_sum(sum);
            const float inv_sum = row_sum > 0.0f ? (1.0f / row_sum) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; j++) pr[j] *= inv_sum;

            for (uint k = 0; k < p.n_used; k++) {
                float bv = -FLT_MAX;
                uint bi = 0xFFFFFFFFu;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; j++) {
                    const uint e = lane + 32u * j;
                    if (e < p.n_experts) q4_better(bv, bi, pr[j], e);
                }
                for (ushort o = 16; o > 0; o >>= 1) {
                    const float ov = simd_shuffle_down(bv, o);
                    const uint oi = simd_shuffle_down(bi, o);
                    q4_better(bv, bi, ov, oi);
                }
                const uint win_i = simd_broadcast_first(bi);
                const float win_v = simd_broadcast_first(bv);
                if (lane == 0u) {
                    tg_top_id[sg][k] = win_i;
                    tg_top_w[sg][k] = win_v;
                }
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; j++) {
                    if (lane + 32u * j == win_i) pr[j] = -1.0f;
                }
            }
            if (lane == 0u) {
                float tw = 0.0f;
                for (uint k = 0; k < p.n_used; k++) tw += tg_top_w[sg][k];
                const float inv = tw > 0.0f ? (1.0f / tw) : 0.0f;
                const uint base_idx = sg * p.n_used;
                for (uint k = 0; k < p.n_used; k++) {
                    const uint eid = tg_top_id[sg][k];
                    out_ids[base_idx + k] = eid;
                    out_weights[base_idx + k] = tw > 0.0f ? (tg_top_w[sg][k] * inv) : (1.0f / float(p.n_used));
                    all_ids[base_idx + k] = eid;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        threadgroup float prob[1024];
        threadgroup float pv[8];
        threadgroup uint pi[8];
        threadgroup uint top_id[16];
        threadgroup float top_w[16];
        threadgroup float shared_scalar;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint row = 0; row < p.n_rows; row++) {
            const device float *z = logits + ulong(row) * p.n_experts;
            float mx = -FLT_MAX;
            for (uint e = tid; e < p.n_experts; e += 256) {
                const float v = z[e];
                prob[e] = v;
                mx = max(mx, v);
            }
            mx = simd_max(mx);
            if (lane == 0u) pv[sg] = mx;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float m = lane < 8u ? pv[lane] : -FLT_MAX;
                m = simd_max(m);
                if (lane == 0u) shared_scalar = m;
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
            if (lane == 0u) pv[sg] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float s = lane < 8u ? pv[lane] : 0.0f;
                s = simd_sum(s);
                if (lane == 0u) shared_scalar = s;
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
                if (lane == 0u) { pv[sg] = bv; pi[sg] = bi; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    bv = lane < 8u ? pv[lane] : -FLT_MAX;
                    bi = lane < 8u ? pi[lane] : 0xFFFFFFFFu;
                    for (ushort o = 4; o > 0; o >>= 1) {
                        const float ov = simd_shuffle_down(bv, o);
                        const uint oi = simd_shuffle_down(bi, o);
                        q4_better(bv, bi, ov, oi);
                    }
                    if (lane == 0u) {
                        top_id[k] = bi;
                        top_w[k] = bv;
                        if (bi < p.n_experts) prob[bi] = -1.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (tid == 0u) {
                float tw = 0.0f;
                for (uint k = 0; k < p.n_used; k++) tw += top_w[k];
                const float inv = tw > 0.0f ? (1.0f / tw) : 0.0f;
                const uint base_idx = row * p.n_used;
                for (uint k = 0; k < p.n_used; k++) {
                    const uint eid = top_id[k];
                    out_ids[base_idx + k] = eid;
                    out_weights[base_idx + k] = tw > 0.0f ? (top_w[k] * inv) : (1.0f / float(p.n_used));
                    all_ids[base_idx + k] = eid;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        const uint total = p.n_rows * p.n_used;
        uint nu = 0u;
        for (uint idx = 0; idx < total; idx++) {
            const uint eid = all_ids[idx];
            if (eid < p.n_experts) {
                if (cnt[eid] == 0u) uniq[nu++] = eid;
                cnt[eid]++;
            }
        }
        uint bcnt[5] = {0u, 0u, 0u, 0u, 0u};
        uint base = 0u;
        for (uint u = 0; u < nu; u++) {
            const uint e = uniq[u];
            const uint n = cnt[e];
            pos[e] = base;
            base += n;
            for (uint k = 0; k < n; k += Q4_MOE_SB_MAX) {
                const uint nr = min(Q4_MOE_SB_MAX, n - k);
                bcnt[nr - 1u]++;
            }
        }
        uint boff[5];
        uint acc = 0u;
        tiles[0] = 0u;
        for (uint b = 0; b < 5; b++) {
            boff[b] = acc;
            acc += bcnt[b];
            tiles[b + 1u] = acc;
        }
        for (uint u = 0; u < nu; u++) {
            const uint e = uniq[u];
            const uint n = cnt[e];
            const uint eb = pos[e];
            for (uint k = 0; k < n; k += Q4_MOE_SB_MAX) {
                const uint nr = min(Q4_MOE_SB_MAX, n - k);
                const uint t = boff[nr - 1u]++;
                tiles[6u + 2u * t]     = e;
                tiles[6u + 2u * t + 1] = eb + k;
            }
        }
        for (uint idx = 0; idx < total; idx++) {
            const uint eid = all_ids[idx];
            if (eid < p.n_experts) {
                entries[pos[eid]++] = idx;
            }
        }
    }
}

static inline void q4_iq2_decode8_raw(ulong g, uint s, thread float4 &v0, thread float4 &v1) {
    const half4 a0 = half4(as_type<uchar4>(uint(g)));
    const half4 a1 = half4(as_type<uchar4>(uint(g >> 32)));
    const ushort4 m0 = (ushort4(s) << ushort4(15u, 14u, 13u, 12u)) & 0x8000u;
    const ushort4 m1 = (ushort4(s) << ushort4(11u, 10u,  9u,  8u)) & 0x8000u;
    v0 = float4(as_type<half4>(as_type<ushort4>(a0) | m0));
    v1 = float4(as_type<half4>(as_type<ushort4>(a1) | m1));
}

template <uint Q4_NR>
static inline void q4_sb_dot8_scaled_x(float4 w0, float4 w1, float dl,
                                       const thread float4 *x0, const thread float4 *x1, thread float *a) {
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) {
        a[r] = fma(dl, dot(w0, x0[r]) + dot(w1, x1[r]), a[r]);
    }
}

template <uint Q4_NR>
static inline void q4_sb_dot8_x(float4 w0, float4 w1,
                                const thread float4 *x0, const thread float4 *x1, thread float *a) {
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) {
        a[r] += dot(w0, x0[r]) + dot(w1, x1[r]);
    }
}

template <uint Q4_NR>
static inline void q4_sb_dot8_scaled_r(float4 w0, float4 w1, float dl,
                                       const device float *x, uint n_in, uint k_off,
                                       const thread uint *rv, thread float *a) {
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) {
        const device float *xp = x + ulong(rv[r]) * n_in + k_off;
        a[r] = fma(dl, dot(w0, float4(*(const device packed_float4 *)xp))
                     + dot(w1, float4(*(const device packed_float4 *)(xp + 4))), a[r]);
    }
}

template <uint Q4_NR>
static inline void q4_sb_dot8_r(float4 w0, float4 w1,
                                const device float *x, uint n_in, uint k_off,
                                const thread uint *rv, thread float *a) {
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) {
        const device float *xp = x + ulong(rv[r]) * n_in + k_off;
        a[r] += dot(w0, float4(*(const device packed_float4 *)xp))
              + dot(w1, float4(*(const device packed_float4 *)(xp + 4)));
    }
}

// 32 lanes cover one 256-weight super-block (8 contiguous weights per lane, 100% coalesced).
// `use_lut` is compile-time constant per call site: true for gate+up (high reuse), false for down.
template <uint Q4_NR, bool Q4_USE_LUT>
static inline void q4_sb_iq_blk8_x(const device uchar *row, uint b, uint lane, const threadgroup uchar *lut,
                                   const thread float4 *x0, const thread float4 *x1, thread float *a, Q4SbIQ2_XXS) {
    const device uchar *p = row + ulong(b) * 66;
    const uint ib32 = lane >> 2, part = lane & 3u, qoff = 2 + 8 * ib32;
    const uint aux32 = q4_u32(p + qoff + 4);
    const float dl = q4_half(p) * (0.5f + float(aux32 >> 28));
    const uint idx = uint(p[qoff + part]);
    const threadgroup ulong *tl = (const threadgroup ulong *)lut;
    float4 w0, w1;
    q4_iq2_decode8_raw(Q4_USE_LUT ? tl[idx] : q4_iq2xxs_grid[idx], q4_iq2_signs((aux32 >> (7u * part)) & 127u), w0, w1);
    q4_sb_dot8_scaled_x<Q4_NR>(w0, w1, dl, x0, x1, a);
}

template <uint Q4_NR, bool Q4_USE_LUT>
static inline void q4_sb_iq_blk8_x(const device uchar *row, uint b, uint lane, const threadgroup uchar *lut,
                                   const thread float4 *x0, const thread float4 *x1, thread float *a, Q4SbIQ2_XS) {
    const device uchar *p = row + ulong(b) * 74;
    const uint ib32 = lane >> 2, part = lane & 3u;
    const uint q = q4_u16(p + 2 + 2 * lane);
    const uint sc = (uint(p[66 + ib32]) >> (4u * (part >> 1))) & 15u;
    const float dl = q4_half(p) * (0.5f + float(sc));
    const threadgroup ulong *tl = (const threadgroup ulong *)lut;
    float4 w0, w1;
    q4_iq2_decode8_raw(Q4_USE_LUT ? tl[q & 511u] : q4_iq2xs_grid[q & 511u], q4_iq2_signs(q >> 9), w0, w1);
    q4_sb_dot8_scaled_x<Q4_NR>(w0, w1, dl, x0, x1, a);
}

template <uint Q4_NR, bool Q4_USE_LUT>
static inline void q4_sb_iq_blk8_x(const device uchar *row, uint b, uint lane, const threadgroup uchar *lut,
                                   const thread float4 *x0, const thread float4 *x1, thread float *a, Q4SbIQ2_S) {
    const device uchar *p = row + ulong(b) * 82;
    const uint ib32 = lane >> 2, part = lane & 3u;
    const uint idx = uint(p[2 + lane]) | (((uint(p[66 + ib32]) >> (2u * part)) & 3u) << 8);
    const uint sc = (uint(p[74 + ib32]) >> (4u * (part >> 1))) & 15u;
    const float dl = q4_half(p) * (0.5f + float(sc));
    const threadgroup ulong *tl = (const threadgroup ulong *)lut;
    float4 w0, w1;
    q4_iq2_decode8_raw(Q4_USE_LUT ? tl[idx] : q4_iq2s_grid[idx], uint(p[34 + lane]), w0, w1);
    q4_sb_dot8_scaled_x<Q4_NR>(w0, w1, dl, x0, x1, a);
}

template <uint Q4_NR, bool Q4_USE_LUT>
static inline void q4_sb_iq_blk8_x(const device uchar *row, uint b, uint lane, const threadgroup uchar *lut,
                                   const thread float4 *x0, const thread float4 *x1, thread float *a, Q4SbIQ1_S) {
    const device uchar *p = row + ulong(b) * 50;
    const uint ib32 = lane >> 2, part = lane & 3u;
    const uint qhv = q4_u16(p + 34 + 2 * ib32);
    const float dl = q4_half(p) * float(2u * ((qhv >> 12) & 7u) + 1u);
    const float ml = dl * ((qhv & 0x8000u) ? -1.125f : -0.875f);
    const uint idx = uint(p[2 + lane]) | (((qhv >> (3u * part)) & 7u) << 8);
    const threadgroup uint *tl = (const threadgroup uint *)lut;
    const uint g = Q4_USE_LUT ? tl[idx] : q4_iq1s_grid[idx];
    const float4 w0 = fma(float4(as_type<uchar4>(g & 0x0F0F0F0Fu)), dl, ml);
    const float4 w1 = fma(float4(as_type<uchar4>((g >> 4) & 0x0F0F0F0Fu)), dl, ml);
    q4_sb_dot8_x<Q4_NR>(w0, w1, x0, x1, a);
}

template <uint Q4_NR, bool Q4_USE_LUT>
static inline void q4_sb_iq_blk8_x(const device uchar *row, uint b, uint lane, const threadgroup uchar *lut,
                                   const thread float4 *x0, const thread float4 *x1, thread float *a, Q4SbIQ1_M) {
    const device uchar *p = row + ulong(b) * 56;
    const uint ib32 = lane >> 2, part = lane & 3u, il = part >> 1, half_q = part & 1u;
    const ushort4 sc4 = ushort4(*(const device packed_ushort4 *)(p + 48));
    const ushort d_bits = ushort((sc4.x >> 12) | ((sc4.y >> 8) & 0x00F0u) | ((sc4.z >> 4) & 0x0F00u) | (sc4.w & 0xF000u));
    const float d = float(as_type<half>(d_bits));
    const uint sc3 = (uint(sc4[ib32 >> 1]) >> (6u * (ib32 & 1u) + 3u * il)) & 7u;
    const float dl = d * float(2u * sc3 + 1u);
    const uint qhb = uint(p[32 + 2 * ib32 + il]);
    const float ml = dl * (((qhb >> (3u + 4u * half_q)) & 1u) ? -1.125f : -0.875f);
    const uint idx = uint(p[lane]) | (((qhb >> (4u * half_q)) & 7u) << 8);
    const threadgroup uint *tl = (const threadgroup uint *)lut;
    const uint g = Q4_USE_LUT ? tl[idx] : q4_iq1s_grid[idx];
    const float4 w0 = fma(float4(as_type<uchar4>(g & 0x0F0F0F0Fu)), dl, ml);
    const float4 w1 = fma(float4(as_type<uchar4>((g >> 4) & 0x0F0F0F0Fu)), dl, ml);
    q4_sb_dot8_x<Q4_NR>(w0, w1, x0, x1, a);
}

// Low-register streaming variant (for Q4_NR >= 4): reads x per row from L1 using uniform rv[].
template <uint Q4_NR, bool Q4_USE_LUT>
static inline void q4_sb_iq_blk8_r(const device uchar *row, uint b, uint lane, const threadgroup uchar *lut,
                                   const device float *x, uint n_in, const thread uint *rv, thread float *a, Q4SbIQ2_XXS) {
    const device uchar *p = row + ulong(b) * 66;
    const uint ib32 = lane >> 2, part = lane & 3u, qoff = 2 + 8 * ib32;
    const uint aux32 = q4_u32(p + qoff + 4);
    const float dl = q4_half(p) * (0.5f + float(aux32 >> 28));
    const uint idx = uint(p[qoff + part]);
    const threadgroup ulong *tl = (const threadgroup ulong *)lut;
    float4 w0, w1;
    q4_iq2_decode8_raw(Q4_USE_LUT ? tl[idx] : q4_iq2xxs_grid[idx], q4_iq2_signs((aux32 >> (7u * part)) & 127u), w0, w1);
    q4_sb_dot8_scaled_r<Q4_NR>(w0, w1, dl, x, n_in, 256u * b + 8u * lane, rv, a);
}

template <uint Q4_NR, bool Q4_USE_LUT>
static inline void q4_sb_iq_blk8_r(const device uchar *row, uint b, uint lane, const threadgroup uchar *lut,
                                   const device float *x, uint n_in, const thread uint *rv, thread float *a, Q4SbIQ2_XS) {
    const device uchar *p = row + ulong(b) * 74;
    const uint ib32 = lane >> 2, part = lane & 3u;
    const uint q = q4_u16(p + 2 + 2 * lane);
    const uint sc = (uint(p[66 + ib32]) >> (4u * (part >> 1))) & 15u;
    const float dl = q4_half(p) * (0.5f + float(sc));
    const threadgroup ulong *tl = (const threadgroup ulong *)lut;
    float4 w0, w1;
    q4_iq2_decode8_raw(Q4_USE_LUT ? tl[q & 511u] : q4_iq2xs_grid[q & 511u], q4_iq2_signs(q >> 9), w0, w1);
    q4_sb_dot8_scaled_r<Q4_NR>(w0, w1, dl, x, n_in, 256u * b + 8u * lane, rv, a);
}

template <uint Q4_NR, bool Q4_USE_LUT>
static inline void q4_sb_iq_blk8_r(const device uchar *row, uint b, uint lane, const threadgroup uchar *lut,
                                   const device float *x, uint n_in, const thread uint *rv, thread float *a, Q4SbIQ2_S) {
    const device uchar *p = row + ulong(b) * 82;
    const uint ib32 = lane >> 2, part = lane & 3u;
    const uint idx = uint(p[2 + lane]) | (((uint(p[66 + ib32]) >> (2u * part)) & 3u) << 8);
    const uint sc = (uint(p[74 + ib32]) >> (4u * (part >> 1))) & 15u;
    const float dl = q4_half(p) * (0.5f + float(sc));
    const threadgroup ulong *tl = (const threadgroup ulong *)lut;
    float4 w0, w1;
    q4_iq2_decode8_raw(Q4_USE_LUT ? tl[idx] : q4_iq2s_grid[idx], uint(p[34 + lane]), w0, w1);
    q4_sb_dot8_scaled_r<Q4_NR>(w0, w1, dl, x, n_in, 256u * b + 8u * lane, rv, a);
}

template <uint Q4_NR, bool Q4_USE_LUT>
static inline void q4_sb_iq_blk8_r(const device uchar *row, uint b, uint lane, const threadgroup uchar *lut,
                                   const device float *x, uint n_in, const thread uint *rv, thread float *a, Q4SbIQ1_S) {
    const device uchar *p = row + ulong(b) * 50;
    const uint ib32 = lane >> 2, part = lane & 3u;
    const uint qhv = q4_u16(p + 34 + 2 * ib32);
    const float dl = q4_half(p) * float(2u * ((qhv >> 12) & 7u) + 1u);
    const float ml = dl * ((qhv & 0x8000u) ? -1.125f : -0.875f);
    const uint idx = uint(p[2 + lane]) | (((qhv >> (3u * part)) & 7u) << 8);
    const threadgroup uint *tl = (const threadgroup uint *)lut;
    const uint g = Q4_USE_LUT ? tl[idx] : q4_iq1s_grid[idx];
    const float4 w0 = fma(float4(as_type<uchar4>(g & 0x0F0F0F0Fu)), dl, ml);
    const float4 w1 = fma(float4(as_type<uchar4>((g >> 4) & 0x0F0F0F0Fu)), dl, ml);
    q4_sb_dot8_r<Q4_NR>(w0, w1, x, n_in, 256u * b + 8u * lane, rv, a);
}

template <uint Q4_NR, bool Q4_USE_LUT>
static inline void q4_sb_iq_blk8_r(const device uchar *row, uint b, uint lane, const threadgroup uchar *lut,
                                   const device float *x, uint n_in, const thread uint *rv, thread float *a, Q4SbIQ1_M) {
    const device uchar *p = row + ulong(b) * 56;
    const uint ib32 = lane >> 2, part = lane & 3u, il = part >> 1, half_q = part & 1u;
    const ushort4 sc4 = ushort4(*(const device packed_ushort4 *)(p + 48));
    const ushort d_bits = ushort((sc4.x >> 12) | ((sc4.y >> 8) & 0x00F0u) | ((sc4.z >> 4) & 0x0F00u) | (sc4.w & 0xF000u));
    const float d = float(as_type<half>(d_bits));
    const uint sc3 = (uint(sc4[ib32 >> 1]) >> (6u * (ib32 & 1u) + 3u * il)) & 7u;
    const float dl = d * float(2u * sc3 + 1u);
    const uint qhb = uint(p[32 + 2 * ib32 + il]);
    const float ml = dl * (((qhb >> (3u + 4u * half_q)) & 1u) ? -1.125f : -0.875f);
    const uint idx = uint(p[lane]) | (((qhb >> (4u * half_q)) & 7u) << 8);
    const threadgroup uint *tl = (const threadgroup uint *)lut;
    const uint g = Q4_USE_LUT ? tl[idx] : q4_iq1s_grid[idx];
    const float4 w0 = fma(float4(as_type<uchar4>(g & 0x0F0F0F0Fu)), dl, ml);
    const float4 w1 = fma(float4(as_type<uchar4>((g >> 4) & 0x0F0F0F0Fu)), dl, ml);
    q4_sb_dot8_r<Q4_NR>(w0, w1, x, n_in, 256u * b + 8u * lane, rv, a);
}

// Specialized bucketed gate+up+SwiGLU for IQ types (Q4_NR = 1..5).
// NR==1: NSG=4, NR0=8 (32 rows/TG, grid.x=(n_out+31)/32), dot32_1 + TG LUT amortized over 32 rows x 2 slabs,
//        8-row contiguous gate pass -> 8-row contiguous up pass, 4x fewer LUT copies & empty TGs.
// NR==2..5: NSG=4, NR0=4 (16 rows/TG, grid.x=(n_out+15)/16), zero-LUT, zero-barrier, zero-spill blk8
//           (2-row x sharing via blk8_x for NR<=4, streaming L1 x via blk8_r for NR==5).
template <typename Q, uint Q4_NR>
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_moe_gu_sb_iq_n(
    const device uchar *w_gate [[buffer(0)]],
    const device uchar *w_up [[buffer(1)]],
    const device float *x [[buffer(2)]],
    const device uint *tiles [[buffer(3)]],
    const device uint *entries [[buffer(4)]],
    device float *mid [[buffer(5)]],
    constant Q4MoeGrpParams &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint tbase = tiles[Q4_NR - 1u];
    const uint tcnt  = tiles[Q4_NR] - tbase;
    if (tg.y >= tcnt) return;

    const uint tidx  = tbase + tg.y;
    const uint eid   = tiles[6u + 2u * tidx];
    const uint ebase = tiles[6u + 2u * tidx + 1u];

    if (Q4_NR == 1u) {
        threadgroup uchar lut[Q::GU_LUT_BYTES];
        threadgroup float tg_g1[4][8];
        Q::load_gu_lut(lut, tid, 128);

        const uint first = (tg.x * 4 + sg) * 8;
        if (first >= p.n_out) return;
        const uint e0 = entries[ebase];
        const uint r0 = e0 / p.n_used;
        if (eid >= p.n_experts) {
            if (lane == 0u) {
                for (uint f = 0; f < 8 && first + f < p.n_out; f++) mid[ulong(e0) * p.n_out + first + f] = 0.0f;
            }
            return;
        }
        const ulong exp_off = ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes) + ulong(first) * p.row_bytes;
        const uint nb32 = p.n_in >> 5;
        const device float *xr = x + ulong(r0) * p.n_in;

        // Pass 1: 8 contiguous rows of w_gate (3.2 KB burst per simdgroup)
        for (uint f0 = 0; f0 < 8; f0 += 2) {
            if (first + f0 >= p.n_out) break;
            const device uchar *wg0 = w_gate + exp_off + ulong(f0) * p.row_bytes;
            const device uchar *wg1 = (first + f0 + 1u < p.n_out) ? (wg0 + p.row_bytes) : wg0;
            float g0 = 0.0f, g1 = 0.0f;
            for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
                const device float *xp = xr + 32 * ib32;
                const float4 x0 = float4(*(const device packed_float4 *)(xp +  0));
                const float4 x1 = float4(*(const device packed_float4 *)(xp +  4));
                const float4 x2 = float4(*(const device packed_float4 *)(xp +  8));
                const float4 x3 = float4(*(const device packed_float4 *)(xp + 12));
                const float4 x4 = float4(*(const device packed_float4 *)(xp + 16));
                const float4 x5 = float4(*(const device packed_float4 *)(xp + 20));
                const float4 x6 = float4(*(const device packed_float4 *)(xp + 24));
                const float4 x7 = float4(*(const device packed_float4 *)(xp + 28));
                const float4 sx4 = float4(dot(x0 + x1, float4(1.0f)), dot(x2 + x3, float4(1.0f)),
                                          dot(x4 + x5, float4(1.0f)), dot(x6 + x7, float4(1.0f)));
                g0 += Q::dot32_1(wg0, ib32, lut, true, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
                g1 += Q::dot32_1(wg1, ib32, lut, true, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
            }
            const float sg0 = simd_sum(g0) * Q::R1_SCALE;
            const float sg1 = simd_sum(g1) * Q::R1_SCALE;
            if (lane == 0u) { tg_g1[sg][f0] = sg0; tg_g1[sg][f0 + 1u] = sg1; }
        }
        // Pass 2: 8 contiguous rows of w_up -> SwiGLU store
        const ulong ob_base = ulong(e0) * p.n_out + first;
        for (uint f0 = 0; f0 < 8; f0 += 2) {
            if (first + f0 >= p.n_out) break;
            const bool has1 = (first + f0 + 1u < p.n_out);
            const device uchar *wu0 = w_up + exp_off + ulong(f0) * p.row_bytes;
            const device uchar *wu1 = has1 ? (wu0 + p.row_bytes) : wu0;
            float u0 = 0.0f, u1 = 0.0f;
            for (uint ib32 = lane; ib32 < nb32; ib32 += 32) {
                const device float *xp = xr + 32 * ib32;
                const float4 x0 = float4(*(const device packed_float4 *)(xp +  0));
                const float4 x1 = float4(*(const device packed_float4 *)(xp +  4));
                const float4 x2 = float4(*(const device packed_float4 *)(xp +  8));
                const float4 x3 = float4(*(const device packed_float4 *)(xp + 12));
                const float4 x4 = float4(*(const device packed_float4 *)(xp + 16));
                const float4 x5 = float4(*(const device packed_float4 *)(xp + 20));
                const float4 x6 = float4(*(const device packed_float4 *)(xp + 24));
                const float4 x7 = float4(*(const device packed_float4 *)(xp + 28));
                const float4 sx4 = float4(dot(x0 + x1, float4(1.0f)), dot(x2 + x3, float4(1.0f)),
                                          dot(x4 + x5, float4(1.0f)), dot(x6 + x7, float4(1.0f)));
                u0 += Q::dot32_1(wu0, ib32, lut, true, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
                u1 += Q::dot32_1(wu1, ib32, lut, true, x0, x1, x2, x3, x4, x5, x6, x7, sx4);
            }
            const float su0 = simd_sum(u0) * Q::R1_SCALE;
            const float su1 = simd_sum(u1) * Q::R1_SCALE;
            if (lane == 0u) {
                const float sg0 = tg_g1[sg][f0];
                mid[ob_base + f0] = (sg0 / (1.0f + precise::exp(-sg0))) * su0;
                if (has1) {
                    const float sg1 = tg_g1[sg][f0 + 1u];
                    mid[ob_base + f0 + 1u] = (sg1 / (1.0f + precise::exp(-sg1))) * su1;
                }
            }
        }
        return;
    }

    const uint first = (tg.x * 4 + sg) * 4;
    if (first >= p.n_out) return;

    uint ev[Q4_NR];
    uint rv[Q4_NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) {
        ev[r] = entries[ebase + r];
        rv[r] = ev[r] / p.n_used;
    }

    if (eid >= p.n_experts) {
        if (lane == 0u) {
            for (uint f = 0; f < 4 && first + f < p.n_out; f++) {
                #pragma clang loop unroll(full)
                for (uint r = 0; r < Q4_NR; r++) mid[ulong(ev[r]) * p.n_out + first + f] = 0.0f;
            }
        }
        return;
    }

    const ulong exp_off = ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes) + ulong(first) * p.row_bytes;
    const uint nb = p.n_in >> 8;

    if (Q4_NR <= 4u) {
        threadgroup float tg_g[4][4][Q4_NR];
        // Pass 1: 4 contiguous rows of w_gate (zero TG LUT for max occupancy)
        for (uint f0 = 0; f0 < 4; f0 += 2) {
            if (first + f0 >= p.n_out) break;
            const bool has1 = (first + f0 + 1u < p.n_out);
            const device uchar *wg0 = w_gate + exp_off + ulong(f0) * p.row_bytes;
            const device uchar *wg1 = has1 ? (wg0 + p.row_bytes) : wg0;
            float a0[Q4_NR], a1[Q4_NR];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) { a0[r] = 0.0f; a1[r] = 0.0f; }

            for (uint b = 0; b < nb; b++) {
                const uint k_off = 256u * b + 8u * lane;
                float4 x0[Q4_NR], x1[Q4_NR];
                #pragma clang loop unroll(full)
                for (uint r = 0; r < Q4_NR; r++) {
                    const device float *xp = x + ulong(rv[r]) * p.n_in + k_off;
                    x0[r] = float4(*(const device packed_float4 *)xp);
                    x1[r] = float4(*(const device packed_float4 *)(xp + 4));
                }
                q4_sb_iq_blk8_x<Q4_NR, false>(wg0, b, lane, nullptr, x0, x1, a0, Q{});
                q4_sb_iq_blk8_x<Q4_NR, false>(wg1, b, lane, nullptr, x0, x1, a1, Q{});
            }
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) {
                const float g0 = simd_sum(a0[r]) * Q::R1_SCALE;
                const float g1 = simd_sum(a1[r]) * Q::R1_SCALE;
                if (lane == 0u) { tg_g[sg][f0][r] = g0; tg_g[sg][f0 + 1u][r] = g1; }
            }
        }
        // Pass 2: 4 contiguous rows of w_up -> SwiGLU store
        for (uint f0 = 0; f0 < 4; f0 += 2) {
            if (first + f0 >= p.n_out) break;
            const bool has1 = (first + f0 + 1u < p.n_out);
            const device uchar *wu0 = w_up + exp_off + ulong(f0) * p.row_bytes;
            const device uchar *wu1 = has1 ? (wu0 + p.row_bytes) : wu0;
            float a0[Q4_NR], a1[Q4_NR];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) { a0[r] = 0.0f; a1[r] = 0.0f; }

            for (uint b = 0; b < nb; b++) {
                const uint k_off = 256u * b + 8u * lane;
                float4 x0[Q4_NR], x1[Q4_NR];
                #pragma clang loop unroll(full)
                for (uint r = 0; r < Q4_NR; r++) {
                    const device float *xp = x + ulong(rv[r]) * p.n_in + k_off;
                    x0[r] = float4(*(const device packed_float4 *)xp);
                    x1[r] = float4(*(const device packed_float4 *)(xp + 4));
                }
                q4_sb_iq_blk8_x<Q4_NR, false>(wu0, b, lane, nullptr, x0, x1, a0, Q{});
                q4_sb_iq_blk8_x<Q4_NR, false>(wu1, b, lane, nullptr, x0, x1, a1, Q{});
            }
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) {
                const float u0 = simd_sum(a0[r]) * Q::R1_SCALE;
                const float u1 = simd_sum(a1[r]) * Q::R1_SCALE;
                if (lane == 0u) {
                    const float g0 = tg_g[sg][f0][r];
                    const ulong ob = ulong(ev[r]) * p.n_out + first + f0;
                    mid[ob] = (g0 / (1.0f + precise::exp(-g0))) * u0;
                    if (has1) {
                        const float g1 = tg_g[sg][f0 + 1u][r];
                        mid[ob + 1u] = (g1 / (1.0f + precise::exp(-g1))) * u1;
                    }
                }
            }
        }
    } else {
        threadgroup float tg_g[4][4][Q4_NR];
        for (uint f = 0; f < 4; f++) {
            const uint row = first + f;
            if (row >= p.n_out) break;
            const device uchar *wg = w_gate + exp_off + ulong(f) * p.row_bytes;
            float a[Q4_NR];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) a[r] = 0.0f;
            for (uint b = 0; b < nb; b++) {
                q4_sb_iq_blk8_r<Q4_NR, false>(wg, b, lane, nullptr, x, p.n_in, rv, a, Q{});
            }
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) {
                const float sgv = simd_sum(a[r]) * Q::R1_SCALE;
                if (lane == 0u) tg_g[sg][f][r] = sgv;
            }
        }
        for (uint f = 0; f < 4; f++) {
            const uint row = first + f;
            if (row >= p.n_out) break;
            const device uchar *wu = w_up + exp_off + ulong(f) * p.row_bytes;
            float a[Q4_NR];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) a[r] = 0.0f;
            for (uint b = 0; b < nb; b++) {
                q4_sb_iq_blk8_r<Q4_NR, false>(wu, b, lane, nullptr, x, p.n_in, rv, a, Q{});
            }
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) {
                const float suv = simd_sum(a[r]) * Q::R1_SCALE;
                if (lane == 0u) {
                    const float sgv = tg_g[sg][f][r];
                    mid[ulong(ev[r]) * p.n_out + row] = (sgv / (1.0f + precise::exp(-sgv))) * suv;
                }
            }
        }
    }
}

// Specialized bucketed down/single matmul for IQ types (Q4_NR = 1..5).
// Uses TG LUT for IQ2_XXS (2 KB) and IQ2_XS (4 KB) (full 8 TGs/core occupancy) and constant cache for 8 KB LUT types.
// NR==1 (n_in==512): NSG=4 (128 threads/TG), half-warp 8 rows/hw (4x2 loop -> 0 B spill) = 64 rows/TG (gx=(n_out+63)/64).
// NR==1 (other n_in): NSG=4 (128 threads/TG), 4 rows/TG blk8 (gx=(n_out+3)/4).
// NR==2..5: NSG=4 (128 threads/TG), 16 rows/sg = 64 rows/TG (gx=(n_out+63)/64), zero spills.
template <typename Q, uint Q4_NR>
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_moe_mat_sb_iq_n(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    const device uint *tiles [[buffer(2)]],
    const device uint *entries [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Q4MoeGrpParams &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint tbase = tiles[Q4_NR - 1u];
    const uint tcnt  = tiles[Q4_NR] - tbase;
    if (tg.y >= tcnt) return;

    const uint tidx  = tbase + tg.y;
    const uint eid   = tiles[6u + 2u * tidx];
    const uint ebase = tiles[6u + 2u * tidx + 1u];

    constexpr bool Q4_MAT_LUT = (Q::GU_LUT_BYTES <= 4096u);
    threadgroup uchar lut[Q4_MAT_LUT ? Q::GU_LUT_BYTES : 16u];
    if (Q4_MAT_LUT) Q::load_gu_lut(lut, tid, 128);

    if (Q4_NR == 1u) {
        const uint e0 = entries[ebase];
        const uint r0 = p.src_by_entry ? e0 : (e0 / p.n_used);
        const ulong exp_base = ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes);
        if (p.n_in == 512u) {
            const uint hw = lane >> 4;
            const uint ib32 = lane & 15u;
            const uint first = (tg.x * 4 + sg) * 16 + hw * 8;
            if (first >= p.n_out) return;
            if (eid >= p.n_experts) {
                if (ib32 == 0u) {
                    for (uint f = 0; f < 8 && first + f < p.n_out; f++) out[ulong(e0) * p.n_out + first + f] = 0.0f;
                }
                return;
            }
            const device float *xp = x + ulong(r0) * p.n_in + 32 * ib32;
            const float4 x0 = float4(*(const device packed_float4 *)(xp +  0));
            const float4 x1 = float4(*(const device packed_float4 *)(xp +  4));
            const float4 x2 = float4(*(const device packed_float4 *)(xp +  8));
            const float4 x3 = float4(*(const device packed_float4 *)(xp + 12));
            const float4 x4 = float4(*(const device packed_float4 *)(xp + 16));
            const float4 x5 = float4(*(const device packed_float4 *)(xp + 20));
            const float4 x6 = float4(*(const device packed_float4 *)(xp + 24));
            const float4 x7 = float4(*(const device packed_float4 *)(xp + 28));
            const float4 sx4 = float4(dot(x0 + x1, float4(1.0f)), dot(x2 + x3, float4(1.0f)),
                                      dot(x4 + x5, float4(1.0f)), dot(x6 + x7, float4(1.0f)));
            const device uchar *wb = w + exp_base + ulong(first) * p.row_bytes;
            const ulong ob = ulong(e0) * p.n_out + first;
            #pragma clang loop unroll(disable)
            for (uint f0 = 0; f0 < 8; f0 += 2) {
                if (first + f0 >= p.n_out) break;
                const device uchar *wr0 = wb + ulong(f0) * p.row_bytes;
                const device uchar *wr1 = (first + f0 + 1u < p.n_out) ? (wr0 + p.row_bytes) : wr0;
                float a0 = q4_hw_sum(Q::dot32_1(wr0, ib32, lut, Q4_MAT_LUT, x0, x1, x2, x3, x4, x5, x6, x7, sx4));
                float a1 = q4_hw_sum(Q::dot32_1(wr1, ib32, lut, Q4_MAT_LUT, x0, x1, x2, x3, x4, x5, x6, x7, sx4));
                if (ib32 == 0u) {
                    out[ob + f0] = a0 * Q::R1_SCALE;
                    if (first + f0 + 1u < p.n_out) out[ob + f0 + 1u] = a1 * Q::R1_SCALE;
                }
            }
            return;
        }
        const uint row = tg.x * 4 + sg;
        if (row >= p.n_out) return;
        if (eid >= p.n_experts) {
            if (lane == 0u) out[ulong(e0) * p.n_out + row] = 0.0f;
            return;
        }
        const uint nb = p.n_in >> 8;
        uint rv1[1] = { r0 };
        float a1[1] = { 0.0f };
        for (uint b = 0; b < nb; b++) {
            q4_sb_iq_blk8_r<1, Q4_MAT_LUT>(w + exp_base + ulong(row) * p.row_bytes, b, lane, lut, x, p.n_in, rv1, a1, Q{});
        }
        const float sv = simd_sum(a1[0]) * Q::R1_SCALE;
        if (lane == 0u) out[ulong(e0) * p.n_out + row] = sv;
        return;
    }

    const uint first = (tg.x * 4 + sg) * 16;
    if (first >= p.n_out) return;

    uint ev[Q4_NR];
    uint rv[Q4_NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Q4_NR; r++) {
        ev[r] = entries[ebase + r];
        rv[r] = p.src_by_entry ? ev[r] : (ev[r] / p.n_used);
    }

    if (eid >= p.n_experts) {
        if (lane == 0u) {
            for (uint f = 0; f < 16 && first + f < p.n_out; f++) {
                #pragma clang loop unroll(full)
                for (uint r = 0; r < Q4_NR; r++) out[ulong(ev[r]) * p.n_out + first + f] = 0.0f;
            }
        }
        return;
    }

    const ulong exp_base = ulong(eid) * ulong(p.n_out) * ulong(p.row_bytes);
    const device uchar *wb = w + exp_base + ulong(first) * p.row_bytes;
    const uint nb = p.n_in >> 8;

    if (Q4_NR <= 3u) {
        for (uint f0 = 0; f0 < 16; f0 += 4) {
            if (first + f0 >= p.n_out) break;
            const device uchar *wr0 = wb + ulong(f0) * p.row_bytes;
            const device uchar *wr1 = (first + f0 + 1u < p.n_out) ? (wr0 + p.row_bytes) : wr0;
            const device uchar *wr2 = (first + f0 + 2u < p.n_out) ? (wr0 + 2UL * p.row_bytes) : wr0;
            const device uchar *wr3 = (first + f0 + 3u < p.n_out) ? (wr0 + 3UL * p.row_bytes) : wr0;
            float a0[Q4_NR], a1[Q4_NR], a2[Q4_NR], a3[Q4_NR];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) { a0[r] = 0.0f; a1[r] = 0.0f; a2[r] = 0.0f; a3[r] = 0.0f; }

            for (uint b = 0; b < nb; b++) {
                const uint k_off = 256u * b + 8u * lane;
                float4 x0[Q4_NR], x1[Q4_NR];
                #pragma clang loop unroll(full)
                for (uint r = 0; r < Q4_NR; r++) {
                    const device float *xp = x + ulong(rv[r]) * p.n_in + k_off;
                    x0[r] = float4(*(const device packed_float4 *)xp);
                    x1[r] = float4(*(const device packed_float4 *)(xp + 4));
                }
                q4_sb_iq_blk8_x<Q4_NR, Q4_MAT_LUT>(wr0, b, lane, lut, x0, x1, a0, Q{});
                q4_sb_iq_blk8_x<Q4_NR, Q4_MAT_LUT>(wr1, b, lane, lut, x0, x1, a1, Q{});
                q4_sb_iq_blk8_x<Q4_NR, Q4_MAT_LUT>(wr2, b, lane, lut, x0, x1, a2, Q{});
                q4_sb_iq_blk8_x<Q4_NR, Q4_MAT_LUT>(wr3, b, lane, lut, x0, x1, a3, Q{});
            }
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) {
                const float s0 = simd_sum(a0[r]) * Q::R1_SCALE;
                const float s1 = simd_sum(a1[r]) * Q::R1_SCALE;
                const float s2 = simd_sum(a2[r]) * Q::R1_SCALE;
                const float s3 = simd_sum(a3[r]) * Q::R1_SCALE;
                if (lane == 0u) {
                    const ulong ob = ulong(ev[r]) * p.n_out + first + f0;
                    out[ob] = s0;
                    if (first + f0 + 1u < p.n_out) out[ob + 1u] = s1;
                    if (first + f0 + 2u < p.n_out) out[ob + 2u] = s2;
                    if (first + f0 + 3u < p.n_out) out[ob + 3u] = s3;
                }
            }
        }
    } else if (Q4_NR == 4u) {
        for (uint f0 = 0; f0 < 16; f0 += 2) {
            if (first + f0 >= p.n_out) break;
            const bool has1 = (first + f0 + 1u < p.n_out);
            const device uchar *wr0 = wb + ulong(f0) * p.row_bytes;
            const device uchar *wr1 = has1 ? (wr0 + p.row_bytes) : wr0;
            float a0[Q4_NR], a1[Q4_NR];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) { a0[r] = 0.0f; a1[r] = 0.0f; }

            for (uint b = 0; b < nb; b++) {
                const uint k_off = 256u * b + 8u * lane;
                float4 x0[Q4_NR], x1[Q4_NR];
                #pragma clang loop unroll(full)
                for (uint r = 0; r < Q4_NR; r++) {
                    const device float *xp = x + ulong(rv[r]) * p.n_in + k_off;
                    x0[r] = float4(*(const device packed_float4 *)xp);
                    x1[r] = float4(*(const device packed_float4 *)(xp + 4));
                }
                q4_sb_iq_blk8_x<Q4_NR, Q4_MAT_LUT>(wr0, b, lane, lut, x0, x1, a0, Q{});
                q4_sb_iq_blk8_x<Q4_NR, Q4_MAT_LUT>(wr1, b, lane, lut, x0, x1, a1, Q{});
            }
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) {
                const float s0 = simd_sum(a0[r]) * Q::R1_SCALE;
                const float s1 = simd_sum(a1[r]) * Q::R1_SCALE;
                if (lane == 0u) {
                    const ulong ob = ulong(ev[r]) * p.n_out + first + f0;
                    out[ob] = s0;
                    if (has1) out[ob + 1u] = s1;
                }
            }
        }
    } else {
        for (uint f = 0; f < 16; f++) {
            const uint row = first + f;
            if (row >= p.n_out) break;
            const device uchar *wr = wb + ulong(f) * p.row_bytes;
            float a[Q4_NR];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) a[r] = 0.0f;
            for (uint b = 0; b < nb; b++) {
                q4_sb_iq_blk8_r<Q4_NR, Q4_MAT_LUT>(wr, b, lane, lut, x, p.n_in, rv, a, Q{});
            }
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Q4_NR; r++) {
                const float sv = simd_sum(a[r]) * Q::R1_SCALE;
                if (lane == 0u) out[ulong(ev[r]) * p.n_out + row] = sv;
            }
        }
    }
}

#define Q4_MOE_SB_IQ_N(NAME, Q, NR) \
    template [[host_name("q4_moe_gu_sb" #NR "_" NAME)]] kernel void q4_moe_gu_sb_iq_n<Q, NR>( \
        const device uchar *, const device uchar *, const device float *, const device uint *, const device uint *, device float *, \
        constant Q4MoeGrpParams &, uint2, uint, uint, uint); \
    template [[host_name("q4_moe_mat_sb" #NR "_" NAME)]] kernel void q4_moe_mat_sb_iq_n<Q, NR>( \
        const device uchar *, const device float *, const device uint *, const device uint *, device float *, \
        constant Q4MoeGrpParams &, uint2, uint, uint, uint);

#define Q4_MOE_SB_IQ_ALL(NAME, Q) \
    Q4_MOE_SB_IQ_N(NAME, Q, 1) \
    Q4_MOE_SB_IQ_N(NAME, Q, 2) \
    Q4_MOE_SB_IQ_N(NAME, Q, 3) \
    Q4_MOE_SB_IQ_N(NAME, Q, 4) \
    Q4_MOE_SB_IQ_N(NAME, Q, 5)

Q4_MOE_SB_IQ_ALL("iq2_xxs", Q4SbIQ2_XXS)
Q4_MOE_SB_IQ_ALL("iq2_xs",  Q4SbIQ2_XS)
Q4_MOE_SB_IQ_ALL("iq2_s",   Q4SbIQ2_S)
Q4_MOE_SB_IQ_ALL("iq1_s",   Q4SbIQ1_S)
Q4_MOE_SB_IQ_ALL("iq1_m",   Q4SbIQ1_M)
#undef Q4_MOE_SB_IQ_ALL
#undef Q4_MOE_SB_IQ_N

// ============================================================================
// MTP (Multi-Token Prediction, block 40) prep, copy, and multi-row argmax+prob
// Ported from llama.cpp (MIT): llama.cpp/src/models/qwen4exp.cpp graph_mtp (lines 656-696).
// ============================================================================

struct Q4MtpChainState {
    uint  stopped;
    float cum_prob;
    uint  last_tok;
    uint  n_done;
    uint  ids[4];
    float probs[4];
    uint  stop_reason;
    uint  pad[3];
};

struct Q4MtpPrepParams {
    uint  n_rows;
    uint  n_embd;
    uint  hc;
    float eps;
    uint  mode;        // 0 = raw f32 tok_embd, 1 = GPU token_embd lookup, 2 = f32x4 copy, 3 = chain_final
    uint  emb_type;    // mode 1: ggml_type (20=IQ4_NL, 0=F32, 1=F16, 30=BF16); mode 3: n_eog (0..8)
    uint  row_bytes;   // mode 1: token_embd row_bytes; mode 3: as_type<uint>(cont_thresh)
    uint  n_vocab;     // mode 1: n_vocab
    uint  check_stop;  // modes 1..3: early-out when chain_state->stopped != 0
    uint  eog[8];      // mode 3: EOG token IDs
};

static inline float4 q4_mtp_load_emb4(
    const device uchar *emb_table,
    uint tok,
    uint emb_type,
    uint row_bytes,
    uint n_vocab,
    uint j4)
{
    if (tok >= n_vocab) return float4(0.0f);
    const device uchar *row = emb_table + ulong(tok) * ulong(row_bytes);
    if (emb_type == 20u) {
        const device uchar *b = row + ulong(j4 >> 3) * 18UL;
        const uint hi = (j4 >> 2) & 1u;
        const uint q4 = q4_u32(b + 2u + ((j4 & 3u) << 2));
        const uchar4 nibs = as_type<uchar4>((q4 >> (4u * hi)) & 0x0F0F0F0Fu);
        return float4(q4_kvalues_iq4nl[nibs.x], q4_kvalues_iq4nl[nibs.y],
                      q4_kvalues_iq4nl[nibs.z], q4_kvalues_iq4nl[nibs.w]) * q4_half(b);
    } else if (emb_type == 0u) {
        return ((const device float4 *)row)[j4];
    } else if (emb_type == 1u) {
        const device half4 *hp = (const device half4 *)row;
        return float4(hp[j4]);
    } else if (emb_type == 30u) {
        const ushort4 b4 = ushort4(*(const device packed_ushort4 *)(row + ulong(j4) * 8UL));
        return as_type<float4>(uint4(b4) << 16);
    }
    return float4(0.0f);
}

static inline void q4_mtp_merge_max_sum(
    thread float &m1, thread uint &i1, thread float &s1,
    float m2, uint i2, float s2)
{
    if (m2 == -INFINITY) return;
    if (m1 == -INFINITY) { m1 = m2; i1 = i2; s1 = s2; return; }
    if (m2 > m1) {
        s1 = s1 * exp(m1 - m2) + s2;
        m1 = m2;
        i1 = i2;
    } else {
        if (m2 == m1 && i2 < i1) i1 = i2;
        s1 = s1 + s2 * exp(m2 - m1);
    }
}

// Multi-mode MTP helper kernel (reuses gr.mtp_prep_pipe with zero extra pipeline fields):
//   mode 0: raw f32 tok_embd + h -> eh_in (legacy / mtp_forward_raw)
//   mode 1: GPU token_embd row lookup from tok_ids + h -> eh_in (with optional GPU stop check)
//   mode 2: f32x4 copy from buf0 -> eh_in (with optional GPU stop check)
//   mode 3: final reduction of <= 256 argmax+prob partials -> out_id/out_prob + Q4MtpChainState update
// Grid: mode 0/1: [n_rows, 1, 1]; mode 2: [(n_f4+255)/256, 1, 1]; mode 3: [1, 1, 1]. Threads: [256, 1, 1].
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_mtp_prep(
    const device uchar *buf0 [[buffer(0)]],
    const device float *h [[buffer(1)]],
    const device float *enorm [[buffer(2)]],
    const device float *hnorm [[buffer(3)]],
    device float *eh_in [[buffer(4)]],
    const device uchar *emb_table [[buffer(5)]],
    device Q4MtpChainState *chain_state [[buffer(6)]],
    constant Q4MtpPrepParams &p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (p.mode == 2u) {
        if (p.check_stop != 0u && chain_state->stopped != 0u) return;
        const uint gid = row * 256u + tid;
        if (gid < p.n_rows) {
            ((device float4 *)eh_in)[gid] = ((const device float4 *)buf0)[gid];
        }
        return;
    }
    if (p.mode == 3u) {
        if (p.check_stop != 0u && chain_state->stopped != 0u) return;
        const device float *part_val = (const device float *)buf0;
        const device uint  *part_idx = (const device uint *)h;
        const device float *part_sum = enorm;
        float bv = (tid < p.n_rows) ? part_val[tid] : -INFINITY;
        uint  bi = (tid < p.n_rows) ? part_idx[tid] : 0xFFFFFFFFu;
        float se = (tid < p.n_rows) ? part_sum[tid] : 0.0f;
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_down(bv, o);
            const uint  oi = simd_shuffle_down(bi, o);
            const float os = simd_shuffle_down(se, o);
            q4_mtp_merge_max_sum(bv, bi, se, ov, oi, os);
        }
        threadgroup float pv[8];
        threadgroup uint  pi[8];
        threadgroup float ps[8];
        if (lane == 0u) { pv[sg] = bv; pi[sg] = bi; ps[sg] = se; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            bv = (lane < 8u) ? pv[lane] : -INFINITY;
            bi = (lane < 8u) ? pi[lane] : 0xFFFFFFFFu;
            se = (lane < 8u) ? ps[lane] : 0.0f;
            for (ushort o = 4; o > 0; o >>= 1) {
                const float ov = simd_shuffle_down(bv, o);
                const uint  oi = simd_shuffle_down(bi, o);
                const float os = simd_shuffle_down(se, o);
                q4_mtp_merge_max_sum(bv, bi, se, ov, oi, os);
            }
            if (lane == 0u) {
                const uint id = (bi == 0xFFFFFFFFu) ? 0u : bi;
                const float prob = (se > 0.0f) ? (1.0f / se) : 0.0f;
                ((device uint *)hnorm)[0] = id;
                eh_in[0] = prob;
                const uint step = p.n_embd;
                const float prev_cum = (step == 0u) ? 1.0f : chain_state->cum_prob;
                const float new_cum = prev_cum * prob;
                if (step < 4u) {
                    chain_state->ids[step] = id;
                    chain_state->probs[step] = prob;
                }
                chain_state->last_tok = id;
                chain_state->cum_prob = new_cum;
                chain_state->n_done = step + 1u;
                bool is_eog = false;
                for (uint i = 0u; i < p.emb_type && i < 8u; i++) {
                    if (p.eog[i] == id) { is_eog = true; break; }
                }
                const float keep_th = p.eps;
                const float cont_th = as_type<float>(p.row_bytes);
                uint reason = 0u;
                if (is_eog) {
                    reason = (p.hc != 0u) ? 4u : 3u;
                } else if (new_cum < keep_th) {
                    reason = 1u;
                } else if (new_cum < cont_th) {
                    reason = 2u;
                } else if (id >= p.n_vocab) {
                    reason = 5u;
                }
                if (reason != 0u) {
                    chain_state->stopped = 1u;
                    chain_state->stop_reason = reason;
                }
            }
        }
        return;
    }

    if (row >= p.n_rows) return;
    if (p.mode == 1u && p.check_stop != 0u && chain_state->stopped != 0u) return;

    threadgroup float part_h[8];
    threadgroup float part_e[8];

    const uint n4 = p.n_embd / 4u;
    const uint hcn4 = p.hc * n4;
    const device float4 *hr = ((const device float4 *)h) + ulong(row) * hcn4;

    float sh = 0.0f;
    for (uint i = tid; i < hcn4; i += 256u) {
        const float4 v = hr[i];
        sh += dot(v, v);
    }

    float se = 0.0f;
    float4 ev0 = float4(0.0f);
    float4 ev1 = float4(0.0f);
    uint tok = 0u;
    if (p.mode == 1u) {
        tok = ((const device uint *)buf0)[row];
        if (n4 <= 512u) {
            if (tid < n4) {
                ev0 = q4_mtp_load_emb4(emb_table, tok, p.emb_type, p.row_bytes, p.n_vocab, tid);
                se += dot(ev0, ev0);
            }
            if (tid + 256u < n4) {
                ev1 = q4_mtp_load_emb4(emb_table, tok, p.emb_type, p.row_bytes, p.n_vocab, tid + 256u);
                se += dot(ev1, ev1);
            }
        } else {
            for (uint i = tid; i < n4; i += 256u) {
                const float4 v = q4_mtp_load_emb4(emb_table, tok, p.emb_type, p.row_bytes, p.n_vocab, i);
                se += dot(v, v);
            }
        }
    } else {
        const device float4 *er = ((const device float4 *)buf0) + ulong(row) * n4;
        for (uint i = tid; i < n4; i += 256u) {
            const float4 v = er[i];
            se += dot(v, v);
        }
    }

    sh = simd_sum(sh);
    se = simd_sum(se);
    if (lane == 0u) { part_h[sg] = sh; part_e[sg] = se; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float ah = lane < 8u ? part_h[lane] : 0.0f;
        float ae = lane < 8u ? part_e[lane] : 0.0f;
        ah = simd_sum(ah);
        ae = simd_sum(ae);
        if (lane == 0u) {
            part_h[0] = rsqrt(ah / float(p.hc * p.n_embd) + p.eps);
            part_e[0] = rsqrt(ae / float(p.n_embd) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_h = part_h[0];
    const float inv_e = part_e[0];
    const device float4 *ew = (const device float4 *)enorm;
    const device float4 *hw = (const device float4 *)hnorm;
    device float4 *dst = (device float4 *)eh_in;

    if (p.mode == 1u && n4 <= 512u) {
        const float4 en0 = (tid < n4) ? ((ev0 * inv_e) * ew[tid]) : float4(0.0f);
        const float4 en1 = (tid + 256u < n4) ? ((ev1 * inv_e) * ew[tid + 256u]) : float4(0.0f);
        for (uint s = 0u; s < p.hc; s++) {
            const ulong out_base = ulong(row * p.hc + s) * (2u * n4);
            const ulong h_base = ulong(s) * n4;
            if (tid < n4) {
                dst[out_base + tid]      = en0;
                dst[out_base + n4 + tid] = (hr[h_base + tid] * inv_h) * hw[h_base + tid];
            }
            if (tid + 256u < n4) {
                dst[out_base + tid + 256u]      = en1;
                dst[out_base + n4 + tid + 256u] = (hr[h_base + tid + 256u] * inv_h) * hw[h_base + tid + 256u];
            }
        }
    } else if (p.mode == 1u) {
        for (uint j = tid; j < n4; j += 256u) {
            const float4 en = (q4_mtp_load_emb4(emb_table, tok, p.emb_type, p.row_bytes, p.n_vocab, j) * inv_e) * ew[j];
            for (uint s = 0u; s < p.hc; s++) {
                const ulong out_base = ulong(row * p.hc + s) * (2u * n4);
                const ulong h_base = ulong(s) * n4;
                dst[out_base + j]      = en;
                dst[out_base + n4 + j] = (hr[h_base + j] * inv_h) * hw[h_base + j];
            }
        }
    } else {
        const device float4 *er = ((const device float4 *)buf0) + ulong(row) * n4;
        for (uint s = 0u; s < p.hc; s++) {
            const ulong out_base = ulong(row * p.hc + s) * (2u * n4);
            const ulong h_base = ulong(s) * n4;
            for (uint j = tid; j < n4; j += 256u) {
                dst[out_base + j]      = (er[j] * inv_e) * ew[j];
                dst[out_base + n4 + j] = (hr[h_base + j] * inv_h) * hw[h_base + j];
            }
        }
    }
}

struct Q4CopyParams { uint n_f4; };

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_copy_f32(
    const device float4 *src [[buffer(0)]],
    device float4 *dst [[buffer(1)]],
    constant Q4CopyParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n_f4) dst[gid] = src[gid];
}

struct Q4ArgmaxProbParams { uint n_vocab, n_parts, n_rows; };

static inline void q4_merge_max_sum(
    thread float &m1, thread uint &i1, thread float &s1,
    float m2, uint i2, float s2)
{
    if (m2 == -INFINITY) return;
    if (m1 == -INFINITY) { m1 = m2; i1 = i2; s1 = s2; return; }
    if (m2 > m1) {
        s1 = s1 * exp(m1 - m2) + s2;
        m1 = m2;
        i1 = i2;
    } else {
        if (m2 == m1 && i2 < i1) i1 = i2;
        s1 = s1 + s2 * exp(m2 - m1);
    }
}

// Multi-row online argmax + top-1 softmax probability (stage 1: n_parts slices per row).
// Grid: [n_parts, n_rows, 1], threads: [256, 1, 1].
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_argmax_prob_part(
    const device float *logits [[buffer(0)]],
    device float *part_val [[buffer(1)]],
    device uint *part_idx [[buffer(2)]],
    device float *part_sum [[buffer(3)]],
    constant Q4ArgmaxProbParams &p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint tg = tgpig.x;
    const uint row = tgpig.y;
    if (row >= p.n_rows || tg >= p.n_parts) return;

    const device float *lr = logits + ulong(row) * ulong(p.n_vocab);
    const uint chunk = (p.n_vocab + p.n_parts - 1u) / p.n_parts;
    const uint lo = tg * chunk;
    const uint hi = min(lo + chunk, p.n_vocab);

    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    float se = 0.0f;
    for (uint i = lo + tid; i < hi; i += 256) {
        const float v = lr[i];
        if (v > bv) {
            se = (bv == -INFINITY ? 0.0f : se * exp(bv - v)) + 1.0f;
            bv = v;
            bi = i;
        } else if (bv > -INFINITY) {
            if (v == bv && i < bi) bi = i;
            se += exp(v - bv);
        }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_down(bv, o);
        const uint oi = simd_shuffle_down(bi, o);
        const float os = simd_shuffle_down(se, o);
        q4_merge_max_sum(bv, bi, se, ov, oi, os);
    }
    threadgroup float pv[8];
    threadgroup uint pi[8];
    threadgroup float ps[8];
    if (lane == 0) { pv[sg] = bv; pi[sg] = bi; ps[sg] = se; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        bv = lane < 8 ? pv[lane] : -INFINITY;
        bi = lane < 8 ? pi[lane] : 0xFFFFFFFFu;
        se = lane < 8 ? ps[lane] : 0.0f;
        for (ushort o = 4; o > 0; o >>= 1) {
            const float ov = simd_shuffle_down(bv, o);
            const uint oi = simd_shuffle_down(bi, o);
            const float os = simd_shuffle_down(se, o);
            q4_merge_max_sum(bv, bi, se, ov, oi, os);
        }
        if (lane == 0) {
            const uint off = row * p.n_parts + tg;
            part_val[off] = bv;
            part_idx[off] = bi;
            part_sum[off] = se;
        }
    }
}

// Multi-row online argmax + top-1 softmax probability (stage 2: reduce n_parts <= 64).
// Grid: [1, n_rows, 1], threads: [64, 1, 1].
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_argmax_prob_final(
    const device float *part_val [[buffer(0)]],
    const device uint *part_idx [[buffer(1)]],
    const device float *part_sum [[buffer(2)]],
    device uint *out_id [[buffer(3)]],
    device float *out_prob [[buffer(4)]],
    constant Q4ArgmaxProbParams &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgpig.y;
    if (row >= p.n_rows) return;
    const uint base = row * p.n_parts;
    float bv = tid < p.n_parts ? part_val[base + tid] : -INFINITY;
    uint bi = tid < p.n_parts ? part_idx[base + tid] : 0xFFFFFFFFu;
    float se = tid < p.n_parts ? part_sum[base + tid] : 0.0f;
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_down(bv, o);
        const uint oi = simd_shuffle_down(bi, o);
        const float os = simd_shuffle_down(se, o);
        q4_merge_max_sum(bv, bi, se, ov, oi, os);
    }
    threadgroup float pv[2];
    threadgroup uint pi[2];
    threadgroup float ps[2];
    if (lane == 0) { pv[sg] = bv; pi[sg] = bi; ps[sg] = se; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        bv = pv[0]; bi = pi[0]; se = ps[0];
        q4_merge_max_sum(bv, bi, se, pv[1], pi[1], ps[1]);
        out_id[row] = (bi == 0xFFFFFFFFu) ? 0u : bi;
        out_prob[row] = (se > 0.0f) ? (1.0f / se) : 0.0f;
    }
}

struct Q4MtpOutParams {
    uint n_in, n_out, row_bytes, check_stop;
};

// Helper: unpack Q4_K scale/min for sub-block pair `it` (0..3) and finish dot.
static inline float q4_mtp_q4k_scale_finish(
    const device uchar *blk, uint iq, uint hi_half,
    float al, float ah, float sl, float sh)
{
    const half2 d2 = half2(*(const device packed_half2 *)blk);
    const device ushort *sc = (const device ushort *)(blk + 4) + iq;
    const ushort sc0 = sc[0], sc2 = sc[2], sc4 = sc[4];
    const ushort sv = hi_half ? ((sc4 & 0x0f0fu) | ((sc0 & 0xc0c0u) >> 2)) : (sc0 & 0x3f3fu);
    const ushort mv = hi_half ? (((sc4 >> 4) & 0x0f0fu) | ((sc2 & 0xc0c0u) >> 2)) : (sc2 & 0x3f3fu);
    return float(d2.x) * (float(sv & 0xFFu) * al + float(sv >> 8) * ah)
         - float(d2.y) * (float(mv & 0xFFu) * sl + float(mv >> 8) * sh);
}

// High-bandwidth low-register Q4_K output projection for MTP drafting (97% of M4 DRAM roofline):
// 4 lanes/super-block (all 8 super-blocks of n_in=2048 in parallel), 128-bit uint4 weight loads,
// NSG=4, NR0=2 (8 rows/TG), 64 regs, 0 B spill, and instant early-out when chain_state->stopped != 0.
// Grid: [(n_out + 7) / 8, 1, 1], threads: [128, 1, 1].
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_mtp_output_q4_K(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    const device Q4MtpChainState *chain_state [[buffer(3)]],
    constant Q4MtpOutParams &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (p.check_stop != 0u && chain_state->stopped != 0u) return;
    const uint first = (tg * 4u + sg) * 2u;
    if (first >= p.n_out) return;
    const uint nb = p.n_in >> 8;
    const uint ib0 = lane >> 2;
    const uint it = lane & 3u;
    const uint iq = it & 1u;
    const uint hi_half = it >> 1;
    const uint q_off = 16u + (it << 5);
    const uint k_lo_off = it << 6;
    const uint k_hi_off = k_lo_off + 32u;

    const device uchar *w0 = w + ulong(first) * ulong(p.row_bytes);
    const device uchar *w1 = (first + 1u < p.n_out) ? (w0 + p.row_bytes) : w0;
    float s0 = 0.0f, s1 = 0.0f;

    for (uint ib = ib0; ib < nb; ib += 8u) {
        const ulong boff = ulong(ib) * 144UL;
        const device uchar *b0 = w0 + boff;
        const device uchar *b1 = w1 + boff;
        const device float *xl = x + (ib << 8) + k_lo_off;
        const device float *xh = x + (ib << 8) + k_hi_off;
        float al0 = 0.0f, ah0 = 0.0f, al1 = 0.0f, ah1 = 0.0f, sl = 0.0f, sh = 0.0f;
        #pragma clang loop unroll(disable)
        for (uint half_i = 0u; half_i < 2u; half_i++) {
            const uint h_off = q_off + half_i * 16u;
            const uint4 qa = *(const device uint4 *)(b0 + h_off);
            const uint4 qb = *(const device uint4 *)(b1 + h_off);
            const device float *xlh = xl + half_i * 16u;
            const device float *xhh = xh + half_i * 16u;
            #pragma clang loop unroll(disable)
            for (uint k = 0u; k < 4u; k++) {
                const float4 vxl = float4(*(const device packed_float4 *)(xlh + k * 4u));
                const float4 vxh = float4(*(const device packed_float4 *)(xhh + k * 4u));
                sl += dot(vxl, float4(1.0f)); sh += dot(vxh, float4(1.0f));
                const uint ua = qa[k], ub = qb[k];
                al0 += dot(float4(as_type<uchar4>(ua & 0x0F0F0F0Fu)), vxl);
                ah0 += dot(float4(as_type<uchar4>((ua >> 4) & 0x0F0F0F0Fu)), vxh);
                al1 += dot(float4(as_type<uchar4>(ub & 0x0F0F0F0Fu)), vxl);
                ah1 += dot(float4(as_type<uchar4>((ub >> 4) & 0x0F0F0F0Fu)), vxh);
            }
        }
        s0 += q4_mtp_q4k_scale_finish(b0, iq, hi_half, al0, ah0, sl, sh);
        s1 += q4_mtp_q4k_scale_finish(b1, iq, hi_half, al1, ah1, sl, sh);
    }
    const float r0 = simd_sum(s0);
    const float r1 = simd_sum(s1);
    if (lane == 0u) {
        y[first] = r0;
        if (first + 1u < p.n_out) y[first + 1u] = r1;
    }
}

// ============================================================================
// Ping-pong & replay rollback kernels for speculative verification (B = 1..5).
// Exact bit-for-bit parity with sequential single-token `q4_gdn_recur_1` and `q4_ple_conv_add`.
// ============================================================================

struct Q4GdnIoParams {
    uint n_rows, k_heads, v_heads, head_dim;
    uint conv_dim, conv_kernel;
    uint qkv_stride, z_stride, beta_stride, alpha_stride;
    float eps;
    uint flag; // prep_io: save raw qkv to qkv_save; recur_io: write y to out
};

// Out-of-place causal 4-tap conv1d + SiLU + Q/K L2-norm reading conv_state_in and writing conv_state_out.
// When p.flag != 0, also saves packed raw qkv [n_rows, conv_dim] to qkv_save for exact rollback replay.
// Grid: [2*k_heads + v_heads, 1, 1], threads: [32, 1, 1].
kernel void q4_gdn_prep_io(
    device const float *qkv [[buffer(0)]],
    device const float *conv [[buffer(1)]],
    device const float *conv_state_in [[buffer(2)]],
    device float *conv_state_out [[buffer(3)]],
    device float *qkv_proc [[buffer(4)]],
    device float *qkv_save [[buffer(5)]],
    constant Q4GdnIoParams &p [[buffer(6)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]])
{
    const uint cd4 = p.conv_dim / 4;
    const uint qs4 = p.qkv_stride / 4;
    const uint c4 = head * 32 + lane;
    const bool is_qk = head < 2 * p.k_heads;

    device const float4 *cw = (device const float4 *)conv + ulong(c4) * 4;
    const float4 w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
    const float4 wt0 = float4(w0.x, w1.x, w2.x, w3.x);
    const float4 wt1 = float4(w0.y, w1.y, w2.y, w3.y);
    const float4 wt2 = float4(w0.z, w1.z, w2.z, w3.z);
    const float4 wt3 = float4(w0.w, w1.w, w2.w, w3.w);

    device const float4 *cs_in = (device const float4 *)conv_state_in;
    float4 x0 = cs_in[0 * cd4 + c4];
    float4 x1 = cs_in[1 * cd4 + c4];
    float4 x2 = cs_in[2 * cd4 + c4];

    device const float4 *qkv4 = (device const float4 *)qkv;
    device float4 *dst4 = (device float4 *)qkv_proc;
    device float4 *sav4 = (device float4 *)qkv_save;

    for (uint t = 0; t < p.n_rows; t++) {
        const float4 x3 = qkv4[ulong(t) * qs4 + c4];
        if (p.flag != 0u) sav4[ulong(t) * cd4 + c4] = x3;
        float4 y = q4_silu4(fma(x0, wt0, fma(x1, wt1, fma(x2, wt2, x3 * wt3))));
        if (is_qk) {
            const float sq = simd_sum(dot(y, y));
            y *= rsqrt(sq + p.eps);
        }
        dst4[ulong(t) * cd4 + c4] = y;
        x0 = x1; x1 = x2; x2 = x3;
    }

    device float4 *cs_out = (device float4 *)conv_state_out;
    cs_out[0 * cd4 + c4] = x0;
    cs_out[1 * cd4 + c4] = x1;
    cs_out[2 * cd4 + c4] = x2;
}

// Out-of-place small-batch GDN recurrence (head_dim = 128) reading state_in and writing state_out.
// Uses the exact arithmetic order of `q4_gdn_recur_1` so B = 1..5 verify and rollback replay are
// bit-for-bit identical to sequential B = 1 decode.
// When p.flag == 0 (rollback replay), skips qt loads and out writes.
// Grid: [8, v_heads, 1], threads: [32, 4, 1].
kernel void q4_gdn_recur_io(
    device const float *qkv_proc [[buffer(0)]],
    device const float *beta [[buffer(1)]],
    device const float *alpha [[buffer(2)]],
    device const float *dt [[buffer(3)]],
    device const float *a [[buffer(4)]],
    device const float *state_in [[buffer(5)]],
    device float *state_out [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant Q4GdnIoParams &p [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]])
{
    const uint lane = tpitg.x;
    const uint h = tgpig.y;
    const uint kh = h % p.k_heads;
    const uint iv0 = (tgpig.x * 4 + tpitg.y) * 4;
    const float scale = 1.0f / sqrt(128.0f);
    const float dt_h = dt[h];
    const float a_h = a[h];
    const uint cd4 = p.conv_dim / 4;

    const ulong s_off = (ulong(h) * 128 + iv0) * 128;
    device const float4 *si4 = (device const float4 *)(state_in + s_off) + lane;
    float4 ls0 = si4[0], ls1 = si4[32], ls2 = si4[64], ls3 = si4[96];

    device const float4 *q4 = (device const float4 *)qkv_proc + ulong(kh) * 32 + lane;
    device const float4 *k4 = (device const float4 *)qkv_proc + ulong(p.k_heads + kh) * 32 + lane;
    device const float4 *v4 = (device const float4 *)qkv_proc + ulong(2 * p.k_heads + h) * 32 + (iv0 / 4);

    for (uint t = 0; t < p.n_rows; t++) {
        const float b_t = q4_sigmoid(beta[ulong(t) * p.beta_stride + h]);
        const float g_exp = exp(q4_softplus(alpha[ulong(t) * p.alpha_stride + h] + dt_h) * a_h);
        const float4 kt = k4[ulong(t) * cd4];
        const float4 vt = v4[ulong(t) * cd4];
        const float4 sk = simd_sum(float4(dot(ls0, kt), dot(ls1, kt), dot(ls2, kt), dot(ls3, kt)));
        const float4 d = (vt - g_exp * sk) * b_t;

        if (p.flag != 0u) {
            const float4 qt = q4[ulong(t) * cd4];
            const float kq = simd_sum(dot(kt, qt));
            const float4 sq = simd_sum(float4(dot(ls0, qt), dot(ls1, qt), dot(ls2, qt), dot(ls3, qt)));
            const float4 y_out = (g_exp * sq + d * kq) * scale;
            if (lane == 0) {
                *(device float4 *)(out + (ulong(t) * p.v_heads + h) * 128 + iv0) = y_out;
            }
        }

        ls0 = fma(ls0, g_exp, kt * d.x);
        ls1 = fma(ls1, g_exp, kt * d.y);
        ls2 = fma(ls2, g_exp, kt * d.z);
        ls3 = fma(ls3, g_exp, kt * d.w);
    }

    device float4 *so4 = (device float4 *)(state_out + s_off) + lane;
    so4[0]  = ls0;
    so4[32] = ls1;
    so4[64] = ls2;
    so4[96] = ls3;
}

// Out-of-place PLE dilated causal conv + residual injection reading conv_state_in,
// writing conv_state_out, and saving norm_gated to ng_save for exact rollback shift.
// Grid: [(hc * n_embd / 4 + 63) / 64, 1, 1], threads: [64, 1, 1].
kernel void q4_ple_conv_add_io(
    device float *h [[buffer(0)]],
    device const float *value [[buffer(1)]],
    device const float *norm_gated [[buffer(2)]],
    device const float *gate [[buffer(3)]],
    device const float *conv [[buffer(4)]],
    device const float *conv_state_in [[buffer(5)]],
    device float *conv_state_out [[buffer(6)]],
    device float *ng_save [[buffer(7)]],
    constant Q4PleParams &p [[buffer(8)]],
    uint c4 [[thread_position_in_grid]])
{
    const uint n4 = p.n_embd / 4;
    const uint hcd4 = p.hc * n4;
    if (c4 >= hcd4) return;
    const uint s = c4 / n4;
    const uint d4 = c4 % n4;

    device const float4 *cw = (device const float4 *)conv + ulong(c4) * 4;
    const float4 w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
    const float4 wt0 = float4(w0.x, w1.x, w2.x, w3.x);
    const float4 wt1 = float4(w0.y, w1.y, w2.y, w3.y);
    const float4 wt2 = float4(w0.z, w1.z, w2.z, w3.z);
    const float4 wt3 = float4(w0.w, w1.w, w2.w, w3.w);

    device const float4 *cs_in = (device const float4 *)conv_state_in;
    float4 b0 = cs_in[0 * hcd4 + c4], b1 = cs_in[1 * hcd4 + c4], b2 = cs_in[2 * hcd4 + c4];
    float4 b3 = cs_in[3 * hcd4 + c4], b4 = cs_in[4 * hcd4 + c4], b5 = cs_in[5 * hcd4 + c4];
    float4 b6 = cs_in[6 * hcd4 + c4], b7 = cs_in[7 * hcd4 + c4], b8 = cs_in[8 * hcd4 + c4];

    device const float4 *ng4  = (device const float4 *)norm_gated;
    device const float4 *val4 = (device const float4 *)value;
    device float4 *h4         = (device float4 *)h;
    device float4 *sav4       = (device float4 *)ng_save;

    for (uint t = 0; t < p.n_rows; t++) {
        const float4 x_cur = ng4[ulong(t) * hcd4 + c4];
        sav4[ulong(t) * hcd4 + c4] = x_cur;
        const float4 c = q4_silu4(fma(b0, wt0, fma(b3, wt1, fma(b6, wt2, x_cur * wt3))));
        const float g = gate[ulong(t) * p.hc + s];
        const float4 v = val4[ulong(t) * n4 + d4];
        h4[ulong(t) * hcd4 + c4] += fma(v, g, c);
        b0 = b1; b1 = b2; b2 = b3; b3 = b4; b4 = b5; b5 = b6; b6 = b7; b7 = b8; b8 = x_cur;
    }

    device float4 *cs_out = (device float4 *)conv_state_out;
    cs_out[0 * hcd4 + c4] = b0; cs_out[1 * hcd4 + c4] = b1; cs_out[2 * hcd4 + c4] = b2;
    cs_out[3 * hcd4 + c4] = b3; cs_out[4 * hcd4 + c4] = b4; cs_out[5 * hcd4 + c4] = b5;
    cs_out[6 * hcd4 + c4] = b6; cs_out[7 * hcd4 + c4] = b7; cs_out[8 * hcd4 + c4] = b8;
}

// Exact rollback shift for PLE 9-row conv_state: shifts conv_state_in by p.n_rows saved rows from ng_save.
// Grid: [(hc * n_embd / 4 + 63) / 64, 1, 1], threads: [64, 1, 1].
kernel void q4_ple_conv_shift(
    device const float *conv_state_in [[buffer(0)]],
    device const float *ng_save [[buffer(1)]],
    device float *conv_state_out [[buffer(2)]],
    constant Q4PleParams &p [[buffer(3)]],
    uint c4 [[thread_position_in_grid]])
{
    const uint n4 = p.n_embd / 4;
    const uint hcd4 = p.hc * n4;
    if (c4 >= hcd4) return;
    device const float4 *cs_in = (device const float4 *)conv_state_in;
    float4 b0 = cs_in[0 * hcd4 + c4], b1 = cs_in[1 * hcd4 + c4], b2 = cs_in[2 * hcd4 + c4];
    float4 b3 = cs_in[3 * hcd4 + c4], b4 = cs_in[4 * hcd4 + c4], b5 = cs_in[5 * hcd4 + c4];
    float4 b6 = cs_in[6 * hcd4 + c4], b7 = cs_in[7 * hcd4 + c4], b8 = cs_in[8 * hcd4 + c4];
    device const float4 *sav4 = (device const float4 *)ng_save;
    for (uint t = 0; t < p.n_rows; t++) {
        const float4 x_cur = sav4[ulong(t) * hcd4 + c4];
        b0 = b1; b1 = b2; b2 = b3; b3 = b4; b4 = b5; b5 = b6; b6 = b7; b7 = b8; b8 = x_cur;
    }
    device float4 *cs_out = (device float4 *)conv_state_out;
    cs_out[0 * hcd4 + c4] = b0; cs_out[1 * hcd4 + c4] = b1; cs_out[2 * hcd4 + c4] = b2;
    cs_out[3 * hcd4 + c4] = b3; cs_out[4 * hcd4 + c4] = b4; cs_out[5 * hcd4 + c4] = b5;
    cs_out[6 * hcd4 + c4] = b6; cs_out[7 * hcd4 + c4] = b7; cs_out[8 * hcd4 + c4] = b8;
}
