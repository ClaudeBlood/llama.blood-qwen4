// Inkling 2 kernels: normed block store, depth mix, loop control, and short convolutions.
// Algorithms ported from llama.cpp (MIT):
//   llama.cpp/src/models/inkling2.cpp
//   llama.cpp/src/models/inkling2-loop.cpp

constant uint ink_max_states = 6;
constant uint ink_max_queries = 4;

struct InkNormParams {
    uint n_rows, n_embd, src_stride, dst_stride;
    float eps;
};

struct InkMixParams {
    uint n_rows, n_embd, n_blocks, n_queries;
    uint row_stride, slot_stride;
    uint has_cur, n_gammas;
    float mix_eps, norm_eps;
};

static inline float ink_tg_sum(float v, threadgroup float *part, uint sg, uint lane, uint n_sg) {
    v = simd_sum(v);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float acc = lane < n_sg ? part[lane] : 0.0f;
        acc = simd_sum(acc);
        if (lane == 0) part[0] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return part[0];
}

static inline float3 ink_tg_sum3(float3 v, threadgroup float3 *part, uint sg, uint lane, uint n_sg) {
    v = simd_sum(v);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float3 acc = lane < n_sg ? part[lane] : float3(0.0f);
        acc = simd_sum(acc);
        if (lane == 0) part[0] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return part[0];
}

// Unweighted RMSNorm store: out[r, d] = rms_norm(x[r, d], eps).
// Supports strided source/dest rows (in f32 elements, multiples of 4).
// Grid: [n_rows, 1, 1], threads: [nt, 1, 1] (nt <= 256, multiple of 32).
kernel void ink_norm_store(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant InkNormParams &p [[buffer(2)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tpitg [[thread_position_in_threadgroup]],
    uint ntg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8];
    const uint row = tgpig, t = tpitg, nt = ntg, n_sg = (nt + 31) / 32;
    const uint n4 = p.n_embd / 4;
    device const float4 *xr = ((device const float4 *)x) + ulong(row) * (p.src_stride / 4);
    device float4 *yr = ((device float4 *)out) + ulong(row) * (p.dst_stride / 4);

    float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f);
    float sum = 0.0f;
    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        const float4 v = xr[i];
        if (k == 0) r0 = v;
        else if (k == 1) r1 = v;
        else if (k == 2) r2 = v;
        sum += dot(v, v);
    }
    const float tot = ink_tg_sum(sum, part, sg, lane, n_sg);
    const float inv = rsqrt(tot / float(p.n_embd) + p.eps);
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        const float4 v = (k == 0) ? r0 : ((k == 1) ? r1 : ((k == 2) ? r2 : xr[i]));
        yr[i] = v * inv;
    }
}

// Fast low-register depth mix for 1 query (plain or + weighted RMSNorm).
// Scalar dot accumulators (d0..d5), zero dynamic local arrays, single-pass cur norm.
// Grid: [n_rows, 1, 1], threads: [nt, 1, 1] (nt <= 256, multiple of 32).
template<bool DO_NORM>
kernel void ink_mix1_t(
    device const float *blocks_norm [[buffer(0)]],
    device const float *cur [[buffer(1)]],
    device const float *query [[buffer(2)]],
    device const float *gamma [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant InkMixParams &p [[buffer(5)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tpitg [[thread_position_in_threadgroup]],
    uint ntg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8][8]; // [sg][0..5 = dots, 6 = csq]
    threadgroup float tg_w[ink_max_states];

    const uint row = tgpig, t = tpitg, nt = ntg, n_sg = (nt + 31) / 32;
    const uint n4 = p.n_embd / 4;
    const uint n_blk = p.n_blocks;
    const bool has_cur = (p.has_cur != 0);
    const uint n_st = n_blk + (has_cur ? 1u : 0u);

    device const float4 *b0 = (device const float4 *)blocks_norm + ulong(row) * (p.row_stride / 4);
    const ulong slot4 = p.slot_stride / 4;
    device const float4 *b1 = b0 + slot4;
    device const float4 *b2 = b0 + 2 * slot4;
    device const float4 *b3 = b0 + 3 * slot4;
    device const float4 *b4 = b0 + 4 * slot4;
    device const float4 *b5 = b0 + 5 * slot4;
    device const float4 *cur4 = (device const float4 *)cur + ulong(row) * n4;
    device const float4 *q4 = (device const float4 *)query;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f;
    float dcur = 0.0f, csq = 0.0f;
    float4 c0 = float4(0.0f), c1 = float4(0.0f), c2 = float4(0.0f);

    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        const float4 qv = q4[i];
        if (n_blk > 0) d0 += dot(b0[i], qv);
        if (n_blk > 1) d1 += dot(b1[i], qv);
        if (n_blk > 2) d2 += dot(b2[i], qv);
        if (n_blk > 3) d3 += dot(b3[i], qv);
        if (n_blk > 4) d4 += dot(b4[i], qv);
        if (n_blk > 5) d5 += dot(b5[i], qv);
        if (has_cur) {
            const float4 cv = cur4[i];
            if (k == 0) c0 = cv;
            else if (k == 1) c1 = cv;
            else if (k == 2) c2 = cv;
            csq += dot(cv, cv);
            dcur += dot(cv, qv);
        }
    }

    const float4 s03 = simd_sum(float4(d0, d1, d2, d3));
    const float4 s4c = simd_sum(float4(d4, d5, dcur, csq));
    if (lane == 0) {
        part[sg][0] = s03.x; part[sg][1] = s03.y; part[sg][2] = s03.z; part[sg][3] = s03.w;
        part[sg][4] = s4c.x; part[sg][5] = s4c.y; part[sg][6] = s4c.z; part[sg][7] = s4c.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane == 0) {
        float tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint g = 0; g < n_sg; g++) {
            for (uint j = 0; j < 8; j++) tot[j] += part[g][j];
        }
        const float inv_cur = has_cur ? rsqrt(tot[7] / float(p.n_embd) + p.mix_eps) : 1.0f;
        const float inv_sqrt_d = rsqrt(float(p.n_embd));
        float sc[ink_max_states];
        float mx = -INFINITY;
        for (uint s = 0; s < n_blk; s++) {
            sc[s] = tot[s] * inv_sqrt_d;
            mx = max(mx, sc[s]);
        }
        if (has_cur) {
            sc[n_blk] = tot[6] * inv_cur * inv_sqrt_d;
            mx = max(mx, sc[n_blk]);
        }
        float esum = 0.0f;
        for (uint s = 0; s < n_st; s++) {
            sc[s] = exp(sc[s] - mx);
            esum += sc[s];
        }
        const float inv_e = 1.0f / esum;
        for (uint s = 0; s < n_blk; s++) tg_w[s] = sc[s] * inv_e;
        if (has_cur) tg_w[n_blk] = sc[n_blk] * inv_e * inv_cur;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float w0 = (n_blk > 0) ? tg_w[0] : 0.0f;
    const float w1 = (n_blk > 1) ? tg_w[1] : 0.0f;
    const float w2 = (n_blk > 2) ? tg_w[2] : 0.0f;
    const float w3 = (n_blk > 3) ? tg_w[3] : 0.0f;
    const float w4 = (n_blk > 4) ? tg_w[4] : 0.0f;
    const float w5 = (n_blk > 5) ? tg_w[5] : 0.0f;
    const float wc = has_cur ? tg_w[n_blk] : 0.0f;

    device float4 *yr = ((device float4 *)y) + ulong(row) * n4;
    if (!DO_NORM) {
        k = 0;
        for (uint i = t; i < n4; i += nt, k++) {
            float4 m = float4(0.0f);
            if (n_blk > 0) m = fma(b0[i], w0, m);
            if (n_blk > 1) m = fma(b1[i], w1, m);
            if (n_blk > 2) m = fma(b2[i], w2, m);
            if (n_blk > 3) m = fma(b3[i], w3, m);
            if (n_blk > 4) m = fma(b4[i], w4, m);
            if (n_blk > 5) m = fma(b5[i], w5, m);
            if (has_cur) {
                const float4 cv = (k == 0) ? c0 : ((k == 1) ? c1 : ((k == 2) ? c2 : cur4[i]));
                m = fma(cv, wc, m);
            }
            yr[i] = m;
        }
    } else {
        float4 m0 = float4(0.0f), m1 = float4(0.0f), m2 = float4(0.0f);
        float msq = 0.0f;
        k = 0;
        for (uint i = t; i < n4; i += nt, k++) {
            float4 m = float4(0.0f);
            if (n_blk > 0) m = fma(b0[i], w0, m);
            if (n_blk > 1) m = fma(b1[i], w1, m);
            if (n_blk > 2) m = fma(b2[i], w2, m);
            if (n_blk > 3) m = fma(b3[i], w3, m);
            if (n_blk > 4) m = fma(b4[i], w4, m);
            if (n_blk > 5) m = fma(b5[i], w5, m);
            if (has_cur) {
                const float4 cv = (k == 0) ? c0 : ((k == 1) ? c1 : ((k == 2) ? c2 : cur4[i]));
                m = fma(cv, wc, m);
            }
            if (k == 0) m0 = m;
            else if (k == 1) m1 = m;
            else if (k == 2) m2 = m;
            msq += dot(m, m);
        }
        const float tot_sq = ink_tg_sum(msq, part[0], sg, lane, n_sg);
        const float inv = rsqrt(tot_sq / float(p.n_embd) + p.norm_eps);
        device const float4 *gr = (device const float4 *)gamma;
        k = 0;
        for (uint i = t; i < n4; i += nt, k++) {
            float4 m;
            if (k == 0) m = m0;
            else if (k == 1) m = m1;
            else if (k == 2) m = m2;
            else {
                m = float4(0.0f);
                if (n_blk > 0) m = fma(b0[i], w0, m);
                if (n_blk > 1) m = fma(b1[i], w1, m);
                if (n_blk > 2) m = fma(b2[i], w2, m);
                if (n_blk > 3) m = fma(b3[i], w3, m);
                if (n_blk > 4) m = fma(b4[i], w4, m);
                if (n_blk > 5) m = fma(b5[i], w5, m);
                if (has_cur) m = fma(cur4[i], wc, m);
            }
            yr[i] = m * inv * gr[i];
        }
    }
}

template [[host_name("ink_mix_q1")]] kernel void ink_mix1_t<false>(
    device const float *, device const float *, device const float *, device const float *,
    device float *, constant InkMixParams &, uint, uint, uint, uint, uint);
template [[host_name("ink_mix_norm_q1")]] kernel void ink_mix1_t<true>(
    device const float *, device const float *, device const float *, device const float *,
    device float *, constant InkMixParams &, uint, uint, uint, uint, uint);

// Fast templated depth mix for 2, 3, or 4 queries (plain or + weighted RMSNorm).
// Grid: [n_rows, 1, 1], threads: [nt, 1, 1] (nt <= 256, multiple of 32).
template<uint NQ, bool DO_NORM>
kernel void ink_mix_t(
    device const float *blocks_norm [[buffer(0)]],
    device const float *cur [[buffer(1)]],
    device const float *query [[buffer(2)]],
    device const float *gamma [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant InkMixParams &p [[buffer(5)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tpitg [[thread_position_in_threadgroup]],
    uint ntg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part_sq[8];
    threadgroup float4 part4[8][ink_max_states];
    threadgroup float tg_w[NQ][ink_max_states];

    const uint row = tgpig, t = tpitg, nt = ntg, n_sg = (nt + 31) / 32;
    const uint n4 = p.n_embd / 4;
    const uint n_blk = p.n_blocks;
    const bool has_cur = (p.has_cur != 0);
    const uint n_st = n_blk + (has_cur ? 1u : 0u);

    device const float4 *blk4 = (device const float4 *)blocks_norm + ulong(row) * (p.row_stride / 4);
    const ulong slot4 = p.slot_stride / 4;
    device const float4 *cur4 = (device const float4 *)cur + ulong(row) * n4;
    device const float4 *q4 = (device const float4 *)query;

    float4 d0 = float4(0.0f), d1 = float4(0.0f), d2 = float4(0.0f);
    float4 d3 = float4(0.0f), d4 = float4(0.0f), d5 = float4(0.0f);
    float4 dcur = float4(0.0f);
    float4 c0 = float4(0.0f), c1 = float4(0.0f), c2 = float4(0.0f);
    float csq = 0.0f;

    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        const float4 qv0 = q4[i];
        const float4 qv1 = (NQ > 1) ? q4[n4 + i] : float4(0.0f);
        const float4 qv2 = (NQ > 2) ? q4[2 * n4 + i] : float4(0.0f);
        const float4 qv3 = (NQ > 3) ? q4[3 * n4 + i] : float4(0.0f);

        if (n_blk > 0) { const float4 sv = blk4[i]; d0.x += dot(sv, qv0); if (NQ > 1) d0.y += dot(sv, qv1); if (NQ > 2) d0.z += dot(sv, qv2); if (NQ > 3) d0.w += dot(sv, qv3); }
        if (n_blk > 1) { const float4 sv = blk4[slot4 + i]; d1.x += dot(sv, qv0); if (NQ > 1) d1.y += dot(sv, qv1); if (NQ > 2) d1.z += dot(sv, qv2); if (NQ > 3) d1.w += dot(sv, qv3); }
        if (n_blk > 2) { const float4 sv = blk4[2 * slot4 + i]; d2.x += dot(sv, qv0); if (NQ > 1) d2.y += dot(sv, qv1); if (NQ > 2) d2.z += dot(sv, qv2); if (NQ > 3) d2.w += dot(sv, qv3); }
        if (n_blk > 3) { const float4 sv = blk4[3 * slot4 + i]; d3.x += dot(sv, qv0); if (NQ > 1) d3.y += dot(sv, qv1); if (NQ > 2) d3.z += dot(sv, qv2); if (NQ > 3) d3.w += dot(sv, qv3); }
        if (n_blk > 4) { const float4 sv = blk4[4 * slot4 + i]; d4.x += dot(sv, qv0); if (NQ > 1) d4.y += dot(sv, qv1); if (NQ > 2) d4.z += dot(sv, qv2); if (NQ > 3) d4.w += dot(sv, qv3); }
        if (n_blk > 5) { const float4 sv = blk4[5 * slot4 + i]; d5.x += dot(sv, qv0); if (NQ > 1) d5.y += dot(sv, qv1); if (NQ > 2) d5.z += dot(sv, qv2); if (NQ > 3) d5.w += dot(sv, qv3); }
        if (has_cur) {
            const float4 cv = cur4[i];
            if (k == 0) c0 = cv;
            else if (k == 1) c1 = cv;
            else if (k == 2) c2 = cv;
            csq += dot(cv, cv);
            dcur.x += dot(cv, qv0);
            if (NQ > 1) dcur.y += dot(cv, qv1);
            if (NQ > 2) dcur.z += dot(cv, qv2);
            if (NQ > 3) dcur.w += dot(cv, qv3);
        }
    }

    if (n_blk > 0) { const float4 r = simd_sum(d0); if (lane == 0) part4[sg][0] = r; }
    if (n_blk > 1) { const float4 r = simd_sum(d1); if (lane == 0) part4[sg][1] = r; }
    if (n_blk > 2) { const float4 r = simd_sum(d2); if (lane == 0) part4[sg][2] = r; }
    if (n_blk > 3) { const float4 r = simd_sum(d3); if (lane == 0) part4[sg][3] = r; }
    if (n_blk > 4) { const float4 r = simd_sum(d4); if (lane == 0) part4[sg][4] = r; }
    if (n_blk > 5) { const float4 r = simd_sum(d5); if (lane == 0) part4[sg][5] = r; }
    if (has_cur) {
        const float4 r = simd_sum(dcur);
        const float rsq = simd_sum(csq);
        if (lane == 0) { part4[sg][n_blk] = r; part_sq[sg] = rsq; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane < NQ) {
        float inv_cur = 1.0f;
        if (has_cur) {
            float tot_sq = 0.0f;
            for (uint g = 0; g < n_sg; g++) tot_sq += part_sq[g];
            inv_cur = rsqrt(tot_sq / float(p.n_embd) + p.mix_eps);
        }
        const float inv_sqrt_d = rsqrt(float(p.n_embd));
        float sc[ink_max_states];
        float mx = -INFINITY;
        for (uint s = 0; s < n_st; s++) {
            float sum = 0.0f;
            for (uint g = 0; g < n_sg; g++) sum += part4[g][s][lane];
            if (has_cur && s == n_blk) sum *= inv_cur;
            sc[s] = sum * inv_sqrt_d;
            mx = max(mx, sc[s]);
        }
        float esum = 0.0f;
        for (uint s = 0; s < n_st; s++) {
            sc[s] = exp(sc[s] - mx);
            esum += sc[s];
        }
        const float inv_e = 1.0f / esum;
        for (uint s = 0; s < n_st; s++) {
            float w = sc[s] * inv_e;
            if (has_cur && s == n_blk) w *= inv_cur;
            tg_w[lane][s] = w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float4 *y4 = (device float4 *)y;
    const ulong q_stride4 = ulong(p.n_rows) * n4;
    const ulong r_off4 = ulong(row) * n4;

    if (!DO_NORM) {
        k = 0;
        for (uint i = t; i < n4; i += nt, k++) {
            float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
            for (uint s = 0; s < n_blk; s++) {
                const float4 sv = blk4[ulong(s) * slot4 + i];
                o0 = fma(sv, tg_w[0][s], o0);
                if (NQ > 1) o1 = fma(sv, tg_w[1][s], o1);
                if (NQ > 2) o2 = fma(sv, tg_w[2][s], o2);
                if (NQ > 3) o3 = fma(sv, tg_w[3][s], o3);
            }
            if (has_cur) {
                const float4 cv = (k == 0) ? c0 : ((k == 1) ? c1 : ((k == 2) ? c2 : cur4[i]));
                o0 = fma(cv, tg_w[0][n_blk], o0);
                if (NQ > 1) o1 = fma(cv, tg_w[1][n_blk], o1);
                if (NQ > 2) o2 = fma(cv, tg_w[2][n_blk], o2);
                if (NQ > 3) o3 = fma(cv, tg_w[3][n_blk], o3);
            }
            y4[r_off4 + i] = o0;
            if (NQ > 1) y4[q_stride4 + r_off4 + i] = o1;
            if (NQ > 2) y4[2 * q_stride4 + r_off4 + i] = o2;
            if (NQ > 3) y4[3 * q_stride4 + r_off4 + i] = o3;
        }
    } else {
        device const float4 *g4 = (device const float4 *)gamma;
        for (uint iq = 0; iq < NQ; iq++) {
            float4 m0 = float4(0.0f), m1 = float4(0.0f), m2 = float4(0.0f);
            float msq = 0.0f;
            k = 0;
            for (uint i = t; i < n4; i += nt, k++) {
                float4 m = float4(0.0f);
                for (uint s = 0; s < n_blk; s++) m = fma(blk4[ulong(s) * slot4 + i], tg_w[iq][s], m);
                if (has_cur) {
                    const float4 cv = (k == 0) ? c0 : ((k == 1) ? c1 : ((k == 2) ? c2 : cur4[i]));
                    m = fma(cv, tg_w[iq][n_blk], m);
                }
                if (k == 0) m0 = m;
                else if (k == 1) m1 = m;
                else if (k == 2) m2 = m;
                msq += dot(m, m);
            }
            const float tot = ink_tg_sum(msq, part_sq, sg, lane, n_sg);
            const float inv = rsqrt(tot / float(p.n_embd) + p.norm_eps);
            const uint g_idx = (p.n_gammas == 1) ? 0 : iq;
            device const float4 *gr = g4 + ulong(g_idx) * n4;
            device float4 *yr = y4 + ulong(iq) * q_stride4 + r_off4;
            k = 0;
            for (uint i = t; i < n4; i += nt, k++) {
                float4 m;
                if (k == 0) m = m0;
                else if (k == 1) m = m1;
                else if (k == 2) m = m2;
                else {
                    m = float4(0.0f);
                    for (uint s = 0; s < n_blk; s++) m = fma(blk4[ulong(s) * slot4 + i], tg_w[iq][s], m);
                    if (has_cur) m = fma(cur4[i], tg_w[iq][n_blk], m);
                }
                yr[i] = m * inv * gr[i];
            }
        }
    }
}

template [[host_name("ink_mix_q2")]] kernel void ink_mix_t<2, false>(
    device const float *, device const float *, device const float *, device const float *,
    device float *, constant InkMixParams &, uint, uint, uint, uint, uint);
template [[host_name("ink_mix_q3")]] kernel void ink_mix_t<3, false>(
    device const float *, device const float *, device const float *, device const float *,
    device float *, constant InkMixParams &, uint, uint, uint, uint, uint);
template [[host_name("ink_mix_q4")]] kernel void ink_mix_t<4, false>(
    device const float *, device const float *, device const float *, device const float *,
    device float *, constant InkMixParams &, uint, uint, uint, uint, uint);
template [[host_name("ink_mix_norm_q3")]] kernel void ink_mix_t<3, true>(
    device const float *, device const float *, device const float *, device const float *,
    device float *, constant InkMixParams &, uint, uint, uint, uint, uint);
template [[host_name("ink_mix_norm_q4")]] kernel void ink_mix_t<4, true>(
    device const float *, device const float *, device const float *, device const float *,
    device float *, constant InkMixParams &, uint, uint, uint, uint, uint);

// ============================================================================
// Short causal 4-tap convolutions (with optional per-head dynamic taps & residual add)
// Ported from llama.cpp (MIT): llama.cpp/src/models/inkling2.cpp (convolve).
// ============================================================================

struct InkConvParams {
    uint n_rows, channels, n_heads;
    uint x_stride, y_stride, res_stride, taps_stride;
    uint add_res;
};

struct InkConvKvParams {
    uint n_rows, channels, n_heads;
    uint kx_stride, ky_stride, ktaps_stride;
    uint vx_stride, vy_stride, vtaps_stride;
};

struct InkConvRestoreParams {
    uint n_slots, kv_dim, n_embd, keep;
};

template<bool LOG_UNDO>
static inline void ink_conv_run(
    device const float *x,
    device const float *w,
    device const float *taps,
    device float *state,
    device const float *res,
    device float *y,
    device float *undo_log,
    uint n_rows, uint channels, uint n_heads,
    uint x_stride, uint y_stride, uint res_stride, uint taps_stride,
    bool add_res, uint c4)
{
    const uint c4_n = channels / 4;
    if (c4 >= c4_n) return;

    device const float4 *cw = ((device const float4 *)w) + ulong(c4) * 4;
    const float4 w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
    const float4 wt0 = float4(w0.x, w1.x, w2.x, w3.x);
    const float4 wt1 = float4(w0.y, w1.y, w2.y, w3.y);
    const float4 wt2 = float4(w0.z, w1.z, w2.z, w3.z);
    const float4 wt3 = float4(w0.w, w1.w, w2.w, w3.w);

    device float4 *cs4 = (device float4 *)state;
    float4 x0 = cs4[0 * c4_n + c4];
    float4 x1 = cs4[1 * c4_n + c4];
    float4 x2 = cs4[2 * c4_n + c4];

    if (LOG_UNDO) {
        device float4 *lg4 = (device float4 *)undo_log;
        lg4[0 * ulong(c4_n) + c4] = x0;
        lg4[1 * ulong(c4_n) + c4] = x1;
        lg4[2 * ulong(c4_n) + c4] = x2;
    }

    device const float4 *x4 = (device const float4 *)x;
    device const float4 *res4 = (device const float4 *)res;
    device const float4 *taps4 = (device const float4 *)taps;
    device float4 *y4 = (device float4 *)y;

    const uint xs4 = x_stride / 4;
    const uint ys4 = y_stride / 4;
    const uint rs4 = res_stride / 4;
    const uint ts4 = taps_stride / 4;
    const bool has_dyn = (n_heads > 0);
    const uint head = has_dyn ? ((c4 * 4) / (channels / n_heads)) : 0;
    const float inv_norm = has_dyn ? (1.0f / 3.0f) : rsqrt(5.0f);

    for (uint t = 0; t < n_rows; t++) {
        const float4 x3 = x4[ulong(t) * xs4 + c4];
        if (LOG_UNDO && t < 7u) {
            ((device float4 *)undo_log)[ulong(3u + t) * ulong(c4_n) + c4] = x3;
        }
        float4 out = fma(x0, wt0, fma(x1, wt1, fma(x2, wt2, x3 * wt3)));
        if (has_dyn) {
            const float4 dt = taps4[ulong(t) * ts4 + head];
            out = fma(x3, dt.x, fma(x2, dt.y, fma(x1, dt.z, fma(x0, dt.w, out))));
        }
        float4 val = (x3 + out) * inv_norm;
        if (add_res) val += res4[ulong(t) * rs4 + c4];
        y4[ulong(t) * ys4 + c4] = val;
        x0 = x1; x1 = x2; x2 = x3;
    }

    cs4[0 * c4_n + c4] = x0;
    cs4[1 * c4_n + c4] = x1;
    cs4[2 * c4_n + c4] = x2;
}

// Causal 4-tap short convolution with state update, optional per-head dynamic taps,
// and optional fused residual add (`y = res + conv(x)`).
// Grid: [(channels/4 + 31)/32, 1, 1], threads: [32, 1, 1].
kernel void ink_conv(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *taps [[buffer(2)]],
    device float *state [[buffer(3)]],
    device const float *res [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant InkConvParams &p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    ink_conv_run<false>(x, w, taps, state, res, y, state,
                        p.n_rows, p.channels, p.n_heads,
                        p.x_stride, p.y_stride, p.res_stride, p.taps_stride,
                        p.add_res != 0, gid);
}

// Causal 4-tap short convolution that also logs [old_state(3), x(0..min(n_rows,7)-1)] for undo.
kernel void ink_conv_log(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *taps [[buffer(2)]],
    device float *state [[buffer(3)]],
    device const float *res [[buffer(4)]],
    device float *y [[buffer(5)]],
    device float *undo_log [[buffer(6)]],
    constant InkConvParams &p [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    ink_conv_run<true>(x, w, taps, state, res, y, undo_log,
                       p.n_rows, p.channels, p.n_heads,
                       p.x_stride, p.y_stride, p.res_stride, p.taps_stride,
                       p.add_res != 0, gid);
}

// Fused K and V short convolutions in a single dispatch (SWA without taps or Full with taps).
// Grid: [(channels/4 + 31)/32, 2, 1], threads: [32, 1, 1].
kernel void ink_conv_kv(
    device const float *kx [[buffer(0)]],
    device const float *kw [[buffer(1)]],
    device const float *ktaps [[buffer(2)]],
    device float *kstate [[buffer(3)]],
    device float *ky [[buffer(4)]],
    device const float *vx [[buffer(5)]],
    device const float *vw [[buffer(6)]],
    device const float *vtaps [[buffer(7)]],
    device float *vstate [[buffer(8)]],
    device float *vy [[buffer(9)]],
    constant InkConvKvParams &p [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.y == 0) {
        ink_conv_run<false>(kx, kw, ktaps, kstate, kx, ky, kstate,
                            p.n_rows, p.channels, p.n_heads,
                            p.kx_stride, p.ky_stride, p.kx_stride, p.ktaps_stride,
                            false, gid.x);
    } else {
        ink_conv_run<false>(vx, vw, vtaps, vstate, vx, vy, vstate,
                            p.n_rows, p.channels, p.n_heads,
                            p.vx_stride, p.vy_stride, p.vx_stride, p.vtaps_stride,
                            false, gid.x);
    }
}

// Fused K and V short convolutions with undo logging of [old_state(3), x(0..min(n_rows,7)-1)].
kernel void ink_conv_kv_log(
    device const float *kx [[buffer(0)]],
    device const float *kw [[buffer(1)]],
    device const float *ktaps [[buffer(2)]],
    device float *kstate [[buffer(3)]],
    device float *ky [[buffer(4)]],
    device const float *vx [[buffer(5)]],
    device const float *vw [[buffer(6)]],
    device const float *vtaps [[buffer(7)]],
    device float *vstate [[buffer(8)]],
    device float *vy [[buffer(9)]],
    device float *kundo [[buffer(10)]],
    device float *vundo [[buffer(11)]],
    constant InkConvKvParams &p [[buffer(12)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.y == 0) {
        ink_conv_run<true>(kx, kw, ktaps, kstate, kx, ky, kundo,
                           p.n_rows, p.channels, p.n_heads,
                           p.kx_stride, p.ky_stride, p.kx_stride, p.ktaps_stride,
                           false, gid.x);
    } else {
        ink_conv_run<true>(vx, vw, vtaps, vstate, vx, vy, vundo,
                           p.n_rows, p.channels, p.n_heads,
                           p.vx_stride, p.vy_stride, p.vx_stride, p.vtaps_stride,
                           false, gid.x);
    }
}

// Rebuilds all 4 shortconv states of all slots from the undo log at offset `keep` (0..7).
// Grid: [((2*kv_dim/4 + 2*n_embd/4) + 255)/256, n_slots, 1], threads: [256, 1, 1].
kernel void ink_conv_restore(
    device const float *undo_buf [[buffer(0)]],
    device float *state_buf [[buffer(1)]],
    constant InkConvRestoreParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint slot = gid.y;
    if (slot >= p.n_slots) return;
    const uint kv4 = p.kv_dim / 4;
    const uint d4 = p.n_embd / 4;
    const uint total4 = 2 * kv4 + 2 * d4;
    const uint x = gid.x;
    if (x >= total4) return;
    const uint keep = p.keep;
    const ulong dst_slot = ulong(slot) * (3 * ulong(total4));
    const ulong src_slot = ulong(slot) * (10 * ulong(total4));
    uint c4_n, c4;
    ulong dst_conv, src_conv;
    if (x < kv4) {
        c4_n = kv4; c4 = x;
        dst_conv = 0; src_conv = 0;
    } else if (x < 2 * kv4) {
        c4_n = kv4; c4 = x - kv4;
        dst_conv = 3 * ulong(kv4); src_conv = 10 * ulong(kv4);
    } else if (x < 2 * kv4 + d4) {
        c4_n = d4; c4 = x - 2 * kv4;
        dst_conv = 6 * ulong(kv4); src_conv = 20 * ulong(kv4);
    } else {
        c4_n = d4; c4 = x - 2 * kv4 - d4;
        dst_conv = 6 * ulong(kv4) + 3 * ulong(d4); src_conv = 20 * ulong(kv4) + 10 * ulong(d4);
    }
    device const float4 *src4 = (device const float4 *)undo_buf + src_slot + src_conv;
    device float4 *dst4 = (device float4 *)state_buf + dst_slot + dst_conv;
    dst4[0 * ulong(c4_n) + c4] = src4[ulong(keep + 0) * ulong(c4_n) + c4];
    dst4[1 * ulong(c4_n) + c4] = src4[ulong(keep + 1) * ulong(c4_n) + c4];
    dst4[2 * ulong(c4_n) + c4] = src4[ulong(keep + 2) * ulong(c4_n) + c4];
}

// ============================================================================
// Loop control (`InkControl`) kernels — f32 and f16 weights, decode + prefill
// Ported from llama.cpp (MIT): llama.cpp/src/models/inkling2.cpp (control).
// ============================================================================

struct InkCastParams { uint count; };

struct InkCtrlParams {
    uint n_rows, n_embd, rank;
    float eps;
};

static inline float ink_tanh(float x) {
    return tanh(clamp(x, -20.0f, 20.0f));
}

static inline float4 ink_load4_f32(device const float *p) {
    return *(device const float4 *)p;
}

static inline float4 ink_load4_f16(device const half *p) {
    return float4(*(device const half4 *)p);
}

// One-time conversion of f32 weight buffers to f16 (4 elements per thread).
// Grid: [(count/4 + 255)/256, 1, 1], threads: [256, 1, 1] (handles tail if count % 4 != 0).
kernel void ink_f32_to_f16(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant InkCastParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint i4 = gid * 4;
    if (i4 + 4 <= p.count) {
        *(device half4 *)(dst + i4) = half4(*(device const float4 *)(src + i4));
    } else {
        for (uint i = i4; i < p.count; i++) dst[i] = half(src[i]);
    }
}

// Decode (n_rows == 1) fused RMSNorm + down projection:
//   g[r] = dot(rms(x, eps), down_L[r]) + dot(rms(msg, eps), down_R[r])
// 2 output rows per TG, 128 threads (4 simdgroups) -> 32 TGs for rank=64, low register pressure.
// Grid: [(rank + 1)/2, 1, 1], threads: [128, 1, 1].
template<typename W>
kernel void ink_ctrl_down_r1_t(
    device const float *x [[buffer(0)]],
    device const float *msg [[buffer(1)]],
    device const W *down [[buffer(2)]],
    device float *g_out [[buffer(3)]],
    constant InkCtrlParams &p [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tpitg [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 part_lr[4];
    threadgroup float2 part_sq[4];

    const uint r0 = tgpig * 2;
    if (r0 >= p.rank) return;
    const bool has1 = (r0 + 1 < p.rank);
    const uint n4 = p.n_embd / 4;
    const ulong row_el = ulong(p.n_embd) * 2;

    device const float4 *x4 = (device const float4 *)x;
    device const float4 *m4 = (device const float4 *)msg;
    device const W *w0_l = down + ulong(r0) * row_el;
    device const W *w0_r = w0_l + p.n_embd;
    device const W *w1_l = has1 ? (w0_l + row_el) : w0_l;
    device const W *w1_r = w1_l + p.n_embd;

    float l0 = 0.0f, r0a = 0.0f, l1 = 0.0f, r1a = 0.0f;
    float sq_x = 0.0f, sq_m = 0.0f;

    for (uint i = tpitg; i < n4; i += 128) {
        const float4 xv = x4[i];
        const float4 mv = m4[i];
        sq_x += dot(xv, xv);
        sq_m += dot(mv, mv);
        const uint off = i * 4;
        l0 += dot(xv, float4(*(device const vec<W, 4> *)(w0_l + off)));
        r0a += dot(mv, float4(*(device const vec<W, 4> *)(w0_r + off)));
        if (has1) {
            l1 += dot(xv, float4(*(device const vec<W, 4> *)(w1_l + off)));
            r1a += dot(mv, float4(*(device const vec<W, 4> *)(w1_r + off)));
        }
    }

    const float4 slr = simd_sum(float4(l0, r0a, l1, r1a));
    const float2 ssq = simd_sum(float2(sq_x, sq_m));
    if (lane == 0) {
        part_lr[sg] = slr;
        part_sq[sg] = ssq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane == 0) {
        const float4 lr = part_lr[0] + part_lr[1] + part_lr[2] + part_lr[3];
        const float2 sq = part_sq[0] + part_sq[1] + part_sq[2] + part_sq[3];
        const float inv_x = rsqrt(sq.x / float(p.n_embd) + p.eps);
        const float inv_m = rsqrt(sq.y / float(p.n_embd) + p.eps);
        g_out[r0] = lr.x * inv_x + lr.y * inv_m;
        if (has1) g_out[r0 + 1] = lr.z * inv_x + lr.w * inv_m;
    }
}

template [[host_name("ink_ctrl_down_r1_f32")]] kernel void ink_ctrl_down_r1_t<float>(
    device const float *, device const float *, device const float *, device float *,
    constant InkCtrlParams &, uint, uint, uint, uint);
template [[host_name("ink_ctrl_down_r1_f16")]] kernel void ink_ctrl_down_r1_t<half>(
    device const float *, device const float *, device const half *, device float *,
    constant InkCtrlParams &, uint, uint, uint, uint);

// Decode (n_rows == 1) fused gain + forget + tanh + control update:
//   y[d] = x[d] - tanh(dot(g, forget[d])) * x[d] + tanh(dot(g, gain[d])) * msg[d]
// 8 lanes per channel, 2 channels per 8-lane group -> 8 channels/SG, 32 channels/TG.
// Zero threadgroup memory, zero barriers.
// Grid: [(n_embd + 31)/32, 1, 1], threads: [32, 4, 1].
template<typename W>
kernel void ink_ctrl_apply_r1_t(
    device const float *x [[buffer(0)]],
    device const float *msg [[buffer(1)]],
    device const float *g [[buffer(2)]],
    device const W *gain [[buffer(3)]],
    device const W *forget [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant InkCtrlParams &p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]])
{
    const uint lane = tpitg.x;
    const uint sg = tpitg.y;
    const uint grp = lane >> 3;  // 0..3 within simdgroup
    const uint il = lane & 7u;   // 0..7 within 8-lane group
    const uint d0 = (tgpig.x * 4 + sg) * 8 + grp * 2;
    if (d0 >= p.n_embd) return;
    const bool has1 = (d0 + 1 < p.n_embd);

    device const W *gn0 = gain + ulong(d0) * p.rank;
    device const W *fg0 = forget + ulong(d0) * p.rank;
    device const W *gn1 = has1 ? (gn0 + p.rank) : gn0;
    device const W *fg1 = has1 ? (fg0 + p.rank) : fg0;

    float ag0 = 0.0f, af0 = 0.0f, ag1 = 0.0f, af1 = 0.0f;
    for (uint k = il * 8; k < p.rank; k += 64) {
        const float4 gv0 = *(device const float4 *)(g + k);
        const float4 gv1 = *(device const float4 *)(g + k + 4);
        ag0 += dot(gv0, float4(*(device const vec<W, 4> *)(gn0 + k)))
             + dot(gv1, float4(*(device const vec<W, 4> *)(gn0 + k + 4)));
        af0 += dot(gv0, float4(*(device const vec<W, 4> *)(fg0 + k)))
             + dot(gv1, float4(*(device const vec<W, 4> *)(fg0 + k + 4)));
        if (has1) {
            ag1 += dot(gv0, float4(*(device const vec<W, 4> *)(gn1 + k)))
                 + dot(gv1, float4(*(device const vec<W, 4> *)(gn1 + k + 4)));
            af1 += dot(gv0, float4(*(device const vec<W, 4> *)(fg1 + k)))
                 + dot(gv1, float4(*(device const vec<W, 4> *)(fg1 + k + 4)));
        }
    }

    ag0 += simd_shuffle_xor(ag0, 4); ag0 += simd_shuffle_xor(ag0, 2); ag0 += simd_shuffle_xor(ag0, 1);
    af0 += simd_shuffle_xor(af0, 4); af0 += simd_shuffle_xor(af0, 2); af0 += simd_shuffle_xor(af0, 1);
    if (has1) {
        ag1 += simd_shuffle_xor(ag1, 4); ag1 += simd_shuffle_xor(ag1, 2); ag1 += simd_shuffle_xor(ag1, 1);
        af1 += simd_shuffle_xor(af1, 4); af1 += simd_shuffle_xor(af1, 2); af1 += simd_shuffle_xor(af1, 1);
    }

    if (il == 0) {
        const float xv0 = x[d0], mv0 = msg[d0];
        y[d0] = xv0 - ink_tanh(af0) * xv0 + ink_tanh(ag0) * mv0;
        if (has1) {
            const float xv1 = x[d0 + 1], mv1 = msg[d0 + 1];
            y[d0 + 1] = xv1 - ink_tanh(af1) * xv1 + ink_tanh(ag1) * mv1;
        }
    }
}

template [[host_name("ink_ctrl_apply_r1_f32")]] kernel void ink_ctrl_apply_r1_t<float>(
    device const float *, device const float *, device const float *,
    device const float *, device const float *, device float *,
    constant InkCtrlParams &, uint2, uint2);
template [[host_name("ink_ctrl_apply_r1_f16")]] kernel void ink_ctrl_apply_r1_t<half>(
    device const float *, device const float *, device const float *,
    device const half *, device const half *, device float *,
    constant InkCtrlParams &, uint2, uint2);

// Prefill helper: compute per-row inverse RMS scales for x and msg into scales[row] = float2(inv_x, inv_m).
// Grid: [n_rows, 1, 1], threads: [nt, 1, 1] (nt <= 256, multiple of 32).
kernel void ink_ctrl_rms_scales(
    device const float *x [[buffer(0)]],
    device const float *msg [[buffer(1)]],
    device float2 *scales [[buffer(2)]],
    constant InkCtrlParams &p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tpitg [[thread_position_in_threadgroup]],
    uint ntg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 part[8];
    const uint row = tgpig, t = tpitg, nt = ntg, n_sg = (nt + 31) / 32;
    const uint n4 = p.n_embd / 4;
    device const float4 *x4 = (device const float4 *)x + ulong(row) * n4;
    device const float4 *m4 = (device const float4 *)msg + ulong(row) * n4;

    float2 sq = float2(0.0f);
    for (uint i = t; i < n4; i += nt) {
        const float4 xv = x4[i], mv = m4[i];
        sq.x += dot(xv, xv);
        sq.y += dot(mv, mv);
    }
    sq = simd_sum(sq);
    if (lane == 0) part[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 acc = lane < n_sg ? part[lane] : float2(0.0f);
        acc = simd_sum(acc);
        if (lane == 0) {
            scales[row] = float2(rsqrt(acc.x / float(p.n_embd) + p.eps),
                                 rsqrt(acc.y / float(p.n_embd) + p.eps));
        }
    }
}

// Prefill (n_rows >= 2) tiled simdgroup_float8x8 down projection:
//   g[row, r] = dot(x[row] * inv_x[row], down_L[r]) + dot(msg[row] * inv_m[row], down_R[r])
// Tile: BM=32 rows x BN=32 rank cols, BK=32, 4 simdgroups (128 threads, 2x2).
// Grid: [(rank + 31)/32, (n_rows + 31)/32, 1], threads: [32, 4, 1].
template<typename W>
kernel void ink_ctrl_down_mm_t(
    device const float *x [[buffer(0)]],
    device const float *msg [[buffer(1)]],
    device const float2 *scales [[buffer(2)]],
    device const W *down [[buffer(3)]],
    device float *g_out [[buffer(4)]],
    constant InkCtrlParams &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]])
{
    threadgroup float sh_a[32][36];
    threadgroup float sh_b[32][36];

    const uint lane = tpitg.x;
    const uint sg = tpitg.y;
    const uint tid = sg * 32 + lane;
    const uint n0 = tgpig.x * 32;
    const uint m0 = tgpig.y * 32;
    const uint sg_m = (sg >> 1) * 16;
    const uint sg_n = (sg & 1u) * 16;
    const ulong row_el = ulong(p.n_embd) * 2;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint lr = tid >> 3;       // 0..15 (2 rows per iter -> 32 rows)
    const uint lc = (tid & 7u) * 4; // 0, 4, ..., 28

    // Pass 0: x * inv_x @ down_L^T; Pass 1: msg * inv_m @ down_R^T
    for (uint half_idx = 0; half_idx < 2; half_idx++) {
        device const float *src = (half_idx == 0) ? x : msg;
        const uint w_col_off = (half_idx == 0) ? 0 : p.n_embd;

        for (uint k0 = 0; k0 < p.n_embd; k0 += 32) {
            for (uint u = 0; u < 2; u++) {
                const uint r = lr + u * 16;
                const uint gr = m0 + r;
                float4 av = float4(0.0f);
                if (gr < p.n_rows && k0 + lc < p.n_embd) {
                    const float sc = (half_idx == 0) ? scales[gr].x : scales[gr].y;
                    av = (*(device const float4 *)(src + ulong(gr) * p.n_embd + k0 + lc)) * sc;
                }
                *(threadgroup float4 *)(&sh_a[r][lc]) = av;

                const uint gn = n0 + r;
                float4 bv = float4(0.0f);
                if (gn < p.rank && k0 + lc < p.n_embd) {
                    bv = float4(*(device const vec<W, 4> *)(down + ulong(gn) * row_el + w_col_off + k0 + lc));
                }
                *(threadgroup float4 *)(&sh_b[r][lc]) = bv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 ma0, ma1, mb0, mb1;
                simdgroup_load(ma0, &sh_a[sg_m + 0][kk], 36, ulong2(0), false);
                simdgroup_load(ma1, &sh_a[sg_m + 8][kk], 36, ulong2(0), false);
                simdgroup_load(mb0, &sh_b[sg_n + 0][kk], 36, ulong2(0), true);
                simdgroup_load(mb1, &sh_b[sg_n + 8][kk], 36, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(acc[0][0], &sh_a[sg_m + 0][sg_n + 0], 36);
    simdgroup_store(acc[0][1], &sh_a[sg_m + 0][sg_n + 8], 36);
    simdgroup_store(acc[1][0], &sh_a[sg_m + 8][sg_n + 0], 36);
    simdgroup_store(acc[1][1], &sh_a[sg_m + 8][sg_n + 8], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint u = 0; u < 2; u++) {
        const uint r = lr + u * 16;
        const uint gr = m0 + r;
        if (gr < p.n_rows && n0 + lc < p.rank) {
            *(device float4 *)(g_out + ulong(gr) * p.rank + n0 + lc) = *(threadgroup float4 *)(&sh_a[r][lc]);
        }
    }
}

template [[host_name("ink_ctrl_down_mm_f32")]] kernel void ink_ctrl_down_mm_t<float>(
    device const float *, device const float *, device const float2 *,
    device const float *, device float *, constant InkCtrlParams &, uint2, uint2);
template [[host_name("ink_ctrl_down_mm_f16")]] kernel void ink_ctrl_down_mm_t<half>(
    device const float *, device const float *, device const float2 *,
    device const half *, device float *, constant InkCtrlParams &, uint2, uint2);

// Prefill (n_rows >= 2) fused simdgroup_float8x8 gain + forget + tanh + control update:
//   y[row, d] = x[row, d] - tanh((g @ forget^T)[row, d]) * x[row, d] + tanh((g @ gain^T)[row, d]) * msg[row, d]
// Tile: BM=32 rows x BN=32 channels, BK=32 over rank, 4 simdgroups (128 threads, 2x2).
// Grid: [(n_embd + 31)/32, (n_rows + 31)/32, 1], threads: [32, 4, 1].
template<typename W>
kernel void ink_ctrl_apply_mm_t(
    device const float *x [[buffer(0)]],
    device const float *msg [[buffer(1)]],
    device const float *g [[buffer(2)]],
    device const W *gain [[buffer(3)]],
    device const W *forget [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant InkCtrlParams &p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]])
{
    threadgroup float sh_a[32][36];
    threadgroup float sh_b[32][36];

    const uint lane = tpitg.x;
    const uint sg = tpitg.y;
    const uint tid = sg * 32 + lane;
    const uint n0 = tgpig.x * 32;
    const uint m0 = tgpig.y * 32;
    const uint sg_m = (sg >> 1) * 16;
    const uint sg_n = (sg & 1u) * 16;

    simdgroup_float8x8 acc_g[2][2], acc_f[2][2];
    for (uint i = 0; i < 2; i++) {
        for (uint j = 0; j < 2; j++) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_f[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint lr = tid >> 3;
    const uint lc = (tid & 7u) * 4;

    for (uint k0 = 0; k0 < p.rank; k0 += 32) {
        for (uint u = 0; u < 2; u++) {
            const uint r = lr + u * 16;
            const uint gr = m0 + r;
            float4 av = float4(0.0f);
            if (gr < p.n_rows && k0 + lc < p.rank) {
                av = *(device const float4 *)(g + ulong(gr) * p.rank + k0 + lc);
            }
            *(threadgroup float4 *)(&sh_a[r][lc]) = av;

            const uint gn = n0 + r;
            float4 bv = float4(0.0f);
            if (gn < p.n_embd && k0 + lc < p.rank) {
                bv = float4(*(device const vec<W, 4> *)(gain + ulong(gn) * p.rank + k0 + lc));
            }
            *(threadgroup float4 *)(&sh_b[r][lc]) = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &sh_a[sg_m + 0][kk], 36, ulong2(0), false);
            simdgroup_load(ma1, &sh_a[sg_m + 8][kk], 36, ulong2(0), false);
            simdgroup_load(mb0, &sh_b[sg_n + 0][kk], 36, ulong2(0), true);
            simdgroup_load(mb1, &sh_b[sg_n + 8][kk], 36, ulong2(0), true);
            simdgroup_multiply_accumulate(acc_g[0][0], ma0, mb0, acc_g[0][0]);
            simdgroup_multiply_accumulate(acc_g[0][1], ma0, mb1, acc_g[0][1]);
            simdgroup_multiply_accumulate(acc_g[1][0], ma1, mb0, acc_g[1][0]);
            simdgroup_multiply_accumulate(acc_g[1][1], ma1, mb1, acc_g[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = 0; u < 2; u++) {
            const uint r = lr + u * 16;
            const uint gn = n0 + r;
            float4 bv = float4(0.0f);
            if (gn < p.n_embd && k0 + lc < p.rank) {
                bv = float4(*(device const vec<W, 4> *)(forget + ulong(gn) * p.rank + k0 + lc));
            }
            *(threadgroup float4 *)(&sh_b[r][lc]) = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &sh_a[sg_m + 0][kk], 36, ulong2(0), false);
            simdgroup_load(ma1, &sh_a[sg_m + 8][kk], 36, ulong2(0), false);
            simdgroup_load(mb0, &sh_b[sg_n + 0][kk], 36, ulong2(0), true);
            simdgroup_load(mb1, &sh_b[sg_n + 8][kk], 36, ulong2(0), true);
            simdgroup_multiply_accumulate(acc_f[0][0], ma0, mb0, acc_f[0][0]);
            simdgroup_multiply_accumulate(acc_f[0][1], ma0, mb1, acc_f[0][1]);
            simdgroup_multiply_accumulate(acc_f[1][0], ma1, mb0, acc_f[1][0]);
            simdgroup_multiply_accumulate(acc_f[1][1], ma1, mb1, acc_f[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc_g[0][0], &sh_a[sg_m + 0][sg_n + 0], 36);
    simdgroup_store(acc_g[0][1], &sh_a[sg_m + 0][sg_n + 8], 36);
    simdgroup_store(acc_g[1][0], &sh_a[sg_m + 8][sg_n + 0], 36);
    simdgroup_store(acc_g[1][1], &sh_a[sg_m + 8][sg_n + 8], 36);
    simdgroup_store(acc_f[0][0], &sh_b[sg_m + 0][sg_n + 0], 36);
    simdgroup_store(acc_f[0][1], &sh_b[sg_m + 0][sg_n + 8], 36);
    simdgroup_store(acc_f[1][0], &sh_b[sg_m + 8][sg_n + 0], 36);
    simdgroup_store(acc_f[1][1], &sh_b[sg_m + 8][sg_n + 8], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint u = 0; u < 2; u++) {
        const uint r = lr + u * 16;
        const uint gr = m0 + r;
        if (gr < p.n_rows && n0 + lc < p.n_embd) {
            const ulong off = ulong(gr) * p.n_embd + n0 + lc;
            const float4 xv = *(device const float4 *)(x + off);
            const float4 mv = *(device const float4 *)(msg + off);
            const float4 gv = *(threadgroup float4 *)(&sh_a[r][lc]);
            const float4 fv = *(threadgroup float4 *)(&sh_b[r][lc]);
            const float4 gn = float4(ink_tanh(gv.x), ink_tanh(gv.y), ink_tanh(gv.z), ink_tanh(gv.w));
            const float4 fo = float4(ink_tanh(fv.x), ink_tanh(fv.y), ink_tanh(fv.z), ink_tanh(fv.w));
            *(device float4 *)(y + off) = xv - fo * xv + gn * mv;
        }
    }
}

template [[host_name("ink_ctrl_apply_mm_f32")]] kernel void ink_ctrl_apply_mm_t<float>(
    device const float *, device const float *, device const float *,
    device const float *, device const float *, device float *,
    constant InkCtrlParams &, uint2, uint2);
template [[host_name("ink_ctrl_apply_mm_f16")]] kernel void ink_ctrl_apply_mm_t<half>(
    device const float *, device const float *, device const float *,
    device const half *, device const half *, device float *,
    constant InkCtrlParams &, uint2, uint2);

// ============================================================================
// Fused multi-stream & QKV (mix + control + weighted RMSNorm) kernels
// ============================================================================

struct InkRmsWParams {
    uint n_rows, n_embd, n_streams;
    float eps;
};

struct InkCtrlQkvParams {
    uint n_rows, n_embd, rank, x_shared; // x_shared=1 for SWA (all 3 ctrls share c[0]); 0 for Full (c[0..2])
    float eps;
};

// Weighted RMSNorm over 1 or 3 streams [n_streams, n_rows, n_embd] with separate gamma buffers
// (pass same gamma for all 3 in SWA layers, 3 distinct gammas in Full layers).
// Grid: [n_rows, n_streams, 1], threads: [nt, 1, 1] (nt <= 256, multiple of 32).
kernel void ink_rms_norm_w(
    device const float *x [[buffer(0)]],
    device const float *g0 [[buffer(1)]],
    device const float *g1 [[buffer(2)]],
    device const float *g2 [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant InkRmsWParams &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]],
    uint2 ntg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8];
    const uint row = tgpig.x, st = tgpig.y, t = tpitg.x, nt = ntg.x, n_sg = (nt + 31) / 32;
    const uint n4 = p.n_embd / 4;
    const ulong off4 = (ulong(st) * p.n_rows + row) * n4;
    device const float4 *xr = ((device const float4 *)x) + off4;
    device const float4 *gr = (device const float4 *)((st == 0) ? g0 : ((st == 1) ? g1 : g2));
    device float4 *yr = ((device float4 *)out) + off4;

    float4 reg[4];
    float sum = 0.0f;
    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        const float4 v = xr[i];
        if (k < 4) reg[k] = v;
        sum += dot(v, v);
    }
    const float tot = ink_tg_sum(sum, part, sg, lane, n_sg);
    const float inv = rsqrt(tot / float(p.n_embd) + p.eps);
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        const float4 v = (k < 4) ? reg[k] : xr[i];
        yr[i] = v * inv * gr[i];
    }
}

// Fused depth mix (3 queries) + 3 separate weighted RMSNorms in one dispatch (Full layer pass 0).
// Single-pass cur norm + single-pass weighted sum + single float3 norm reduction (only 4 barriers total).
// Grid: [n_rows, 1, 1], threads: [nt, 1, 1] (nt <= 512, multiple of 32).
kernel void ink_mix_norm_qkv(
    device const float *blocks_norm [[buffer(0)]],
    device const float *cur [[buffer(1)]],
    device const float *query [[buffer(2)]],
    device const float *g0 [[buffer(3)]],
    device const float *g1 [[buffer(4)]],
    device const float *g2 [[buffer(5)]],
    device float *y [[buffer(6)]],
    constant InkMixParams &p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tpitg [[thread_position_in_threadgroup]],
    uint ntg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part_sq[8];
    threadgroup float3 part_msq[8];
    threadgroup float4 part4[8][ink_max_states];
    threadgroup float tg_w[3][ink_max_states];

    const uint row = tgpig, t = tpitg, nt = ntg, n_sg = (nt + 31) / 32;
    const uint n4 = p.n_embd / 4;
    const uint n_blk = p.n_blocks;
    const bool has_cur = (p.has_cur != 0);
    const uint n_st = n_blk + (has_cur ? 1u : 0u);

    device const float4 *blk4 = (device const float4 *)blocks_norm + ulong(row) * (p.row_stride / 4);
    const ulong slot4 = p.slot_stride / 4;
    device const float4 *cur4 = (device const float4 *)cur + ulong(row) * n4;
    device const float4 *q4 = (device const float4 *)query;
    device float4 *y4 = (device float4 *)y;

    float3 d0 = float3(0.0f), d1 = float3(0.0f), d2 = float3(0.0f);
    float3 d3 = float3(0.0f), d4 = float3(0.0f), d5 = float3(0.0f);
    float3 dcur = float3(0.0f);
    float4 c0 = float4(0.0f), c1 = float4(0.0f), c2 = float4(0.0f);
    float csq = 0.0f;

    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        const float4 qv0 = q4[i];
        const float4 qv1 = q4[n4 + i];
        const float4 qv2 = q4[2 * n4 + i];
        if (n_blk > 0) { const float4 sv = blk4[i]; d0 += float3(dot(sv, qv0), dot(sv, qv1), dot(sv, qv2)); }
        if (n_blk > 1) { const float4 sv = blk4[slot4 + i]; d1 += float3(dot(sv, qv0), dot(sv, qv1), dot(sv, qv2)); }
        if (n_blk > 2) { const float4 sv = blk4[2 * slot4 + i]; d2 += float3(dot(sv, qv0), dot(sv, qv1), dot(sv, qv2)); }
        if (n_blk > 3) { const float4 sv = blk4[3 * slot4 + i]; d3 += float3(dot(sv, qv0), dot(sv, qv1), dot(sv, qv2)); }
        if (n_blk > 4) { const float4 sv = blk4[4 * slot4 + i]; d4 += float3(dot(sv, qv0), dot(sv, qv1), dot(sv, qv2)); }
        if (n_blk > 5) { const float4 sv = blk4[5 * slot4 + i]; d5 += float3(dot(sv, qv0), dot(sv, qv1), dot(sv, qv2)); }
        if (has_cur) {
            const float4 cv = cur4[i];
            if (k == 0) c0 = cv;
            else if (k == 1) c1 = cv;
            else if (k == 2) c2 = cv;
            csq += dot(cv, cv);
            dcur += float3(dot(cv, qv0), dot(cv, qv1), dot(cv, qv2));
        }
    }

    if (n_blk > 0) { const float3 r = simd_sum(d0); if (lane == 0) part4[sg][0] = float4(r, 0.0f); }
    if (n_blk > 1) { const float3 r = simd_sum(d1); if (lane == 0) part4[sg][1] = float4(r, 0.0f); }
    if (n_blk > 2) { const float3 r = simd_sum(d2); if (lane == 0) part4[sg][2] = float4(r, 0.0f); }
    if (n_blk > 3) { const float3 r = simd_sum(d3); if (lane == 0) part4[sg][3] = float4(r, 0.0f); }
    if (n_blk > 4) { const float3 r = simd_sum(d4); if (lane == 0) part4[sg][4] = float4(r, 0.0f); }
    if (n_blk > 5) { const float3 r = simd_sum(d5); if (lane == 0) part4[sg][5] = float4(r, 0.0f); }
    if (has_cur) {
        const float3 r = simd_sum(dcur);
        const float rsq = simd_sum(csq);
        if (lane == 0) { part4[sg][n_blk] = float4(r, 0.0f); part_sq[sg] = rsq; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane < 3) {
        float inv_cur = 1.0f;
        if (has_cur) {
            float tot_sq = 0.0f;
            for (uint g = 0; g < n_sg; g++) tot_sq += part_sq[g];
            inv_cur = rsqrt(tot_sq / float(p.n_embd) + p.mix_eps);
        }
        const float inv_sqrt_d = rsqrt(float(p.n_embd));
        float sc[ink_max_states];
        float mx = -INFINITY;
        for (uint s = 0; s < n_st; s++) {
            float sum = 0.0f;
            for (uint g = 0; g < n_sg; g++) sum += part4[g][s][lane];
            if (has_cur && s == n_blk) sum *= inv_cur;
            sc[s] = sum * inv_sqrt_d;
            mx = max(mx, sc[s]);
        }
        float esum = 0.0f;
        for (uint s = 0; s < n_st; s++) {
            sc[s] = exp(sc[s] - mx);
            esum += sc[s];
        }
        const float inv_e = 1.0f / esum;
        for (uint s = 0; s < n_st; s++) {
            float w = sc[s] * inv_e;
            if (has_cur && s == n_blk) w *= inv_cur;
            tg_w[lane][s] = w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Single pass computing all 3 mixed outputs + their 3 sums of squares simultaneously!
    float4 o0a = float4(0.0f), o1a = float4(0.0f), o2a = float4(0.0f);
    float4 o0b = float4(0.0f), o1b = float4(0.0f), o2b = float4(0.0f);
    float3 msq = float3(0.0f);
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 m0 = float4(0.0f), m1 = float4(0.0f), m2 = float4(0.0f);
        for (uint s = 0; s < n_blk; s++) {
            const float4 sv = blk4[ulong(s) * slot4 + i];
            m0 = fma(sv, tg_w[0][s], m0);
            m1 = fma(sv, tg_w[1][s], m1);
            m2 = fma(sv, tg_w[2][s], m2);
        }
        if (has_cur) {
            const float4 cv = (k == 0) ? c0 : ((k == 1) ? c1 : ((k == 2) ? c2 : cur4[i]));
            m0 = fma(cv, tg_w[0][n_blk], m0);
            m1 = fma(cv, tg_w[1][n_blk], m1);
            m2 = fma(cv, tg_w[2][n_blk], m2);
        }
        if (k == 0) { o0a = m0; o1a = m1; o2a = m2; }
        else if (k == 1) { o0b = m0; o1b = m1; o2b = m2; }
        msq.x += dot(m0, m0);
        msq.y += dot(m1, m1);
        msq.z += dot(m2, m2);
    }

    const float3 tot_msq = ink_tg_sum3(msq, part_msq, sg, lane, n_sg);
    const float inv0 = rsqrt(tot_msq.x / float(p.n_embd) + p.norm_eps);
    const float inv1 = rsqrt(tot_msq.y / float(p.n_embd) + p.norm_eps);
    const float inv2 = rsqrt(tot_msq.z / float(p.n_embd) + p.norm_eps);

    const ulong q_stride4 = ulong(p.n_rows) * n4;
    const ulong r_off4 = ulong(row) * n4;
    device const float4 *g0_4 = (device const float4 *)g0;
    device const float4 *g1_4 = (device const float4 *)g1;
    device const float4 *g2_4 = (device const float4 *)g2;
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 m0, m1, m2;
        if (k == 0) { m0 = o0a; m1 = o1a; m2 = o2a; }
        else if (k == 1) { m0 = o0b; m1 = o1b; m2 = o2b; }
        else {
            m0 = float4(0.0f); m1 = float4(0.0f); m2 = float4(0.0f);
            for (uint s = 0; s < n_blk; s++) {
                const float4 sv = blk4[ulong(s) * slot4 + i];
                m0 = fma(sv, tg_w[0][s], m0);
                m1 = fma(sv, tg_w[1][s], m1);
                m2 = fma(sv, tg_w[2][s], m2);
            }
            if (has_cur) {
                const float4 cv = cur4[i];
                m0 = fma(cv, tg_w[0][n_blk], m0);
                m1 = fma(cv, tg_w[1][n_blk], m1);
                m2 = fma(cv, tg_w[2][n_blk], m2);
            }
        }
        y4[r_off4 + i]                 = m0 * inv0 * g0_4[i];
        y4[q_stride4 + r_off4 + i]     = m1 * inv1 * g1_4[i];
        y4[2 * q_stride4 + r_off4 + i] = m2 * inv2 * g2_4[i];
    }
}

// Prefill helper fused with InkMix: runs depth mix (nq = 1 or 3) AND computes per-row
// inv RMS scales float2(inv_c, inv_msg) for n_ctrl controllers (1 for FFN, 3 for QKV).
// Eliminates a separate ink_ctrl_rms_scales dispatch and barrier.
// Grid: [n_rows, 1, 1], threads: [nt, 1, 1] (nt <= 256, multiple of 32).
kernel void ink_mix_ctrl_prep(
    device const float *blocks_norm [[buffer(0)]],
    device const float *cur [[buffer(1)]],
    device const float *query [[buffer(2)]],
    device const float *msgs [[buffer(3)]],
    device float *c_out [[buffer(4)]],
    device float2 *scales [[buffer(5)]],
    constant InkMixParams &p [[buffer(6)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tpitg [[thread_position_in_threadgroup]],
    uint ntg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[8];
    threadgroup float4 part4[8][ink_max_states];
    threadgroup float tg_w[3][ink_max_states];

    const uint row = tgpig, t = tpitg, nt = ntg, n_sg = (nt + 31) / 32;
    const uint n4 = p.n_embd / 4;
    const uint n_st = p.n_blocks + p.has_cur;
    const uint nq = p.n_queries;     // 1 (FFN or SWA QKV) or 3 (Full QKV)
    const uint n_ctrl = p.n_gammas;  // 1 (FFN) or 3 (QKV)

    device const float4 *blk4 = (device const float4 *)blocks_norm + ulong(row) * (p.row_stride / 4);
    const ulong slot4 = p.slot_stride / 4;
    device const float4 *cur4 = (device const float4 *)cur + ulong(row) * n4;
    device const float4 *q4 = (device const float4 *)query;
    device const float4 *msg4 = (device const float4 *)msgs;
    device float4 *y4 = (device float4 *)c_out;

    float4 cur_reg[4];
    float inv_cur = 1.0f;
    if (p.has_cur != 0) {
        float csq = 0.0f;
        uint k = 0;
        for (uint i = t; i < n4; i += nt, k++) {
            const float4 v = cur4[i];
            if (k < 4) cur_reg[k] = v;
            csq += dot(v, v);
        }
        const float tot = ink_tg_sum(csq, part, sg, lane, n_sg);
        inv_cur = rsqrt(tot / float(p.n_embd) + p.mix_eps);
        for (uint j = 0; j < 4; j++) cur_reg[j] *= inv_cur;
    }

    for (uint s = 0; s < n_st; s++) {
        const bool is_cur = (p.has_cur != 0 && s == p.n_blocks);
        device const float4 *st4 = blk4 + ulong(s) * slot4;
        float4 acc = float4(0.0f);
        uint k = 0;
        for (uint i = t; i < n4; i += nt, k++) {
            const float4 sv = is_cur ? ((k < 4) ? cur_reg[k] : cur4[i] * inv_cur) : st4[i];
            acc.x += dot(sv, q4[i]);
            if (nq > 1) acc.y += dot(sv, q4[n4 + i]);
            if (nq > 2) acc.z += dot(sv, q4[2 * n4 + i]);
        }
        acc = simd_sum(acc);
        if (lane == 0) part4[sg][s] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane < nq) {
        const float inv_sqrt_d = rsqrt(float(p.n_embd));
        float sc[ink_max_states];
        float mx = -INFINITY;
        for (uint s = 0; s < n_st; s++) {
            float sum = 0.0f;
            for (uint g = 0; g < n_sg; g++) sum += part4[g][s][lane];
            sc[s] = sum * inv_sqrt_d;
            mx = max(mx, sc[s]);
        }
        float esum = 0.0f;
        for (uint s = 0; s < n_st; s++) {
            sc[s] = exp(sc[s] - mx);
            esum += sc[s];
        }
        const float inv_e = 1.0f / esum;
        for (uint s = 0; s < n_st; s++) tg_w[lane][s] = sc[s] * inv_e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong q_stride4 = ulong(p.n_rows) * n4;
    const ulong r_off4 = ulong(row) * n4;
    float3 c_sq = float3(0.0f);
    float3 m_sq = float3(0.0f);
    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);
        for (uint s = 0; s < n_st; s++) {
            const bool is_cur = (p.has_cur != 0 && s == p.n_blocks);
            const float4 sv = is_cur ? ((k < 4) ? cur_reg[k] : cur4[i] * inv_cur) : blk4[ulong(s) * slot4 + i];
            o0 = fma(sv, tg_w[0][s], o0);
            if (nq > 1) o1 = fma(sv, tg_w[1][s], o1);
            if (nq > 2) o2 = fma(sv, tg_w[2][s], o2);
        }
        y4[r_off4 + i] = o0;
        c_sq.x += dot(o0, o0);
        if (nq > 1) { y4[q_stride4 + r_off4 + i] = o1; c_sq.y += dot(o1, o1); }
        if (nq > 2) { y4[2 * q_stride4 + r_off4 + i] = o2; c_sq.z += dot(o2, o2); }

        const float4 mv0 = msg4[r_off4 + i];
        m_sq.x += dot(mv0, mv0);
        if (n_ctrl > 1) {
            const float4 mv1 = msg4[q_stride4 + r_off4 + i];
            const float4 mv2 = msg4[2 * q_stride4 + r_off4 + i];
            m_sq.y += dot(mv1, mv1);
            m_sq.z += dot(mv2, mv2);
        }
    }

    const float4 sq0 = simd_sum(float4(c_sq.x, c_sq.y, c_sq.z, m_sq.x));
    const float4 sq1 = simd_sum(float4(m_sq.y, m_sq.z, 0.0f, 0.0f));
    if (lane == 0) {
        part4[sg][0] = sq0;
        part4[sg][1] = sq1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane == 0) {
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        for (uint g = 0; g < n_sg; g++) { a0 += part4[g][0]; a1 += part4[g][1]; }
        const float inv_d = 1.0f / float(p.n_embd);
        const float ic0 = rsqrt(a0.x * inv_d + p.mix_eps);
        const float im0 = rsqrt(a0.w * inv_d + p.mix_eps);
        scales[row] = float2(ic0, im0);
        if (n_ctrl > 1) {
            const float ic1 = (nq > 1) ? rsqrt(a0.y * inv_d + p.mix_eps) : ic0;
            const float ic2 = (nq > 2) ? rsqrt(a0.z * inv_d + p.mix_eps) : ic0;
            const float im1 = rsqrt(a1.x * inv_d + p.mix_eps);
            const float im2 = rsqrt(a1.y * inv_d + p.mix_eps);
            scales[ulong(p.n_rows) + row] = float2(ic1, im1);
            scales[2 * ulong(p.n_rows) + row] = float2(ic2, im2);
        }
    }
}

// Decode (n_rows == 1) 3-controller (Q, K, V) down projection in ONE dispatch.
// 4 output rows per TG, 128 threads, 8 elements/thread/iter (128-bit f16 loads).
// Grid: [(rank + 3)/4, 3, 1], threads: [128, 1, 1].
template<typename W>
kernel void ink_ctrl_down_qkv_r1_t(
    device const float *c [[buffer(0)]],
    device const float *msgs [[buffer(1)]],
    device const W *down0 [[buffer(2)]],
    device const W *down1 [[buffer(3)]],
    device const W *down2 [[buffer(4)]],
    device float *g_out [[buffer(5)]],
    constant InkCtrlQkvParams &p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 part_l[4];
    threadgroup float4 part_r[4];
    threadgroup float2 part_sq[4];

    const uint r0 = tgpig.x * 4;
    const uint ci = tgpig.y;
    if (r0 >= p.rank) return;
    const uint nr = min(4u, p.rank - r0);
    const uint n4 = p.n_embd / 4;
    const ulong row_el = ulong(p.n_embd) * 2;

    device const float4 *x4 = (device const float4 *)(c + (p.x_shared != 0 ? 0UL : ulong(ci) * p.n_embd));
    device const float4 *m4 = (device const float4 *)(msgs + ulong(ci) * p.n_embd);
    device const W *down = (ci == 0) ? down0 : ((ci == 1) ? down1 : down2);
    device const W *w_l[4];
    device const W *w_r[4];
    for (uint j = 0; j < 4; j++) {
        const uint rr = r0 + min(j, nr - 1);
        w_l[j] = down + ulong(rr) * row_el;
        w_r[j] = w_l[j] + p.n_embd;
    }

    float4 al = float4(0.0f), ar = float4(0.0f);
    float sq_x = 0.0f, sq_m = 0.0f;

    for (uint i = tpitg.x * 2; i < n4; i += 256) {
        const float4 xv0 = x4[i];
        const float4 mv0 = m4[i];
        sq_x += dot(xv0, xv0);
        sq_m += dot(mv0, mv0);
        const uint off0 = i * 4;
        const bool has_hi = (i + 1 < n4);
        const float4 xv1 = has_hi ? x4[i + 1] : float4(0.0f);
        const float4 mv1 = has_hi ? m4[i + 1] : float4(0.0f);
        if (has_hi) { sq_x += dot(xv1, xv1); sq_m += dot(mv1, mv1); }

        al.x += dot(xv0, float4(*(device const vec<W, 4> *)(w_l[0] + off0)));
        ar.x += dot(mv0, float4(*(device const vec<W, 4> *)(w_r[0] + off0)));
        al.y += dot(xv0, float4(*(device const vec<W, 4> *)(w_l[1] + off0)));
        ar.y += dot(mv0, float4(*(device const vec<W, 4> *)(w_r[1] + off0)));
        al.z += dot(xv0, float4(*(device const vec<W, 4> *)(w_l[2] + off0)));
        ar.z += dot(mv0, float4(*(device const vec<W, 4> *)(w_r[2] + off0)));
        al.w += dot(xv0, float4(*(device const vec<W, 4> *)(w_l[3] + off0)));
        ar.w += dot(mv0, float4(*(device const vec<W, 4> *)(w_r[3] + off0)));
        if (has_hi) {
            const uint off1 = off0 + 4;
            al.x += dot(xv1, float4(*(device const vec<W, 4> *)(w_l[0] + off1)));
            ar.x += dot(mv1, float4(*(device const vec<W, 4> *)(w_r[0] + off1)));
            al.y += dot(xv1, float4(*(device const vec<W, 4> *)(w_l[1] + off1)));
            ar.y += dot(mv1, float4(*(device const vec<W, 4> *)(w_r[1] + off1)));
            al.z += dot(xv1, float4(*(device const vec<W, 4> *)(w_l[2] + off1)));
            ar.z += dot(mv1, float4(*(device const vec<W, 4> *)(w_r[2] + off1)));
            al.w += dot(xv1, float4(*(device const vec<W, 4> *)(w_l[3] + off1)));
            ar.w += dot(mv1, float4(*(device const vec<W, 4> *)(w_r[3] + off1)));
        }
    }

    const float4 sl = simd_sum(al);
    const float4 sr = simd_sum(ar);
    const float2 ssq = simd_sum(float2(sq_x, sq_m));
    if (lane == 0) {
        part_l[sg] = sl;
        part_r[sg] = sr;
        part_sq[sg] = ssq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane == 0) {
        const float4 tl = part_l[0] + part_l[1] + part_l[2] + part_l[3];
        const float4 tr = part_r[0] + part_r[1] + part_r[2] + part_r[3];
        const float2 sq = part_sq[0] + part_sq[1] + part_sq[2] + part_sq[3];
        const float inv_x = rsqrt(sq.x / float(p.n_embd) + p.eps);
        const float inv_m = rsqrt(sq.y / float(p.n_embd) + p.eps);
        const float4 res = tl * inv_x + tr * inv_m;
        device float *gd = g_out + ulong(ci) * p.rank;
        gd[r0] = res.x;
        if (nr > 1) gd[r0 + 1] = res.y;
        if (nr > 2) gd[r0 + 2] = res.z;
        if (nr > 3) gd[r0 + 3] = res.w;
    }
}

template [[host_name("ink_ctrl_down_qkv_r1_f32")]] kernel void ink_ctrl_down_qkv_r1_t<float>(
    device const float *, device const float *,
    device const float *, device const float *, device const float *,
    device float *, constant InkCtrlQkvParams &, uint2, uint2, uint, uint);
template [[host_name("ink_ctrl_down_qkv_r1_f16")]] kernel void ink_ctrl_down_qkv_r1_t<half>(
    device const float *, device const float *,
    device const half *, device const half *, device const half *,
    device float *, constant InkCtrlQkvParams &, uint2, uint2, uint, uint);

// Decode (n_rows == 1) 3-controller (Q, K, V) gain + forget + tanh + update in ONE dispatch.
// Grid: [(n_embd + 31)/32, 3, 1], threads: [32, 4, 1].
template<typename W>
kernel void ink_ctrl_apply_qkv_r1_t(
    device const float *c [[buffer(0)]],
    device const float *msgs [[buffer(1)]],
    device const float *g_all [[buffer(2)]],
    device const W *gain0 [[buffer(3)]],
    device const W *forget0 [[buffer(4)]],
    device const W *gain1 [[buffer(5)]],
    device const W *forget1 [[buffer(6)]],
    device const W *gain2 [[buffer(7)]],
    device const W *forget2 [[buffer(8)]],
    device float *y_all [[buffer(9)]],
    constant InkCtrlQkvParams &p [[buffer(10)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]])
{
    const uint lane = tpitg.x;
    const uint sg = tpitg.y;
    const uint ci = tgpig.y;
    const uint grp = lane >> 3;
    const uint il = lane & 7u;
    const uint d0 = (tgpig.x * 4 + sg) * 8 + grp * 2;
    if (d0 >= p.n_embd) return;
    const bool has1 = (d0 + 1 < p.n_embd);

    device const float *x = c + (p.x_shared != 0 ? 0UL : ulong(ci) * p.n_embd);
    device const float *msg = msgs + ulong(ci) * p.n_embd;
    device const float *g = g_all + ulong(ci) * p.rank;
    device const W *gain = (ci == 0) ? gain0 : ((ci == 1) ? gain1 : gain2);
    device const W *forget = (ci == 0) ? forget0 : ((ci == 1) ? forget1 : forget2);
    device float *y = y_all + ulong(ci) * p.n_embd;

    device const W *gn0 = gain + ulong(d0) * p.rank;
    device const W *fg0 = forget + ulong(d0) * p.rank;
    device const W *gn1 = has1 ? (gn0 + p.rank) : gn0;
    device const W *fg1 = has1 ? (fg0 + p.rank) : fg0;

    float ag0 = 0.0f, af0 = 0.0f, ag1 = 0.0f, af1 = 0.0f;
    for (uint k = il * 8; k < p.rank; k += 64) {
        const float4 gv0 = *(device const float4 *)(g + k);
        const float4 gv1 = *(device const float4 *)(g + k + 4);
        ag0 += dot(gv0, float4(*(device const vec<W, 4> *)(gn0 + k)))
             + dot(gv1, float4(*(device const vec<W, 4> *)(gn0 + k + 4)));
        af0 += dot(gv0, float4(*(device const vec<W, 4> *)(fg0 + k)))
             + dot(gv1, float4(*(device const vec<W, 4> *)(fg0 + k + 4)));
        if (has1) {
            ag1 += dot(gv0, float4(*(device const vec<W, 4> *)(gn1 + k)))
                 + dot(gv1, float4(*(device const vec<W, 4> *)(gn1 + k + 4)));
            af1 += dot(gv0, float4(*(device const vec<W, 4> *)(fg1 + k)))
                 + dot(gv1, float4(*(device const vec<W, 4> *)(fg1 + k + 4)));
        }
    }

    ag0 += simd_shuffle_xor(ag0, 4); ag0 += simd_shuffle_xor(ag0, 2); ag0 += simd_shuffle_xor(ag0, 1);
    af0 += simd_shuffle_xor(af0, 4); af0 += simd_shuffle_xor(af0, 2); af0 += simd_shuffle_xor(af0, 1);
    if (has1) {
        ag1 += simd_shuffle_xor(ag1, 4); ag1 += simd_shuffle_xor(ag1, 2); ag1 += simd_shuffle_xor(ag1, 1);
        af1 += simd_shuffle_xor(af1, 4); af1 += simd_shuffle_xor(af1, 2); af1 += simd_shuffle_xor(af1, 1);
    }

    if (il == 0) {
        const float xv0 = x[d0], mv0 = msg[d0];
        y[d0] = xv0 - ink_tanh(af0) * xv0 + ink_tanh(ag0) * mv0;
        if (has1) {
            const float xv1 = x[d0 + 1], mv1 = msg[d0 + 1];
            y[d0 + 1] = xv1 - ink_tanh(af1) * xv1 + ink_tanh(ag1) * mv1;
        }
    }
}

template [[host_name("ink_ctrl_apply_qkv_r1_f32")]] kernel void ink_ctrl_apply_qkv_r1_t<float>(
    device const float *, device const float *, device const float *,
    device const float *, device const float *, device const float *,
    device const float *, device const float *, device const float *,
    device float *, constant InkCtrlQkvParams &, uint2, uint2);
template [[host_name("ink_ctrl_apply_qkv_r1_f16")]] kernel void ink_ctrl_apply_qkv_r1_t<half>(
    device const float *, device const float *, device const float *,
    device const half *, device const half *, device const half *,
    device const half *, device const half *, device const half *,
    device float *, constant InkCtrlQkvParams &, uint2, uint2);

// Prefill (n_rows >= 2) 3-controller (Q, K, V) tiled simdgroup_float8x8 down projection in ONE dispatch.
// Grid: [(rank + 31)/32, (n_rows + 31)/32, 3], threads: [32, 4, 1].
template<typename W>
kernel void ink_ctrl_down_qkv_mm_t(
    device const float *c [[buffer(0)]],
    device const float *msgs [[buffer(1)]],
    device const float2 *scales_all [[buffer(2)]],
    device const W *down0 [[buffer(3)]],
    device const W *down1 [[buffer(4)]],
    device const W *down2 [[buffer(5)]],
    device float *g_all [[buffer(6)]],
    constant InkCtrlQkvParams &p [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]])
{
    threadgroup float sh_a[32][36];
    threadgroup float sh_b[32][36];

    const uint lane = tpitg.x;
    const uint sg = tpitg.y;
    const uint tid = sg * 32 + lane;
    const uint n0 = tgpig.x * 32;
    const uint m0 = tgpig.y * 32;
    const uint ci = tgpig.z;
    const uint sg_m = (sg >> 1) * 16;
    const uint sg_n = (sg & 1u) * 16;
    const ulong row_el = ulong(p.n_embd) * 2;
    const ulong stream_el = ulong(p.n_rows) * p.n_embd;

    device const float *x = c + (p.x_shared != 0 ? 0UL : ulong(ci) * stream_el);
    device const float *msg = msgs + ulong(ci) * stream_el;
    device const float2 *scales = scales_all + ulong(ci) * p.n_rows;
    device const W *down = (ci == 0) ? down0 : ((ci == 1) ? down1 : down2);
    device float *g_out = g_all + ulong(ci) * p.n_rows * p.rank;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint lr = tid >> 3;
    const uint lc = (tid & 7u) * 4;

    for (uint half_idx = 0; half_idx < 2; half_idx++) {
        device const float *src = (half_idx == 0) ? x : msg;
        const uint w_col_off = (half_idx == 0) ? 0 : p.n_embd;
        for (uint k0 = 0; k0 < p.n_embd; k0 += 32) {
            for (uint u = 0; u < 2; u++) {
                const uint r = lr + u * 16;
                const uint gr = m0 + r;
                float4 av = float4(0.0f);
                if (gr < p.n_rows && k0 + lc < p.n_embd) {
                    const float sc = (half_idx == 0) ? scales[gr].x : scales[gr].y;
                    av = (*(device const float4 *)(src + ulong(gr) * p.n_embd + k0 + lc)) * sc;
                }
                *(threadgroup float4 *)(&sh_a[r][lc]) = av;

                const uint gn = n0 + r;
                float4 bv = float4(0.0f);
                if (gn < p.rank && k0 + lc < p.n_embd) {
                    bv = float4(*(device const vec<W, 4> *)(down + ulong(gn) * row_el + w_col_off + k0 + lc));
                }
                *(threadgroup float4 *)(&sh_b[r][lc]) = bv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 ma0, ma1, mb0, mb1;
                simdgroup_load(ma0, &sh_a[sg_m + 0][kk], 36, ulong2(0), false);
                simdgroup_load(ma1, &sh_a[sg_m + 8][kk], 36, ulong2(0), false);
                simdgroup_load(mb0, &sh_b[sg_n + 0][kk], 36, ulong2(0), true);
                simdgroup_load(mb1, &sh_b[sg_n + 8][kk], 36, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(acc[0][0], &sh_a[sg_m + 0][sg_n + 0], 36);
    simdgroup_store(acc[0][1], &sh_a[sg_m + 0][sg_n + 8], 36);
    simdgroup_store(acc[1][0], &sh_a[sg_m + 8][sg_n + 0], 36);
    simdgroup_store(acc[1][1], &sh_a[sg_m + 8][sg_n + 8], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint u = 0; u < 2; u++) {
        const uint r = lr + u * 16;
        const uint gr = m0 + r;
        if (gr < p.n_rows && n0 + lc < p.rank) {
            *(device float4 *)(g_out + ulong(gr) * p.rank + n0 + lc) = *(threadgroup float4 *)(&sh_a[r][lc]);
        }
    }
}

template [[host_name("ink_ctrl_down_qkv_mm_f32")]] kernel void ink_ctrl_down_qkv_mm_t<float>(
    device const float *, device const float *, device const float2 *,
    device const float *, device const float *, device const float *,
    device float *, constant InkCtrlQkvParams &, uint3, uint3);
template [[host_name("ink_ctrl_down_qkv_mm_f16")]] kernel void ink_ctrl_down_qkv_mm_t<half>(
    device const float *, device const float *, device const float2 *,
    device const half *, device const half *, device const half *,
    device float *, constant InkCtrlQkvParams &, uint3, uint3);

// Prefill (n_rows >= 2) 3-controller (Q, K, V) tiled simdgroup_float8x8 gain+forget+tanh+update in ONE dispatch.
// Grid: [(n_embd + 31)/32, (n_rows + 31)/32, 3], threads: [32, 4, 1].
template<typename W>
kernel void ink_ctrl_apply_qkv_mm_t(
    device const float *c [[buffer(0)]],
    device const float *msgs [[buffer(1)]],
    device const float *g_all [[buffer(2)]],
    device const W *gain0 [[buffer(3)]],
    device const W *forget0 [[buffer(4)]],
    device const W *gain1 [[buffer(5)]],
    device const W *forget1 [[buffer(6)]],
    device const W *gain2 [[buffer(7)]],
    device const W *forget2 [[buffer(8)]],
    device float *y_all [[buffer(9)]],
    constant InkCtrlQkvParams &p [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]])
{
    threadgroup float sh_a[32][36];
    threadgroup float sh_b[32][36];

    const uint lane = tpitg.x;
    const uint sg = tpitg.y;
    const uint tid = sg * 32 + lane;
    const uint n0 = tgpig.x * 32;
    const uint m0 = tgpig.y * 32;
    const uint ci = tgpig.z;
    const uint sg_m = (sg >> 1) * 16;
    const uint sg_n = (sg & 1u) * 16;
    const ulong stream_el = ulong(p.n_rows) * p.n_embd;

    device const float *x = c + (p.x_shared != 0 ? 0UL : ulong(ci) * stream_el);
    device const float *msg = msgs + ulong(ci) * stream_el;
    device const float *g = g_all + ulong(ci) * p.n_rows * p.rank;
    device const W *gain = (ci == 0) ? gain0 : ((ci == 1) ? gain1 : gain2);
    device const W *forget = (ci == 0) ? forget0 : ((ci == 1) ? forget1 : forget2);
    device float *y = y_all + ulong(ci) * stream_el;

    simdgroup_float8x8 acc_g[2][2], acc_f[2][2];
    for (uint i = 0; i < 2; i++) {
        for (uint j = 0; j < 2; j++) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_f[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint lr = tid >> 3;
    const uint lc = (tid & 7u) * 4;

    for (uint k0 = 0; k0 < p.rank; k0 += 32) {
        for (uint u = 0; u < 2; u++) {
            const uint r = lr + u * 16;
            const uint gr = m0 + r;
            float4 av = float4(0.0f);
            if (gr < p.n_rows && k0 + lc < p.rank) {
                av = *(device const float4 *)(g + ulong(gr) * p.rank + k0 + lc);
            }
            *(threadgroup float4 *)(&sh_a[r][lc]) = av;

            const uint gn = n0 + r;
            float4 bv = float4(0.0f);
            if (gn < p.n_embd && k0 + lc < p.rank) {
                bv = float4(*(device const vec<W, 4> *)(gain + ulong(gn) * p.rank + k0 + lc));
            }
            *(threadgroup float4 *)(&sh_b[r][lc]) = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &sh_a[sg_m + 0][kk], 36, ulong2(0), false);
            simdgroup_load(ma1, &sh_a[sg_m + 8][kk], 36, ulong2(0), false);
            simdgroup_load(mb0, &sh_b[sg_n + 0][kk], 36, ulong2(0), true);
            simdgroup_load(mb1, &sh_b[sg_n + 8][kk], 36, ulong2(0), true);
            simdgroup_multiply_accumulate(acc_g[0][0], ma0, mb0, acc_g[0][0]);
            simdgroup_multiply_accumulate(acc_g[0][1], ma0, mb1, acc_g[0][1]);
            simdgroup_multiply_accumulate(acc_g[1][0], ma1, mb0, acc_g[1][0]);
            simdgroup_multiply_accumulate(acc_g[1][1], ma1, mb1, acc_g[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = 0; u < 2; u++) {
            const uint r = lr + u * 16;
            const uint gn = n0 + r;
            float4 bv = float4(0.0f);
            if (gn < p.n_embd && k0 + lc < p.rank) {
                bv = float4(*(device const vec<W, 4> *)(forget + ulong(gn) * p.rank + k0 + lc));
            }
            *(threadgroup float4 *)(&sh_b[r][lc]) = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &sh_a[sg_m + 0][kk], 36, ulong2(0), false);
            simdgroup_load(ma1, &sh_a[sg_m + 8][kk], 36, ulong2(0), false);
            simdgroup_load(mb0, &sh_b[sg_n + 0][kk], 36, ulong2(0), true);
            simdgroup_load(mb1, &sh_b[sg_n + 8][kk], 36, ulong2(0), true);
            simdgroup_multiply_accumulate(acc_f[0][0], ma0, mb0, acc_f[0][0]);
            simdgroup_multiply_accumulate(acc_f[0][1], ma0, mb1, acc_f[0][1]);
            simdgroup_multiply_accumulate(acc_f[1][0], ma1, mb0, acc_f[1][0]);
            simdgroup_multiply_accumulate(acc_f[1][1], ma1, mb1, acc_f[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc_g[0][0], &sh_a[sg_m + 0][sg_n + 0], 36);
    simdgroup_store(acc_g[0][1], &sh_a[sg_m + 0][sg_n + 8], 36);
    simdgroup_store(acc_g[1][0], &sh_a[sg_m + 8][sg_n + 0], 36);
    simdgroup_store(acc_g[1][1], &sh_a[sg_m + 8][sg_n + 8], 36);
    simdgroup_store(acc_f[0][0], &sh_b[sg_m + 0][sg_n + 0], 36);
    simdgroup_store(acc_f[0][1], &sh_b[sg_m + 0][sg_n + 8], 36);
    simdgroup_store(acc_f[1][0], &sh_b[sg_m + 8][sg_n + 0], 36);
    simdgroup_store(acc_f[1][1], &sh_b[sg_m + 8][sg_n + 8], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint u = 0; u < 2; u++) {
        const uint r = lr + u * 16;
        const uint gr = m0 + r;
        if (gr < p.n_rows && n0 + lc < p.n_embd) {
            const ulong off = ulong(gr) * p.n_embd + n0 + lc;
            const float4 xv = *(device const float4 *)(x + off);
            const float4 mv = *(device const float4 *)(msg + off);
            const float4 gv = *(threadgroup float4 *)(&sh_a[r][lc]);
            const float4 fv = *(threadgroup float4 *)(&sh_b[r][lc]);
            const float4 gn = float4(ink_tanh(gv.x), ink_tanh(gv.y), ink_tanh(gv.z), ink_tanh(gv.w));
            const float4 fo = float4(ink_tanh(fv.x), ink_tanh(fv.y), ink_tanh(fv.z), ink_tanh(fv.w));
            *(device float4 *)(y + off) = xv - fo * xv + gn * mv;
        }
    }
}

template [[host_name("ink_ctrl_apply_qkv_mm_f32")]] kernel void ink_ctrl_apply_qkv_mm_t<float>(
    device const float *, device const float *, device const float *,
    device const float *, device const float *, device const float *,
    device const float *, device const float *, device const float *,
    device float *, constant InkCtrlQkvParams &, uint3, uint3);
template [[host_name("ink_ctrl_apply_qkv_mm_f16")]] kernel void ink_ctrl_apply_qkv_mm_t<half>(
    device const float *, device const float *, device const float *,
    device const half *, device const half *, device const half *,
    device const half *, device const half *, device const half *,
    device float *, constant InkCtrlQkvParams &, uint3, uint3);

// ============================================================================
// Small-batch (n_rows = 2..8) loop control: split-K MMA-8 (O=8, R=8, K=32)
// Zero inner threadgroup barriers (simdgroup_barrier only); 100% active SGs.
// ============================================================================

// Small-batch (2..8 rows) single-controller down projection: 4-SG split-K MMA-8 (128 threads/TG, 9 KB smem).
// Grid: [(rank + 7)/8, 1, 1], threads: [128, 1, 1].
template<typename W>
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_ctrl_down_sb8_t(
    device const float *x [[buffer(0)]],
    device const float *msg [[buffer(1)]],
    device const float2 *scales [[buffer(2)]],
    device const W *down [[buffer(3)]],
    device float *g_out [[buffer(4)]],
    constant InkCtrlParams &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup union {
        struct {
            float xs[8 * 36];
            float ws[8 * 36];
        } k[4];
        float out[4][8 * 8];
    } smem;

    threadgroup float *xs = smem.k[sg].xs;
    threadgroup float *ws = smem.k[sg].ws;

    const uint o0 = tg * 8u;
    const uint xr0 = lane >> 3;         // 0..3
    const uint xc  = (lane & 7u) * 4u;  // 0, 4, .., 28
    const bool r0_ok = xr0 < p.n_rows;
    const bool r1_ok = (xr0 + 4u) < p.n_rows;
    const bool w0_ok = (o0 + xr0) < p.rank;
    const bool w1_ok = (o0 + xr0 + 4u) < p.rank;
    const ulong row_el = ulong(p.n_embd) * 2UL;

    const float2 sc0 = r0_ok ? scales[xr0] : float2(0.0f);
    const float2 sc1 = r1_ok ? scales[xr0 + 4u] : float2(0.0f);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint half_idx = 0u; half_idx < 2u; half_idx++) {
        device const float *src = (half_idx == 0u) ? x : msg;
        const float s0 = (half_idx == 0u) ? sc0.x : sc0.y;
        const float s1 = (half_idx == 0u) ? sc1.x : sc1.y;
        const uint w_col_off = (half_idx == 0u) ? 0u : p.n_embd;

        for (uint k = sg * 32u; k < p.n_embd; k += 128u) {
            const bool k_ok = (k + xc) < p.n_embd;
            *(threadgroup float4 *)(xs + xr0 * 36u + xc) = (r0_ok && k_ok)
                ? ((*(device const float4 *)(src + ulong(xr0) * p.n_embd + k + xc)) * s0) : float4(0.0f);
            *(threadgroup float4 *)(xs + (xr0 + 4u) * 36u + xc) = (r1_ok && k_ok)
                ? ((*(device const float4 *)(src + ulong(xr0 + 4u) * p.n_embd + k + xc)) * s1) : float4(0.0f);
            *(threadgroup float4 *)(ws + xr0 * 36u + xc) = (w0_ok && k_ok)
                ? float4(*(device const vec<W, 4> *)(down + ulong(o0 + xr0) * row_el + w_col_off + k + xc)) : float4(0.0f);
            *(threadgroup float4 *)(ws + (xr0 + 4u) * 36u + xc) = (w1_ok && k_ok)
                ? float4(*(device const vec<W, 4> *)(down + ulong(o0 + xr0 + 4u) * row_el + w_col_off + k + xc)) : float4(0.0f);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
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

    if (tid < 64u) {
        const uint r = tid >> 3, c = tid & 7u;
        if (r < p.n_rows && o0 + c < p.rank) {
            g_out[ulong(r) * p.rank + o0 + c] =
                (smem.out[0][tid] + smem.out[1][tid]) + (smem.out[2][tid] + smem.out[3][tid]);
        }
    }
}

template [[host_name("ink_ctrl_down_sb8_f32")]] kernel void ink_ctrl_down_sb8_t<float>(
    device const float *, device const float *, device const float2 *,
    device const float *, device float *, constant InkCtrlParams &, uint, uint, uint, uint);
template [[host_name("ink_ctrl_down_sb8_f16")]] kernel void ink_ctrl_down_sb8_t<half>(
    device const float *, device const float *, device const float2 *,
    device const half *, device float *, constant InkCtrlParams &, uint, uint, uint, uint);

// Small-batch (2..8 rows) single-controller fused gain + forget + tanh + update: 2-SG split-K MMA-8 (64 threads/TG).
// Grid: [(n_embd + 7)/8, 1, 1], threads: [64, 1, 1].
template<typename W>
[[max_total_threads_per_threadgroup(64)]]
kernel void ink_ctrl_apply_sb8_t(
    device const float *x [[buffer(0)]],
    device const float *msg [[buffer(1)]],
    device const float *g [[buffer(2)]],
    device const W *gain [[buffer(3)]],
    device const W *forget [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant InkCtrlParams &p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup union {
        struct {
            float xs[8 * 36];
            float ws_g[8 * 36];
            float ws_f[8 * 36];
        } k[2];
        struct {
            float g[2][8 * 8];
            float f[2][8 * 8];
        } out;
    } smem;

    threadgroup float *xs = smem.k[sg].xs;
    threadgroup float *ws_g = smem.k[sg].ws_g;
    threadgroup float *ws_f = smem.k[sg].ws_f;

    const uint o0 = tg * 8u;
    const uint xr0 = lane >> 3;
    const uint xc  = (lane & 7u) * 4u;
    const bool r0_ok = xr0 < p.n_rows;
    const bool r1_ok = (xr0 + 4u) < p.n_rows;
    const bool w0_ok = (o0 + xr0) < p.n_embd;
    const bool w1_ok = (o0 + xr0 + 4u) < p.n_embd;

    simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_f = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = sg * 32u; k < p.rank; k += 64u) {
        const bool k_ok = (k + xc) < p.rank;
        *(threadgroup float4 *)(xs + xr0 * 36u + xc) = (r0_ok && k_ok)
            ? (*(device const float4 *)(g + ulong(xr0) * p.rank + k + xc)) : float4(0.0f);
        *(threadgroup float4 *)(xs + (xr0 + 4u) * 36u + xc) = (r1_ok && k_ok)
            ? (*(device const float4 *)(g + ulong(xr0 + 4u) * p.rank + k + xc)) : float4(0.0f);
        *(threadgroup float4 *)(ws_g + xr0 * 36u + xc) = (w0_ok && k_ok)
            ? float4(*(device const vec<W, 4> *)(gain + ulong(o0 + xr0) * p.rank + k + xc)) : float4(0.0f);
        *(threadgroup float4 *)(ws_g + (xr0 + 4u) * 36u + xc) = (w1_ok && k_ok)
            ? float4(*(device const vec<W, 4> *)(gain + ulong(o0 + xr0 + 4u) * p.rank + k + xc)) : float4(0.0f);
        *(threadgroup float4 *)(ws_f + xr0 * 36u + xc) = (w0_ok && k_ok)
            ? float4(*(device const vec<W, 4> *)(forget + ulong(o0 + xr0) * p.rank + k + xc)) : float4(0.0f);
        *(threadgroup float4 *)(ws_f + (xr0 + 4u) * 36u + xc) = (w1_ok && k_ok)
            ? float4(*(device const vec<W, 4> *)(forget + ulong(o0 + xr0 + 4u) * p.rank + k + xc)) : float4(0.0f);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 xa, wg, wf;
            simdgroup_load(xa, xs + kk, 36u);
            simdgroup_load(wg, ws_g + kk, 36u, ulong2(0, 0), true);
            simdgroup_load(wf, ws_f + kk, 36u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_g, xa, wg, acc_g);
            simdgroup_multiply_accumulate(acc_f, xa, wf, acc_f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc_g, smem.out.g[sg], 8u);
    simdgroup_store(acc_f, smem.out.f[sg], 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = tid >> 3, c = tid & 7u;
    if (r < p.n_rows && o0 + c < p.n_embd) {
        const ulong off = ulong(r) * p.n_embd + o0 + c;
        const float xv = x[off], mv = msg[off];
        const float gv = smem.out.g[0][tid] + smem.out.g[1][tid];
        const float fv = smem.out.f[0][tid] + smem.out.f[1][tid];
        y[off] = xv - ink_tanh(fv) * xv + ink_tanh(gv) * mv;
    }
}

template [[host_name("ink_ctrl_apply_sb8_f32")]] kernel void ink_ctrl_apply_sb8_t<float>(
    device const float *, device const float *, device const float *,
    device const float *, device const float *, device float *,
    constant InkCtrlParams &, uint, uint, uint, uint);
template [[host_name("ink_ctrl_apply_sb8_f16")]] kernel void ink_ctrl_apply_sb8_t<half>(
    device const float *, device const float *, device const float *,
    device const half *, device const half *, device float *,
    constant InkCtrlParams &, uint, uint, uint, uint);

// Small-batch (2..8 rows) 3-controller (Q, K, V) down projection: 4-SG split-K MMA-8 (128 threads/TG).
// Grid: [(rank + 7)/8, 3, 1], threads: [128, 1, 1].
template<typename W>
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_ctrl_down_qkv_sb8_t(
    device const float *c [[buffer(0)]],
    device const float *msgs [[buffer(1)]],
    device const float2 *scales_all [[buffer(2)]],
    device const W *down0 [[buffer(3)]],
    device const W *down1 [[buffer(4)]],
    device const W *down2 [[buffer(5)]],
    device float *g_all [[buffer(6)]],
    constant InkCtrlQkvParams &p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup union {
        struct {
            float xs[8 * 36];
            float ws[8 * 36];
        } k[4];
        float out[4][8 * 8];
    } smem;

    threadgroup float *xs = smem.k[sg].xs;
    threadgroup float *ws = smem.k[sg].ws;

    const uint o0 = tg.x * 8u;
    const uint ci = tg.y;
    const ulong stream_el = ulong(p.n_rows) * p.n_embd;
    device const float *x = c + (p.x_shared != 0u ? 0UL : ulong(ci) * stream_el);
    device const float *msg = msgs + ulong(ci) * stream_el;
    device const float2 *scales = scales_all + ulong(ci) * p.n_rows;
    device const W *down = (ci == 0u) ? down0 : ((ci == 1u) ? down1 : down2);
    device float *g_out = g_all + ulong(ci) * p.n_rows * p.rank;

    const uint xr0 = lane >> 3;
    const uint xc  = (lane & 7u) * 4u;
    const bool r0_ok = xr0 < p.n_rows;
    const bool r1_ok = (xr0 + 4u) < p.n_rows;
    const bool w0_ok = (o0 + xr0) < p.rank;
    const bool w1_ok = (o0 + xr0 + 4u) < p.rank;
    const ulong row_el = ulong(p.n_embd) * 2UL;

    const float2 sc0 = r0_ok ? scales[xr0] : float2(0.0f);
    const float2 sc1 = r1_ok ? scales[xr0 + 4u] : float2(0.0f);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint half_idx = 0u; half_idx < 2u; half_idx++) {
        device const float *src = (half_idx == 0u) ? x : msg;
        const float s0 = (half_idx == 0u) ? sc0.x : sc0.y;
        const float s1 = (half_idx == 0u) ? sc1.x : sc1.y;
        const uint w_col_off = (half_idx == 0u) ? 0u : p.n_embd;

        for (uint k = sg * 32u; k < p.n_embd; k += 128u) {
            const bool k_ok = (k + xc) < p.n_embd;
            *(threadgroup float4 *)(xs + xr0 * 36u + xc) = (r0_ok && k_ok)
                ? ((*(device const float4 *)(src + ulong(xr0) * p.n_embd + k + xc)) * s0) : float4(0.0f);
            *(threadgroup float4 *)(xs + (xr0 + 4u) * 36u + xc) = (r1_ok && k_ok)
                ? ((*(device const float4 *)(src + ulong(xr0 + 4u) * p.n_embd + k + xc)) * s1) : float4(0.0f);
            *(threadgroup float4 *)(ws + xr0 * 36u + xc) = (w0_ok && k_ok)
                ? float4(*(device const vec<W, 4> *)(down + ulong(o0 + xr0) * row_el + w_col_off + k + xc)) : float4(0.0f);
            *(threadgroup float4 *)(ws + (xr0 + 4u) * 36u + xc) = (w1_ok && k_ok)
                ? float4(*(device const vec<W, 4> *)(down + ulong(o0 + xr0 + 4u) * row_el + w_col_off + k + xc)) : float4(0.0f);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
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

    if (tid < 64u) {
        const uint r = tid >> 3, ch = tid & 7u;
        if (r < p.n_rows && o0 + ch < p.rank) {
            g_out[ulong(r) * p.rank + o0 + ch] =
                (smem.out[0][tid] + smem.out[1][tid]) + (smem.out[2][tid] + smem.out[3][tid]);
        }
    }
}

template [[host_name("ink_ctrl_down_qkv_sb8_f32")]] kernel void ink_ctrl_down_qkv_sb8_t<float>(
    device const float *, device const float *, device const float2 *,
    device const float *, device const float *, device const float *,
    device float *, constant InkCtrlQkvParams &, uint2, uint, uint, uint);
template [[host_name("ink_ctrl_down_qkv_sb8_f16")]] kernel void ink_ctrl_down_qkv_sb8_t<half>(
    device const float *, device const float *, device const float2 *,
    device const half *, device const half *, device const half *,
    device float *, constant InkCtrlQkvParams &, uint2, uint, uint, uint);

// Small-batch (2..8 rows) 3-controller (Q, K, V) fused gain + forget + tanh + update: 2-SG split-K MMA-8 (64 threads/TG).
// Grid: [(n_embd + 7)/8, 3, 1], threads: [64, 1, 1].
template<typename W>
[[max_total_threads_per_threadgroup(64)]]
kernel void ink_ctrl_apply_qkv_sb8_t(
    device const float *c [[buffer(0)]],
    device const float *msgs [[buffer(1)]],
    device const float *g_all [[buffer(2)]],
    device const W *gain0 [[buffer(3)]],
    device const W *forget0 [[buffer(4)]],
    device const W *gain1 [[buffer(5)]],
    device const W *forget1 [[buffer(6)]],
    device const W *gain2 [[buffer(7)]],
    device const W *forget2 [[buffer(8)]],
    device float *y_all [[buffer(9)]],
    constant InkCtrlQkvParams &p [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup union {
        struct {
            float xs[8 * 36];
            float ws_g[8 * 36];
            float ws_f[8 * 36];
        } k[2];
        struct {
            float g[2][8 * 8];
            float f[2][8 * 8];
        } out;
    } smem;

    threadgroup float *xs = smem.k[sg].xs;
    threadgroup float *ws_g = smem.k[sg].ws_g;
    threadgroup float *ws_f = smem.k[sg].ws_f;

    const uint o0 = tg.x * 8u;
    const uint ci = tg.y;
    const ulong stream_el = ulong(p.n_rows) * p.n_embd;
    device const float *x = c + (p.x_shared != 0u ? 0UL : ulong(ci) * stream_el);
    device const float *msg = msgs + ulong(ci) * stream_el;
    device const float *g = g_all + ulong(ci) * p.n_rows * p.rank;
    device const W *gain = (ci == 0u) ? gain0 : ((ci == 1u) ? gain1 : gain2);
    device const W *forget = (ci == 0u) ? forget0 : ((ci == 1u) ? forget1 : forget2);
    device float *y = y_all + ulong(ci) * stream_el;

    const uint xr0 = lane >> 3;
    const uint xc  = (lane & 7u) * 4u;
    const bool r0_ok = xr0 < p.n_rows;
    const bool r1_ok = (xr0 + 4u) < p.n_rows;
    const bool w0_ok = (o0 + xr0) < p.n_embd;
    const bool w1_ok = (o0 + xr0 + 4u) < p.n_embd;

    simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_f = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = sg * 32u; k < p.rank; k += 64u) {
        const bool k_ok = (k + xc) < p.rank;
        *(threadgroup float4 *)(xs + xr0 * 36u + xc) = (r0_ok && k_ok)
            ? (*(device const float4 *)(g + ulong(xr0) * p.rank + k + xc)) : float4(0.0f);
        *(threadgroup float4 *)(xs + (xr0 + 4u) * 36u + xc) = (r1_ok && k_ok)
            ? (*(device const float4 *)(g + ulong(xr0 + 4u) * p.rank + k + xc)) : float4(0.0f);
        *(threadgroup float4 *)(ws_g + xr0 * 36u + xc) = (w0_ok && k_ok)
            ? float4(*(device const vec<W, 4> *)(gain + ulong(o0 + xr0) * p.rank + k + xc)) : float4(0.0f);
        *(threadgroup float4 *)(ws_g + (xr0 + 4u) * 36u + xc) = (w1_ok && k_ok)
            ? float4(*(device const vec<W, 4> *)(gain + ulong(o0 + xr0 + 4u) * p.rank + k + xc)) : float4(0.0f);
        *(threadgroup float4 *)(ws_f + xr0 * 36u + xc) = (w0_ok && k_ok)
            ? float4(*(device const vec<W, 4> *)(forget + ulong(o0 + xr0) * p.rank + k + xc)) : float4(0.0f);
        *(threadgroup float4 *)(ws_f + (xr0 + 4u) * 36u + xc) = (w1_ok && k_ok)
            ? float4(*(device const vec<W, 4> *)(forget + ulong(o0 + xr0 + 4u) * p.rank + k + xc)) : float4(0.0f);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 xa, wg, wf;
            simdgroup_load(xa, xs + kk, 36u);
            simdgroup_load(wg, ws_g + kk, 36u, ulong2(0, 0), true);
            simdgroup_load(wf, ws_f + kk, 36u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_g, xa, wg, acc_g);
            simdgroup_multiply_accumulate(acc_f, xa, wf, acc_f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc_g, smem.out.g[sg], 8u);
    simdgroup_store(acc_f, smem.out.f[sg], 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = tid >> 3, ch = tid & 7u;
    if (r < p.n_rows && o0 + ch < p.n_embd) {
        const ulong off = ulong(r) * p.n_embd + o0 + ch;
        const float xv = x[off], mv = msg[off];
        const float gv = smem.out.g[0][tid] + smem.out.g[1][tid];
        const float fv = smem.out.f[0][tid] + smem.out.f[1][tid];
        y[off] = xv - ink_tanh(fv) * xv + ink_tanh(gv) * mv;
    }
}

template [[host_name("ink_ctrl_apply_qkv_sb8_f32")]] kernel void ink_ctrl_apply_qkv_sb8_t<float>(
    device const float *, device const float *, device const float *,
    device const float *, device const float *, device const float *,
    device const float *, device const float *, device const float *,
    device float *, constant InkCtrlQkvParams &, uint2, uint, uint, uint);
template [[host_name("ink_ctrl_apply_qkv_sb8_f16")]] kernel void ink_ctrl_apply_qkv_sb8_t<half>(
    device const float *, device const float *, device const float *,
    device const half *, device const half *, device const half *,
    device const half *, device const half *, device const half *,
    device float *, constant InkCtrlQkvParams &, uint2, uint, uint, uint);
