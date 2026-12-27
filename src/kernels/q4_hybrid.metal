
// Qwen4 hybrid kernels: hyper-connections, gated delta net, and PLE injection.
// Reference algorithms ported from llama.cpp (MIT):
//   qwen4exp.cpp, gated_delta_net.metal, ssm.metal, norm.metal.

struct Q4HcParams { uint n_rows, n_embd, hc, low_rank, n_inject; float eps; };

static inline float  q4_sigmoid(float x)   { return 1.0f / (1.0f + exp(-x)); }
static inline float4 q4_sigmoid4(float4 x) { return 1.0f / (1.0f + exp(-x)); }
static inline float  q4_silu(float x)      { return x / (1.0f + exp(-x)); }
static inline float4 q4_silu4(float4 x)    { return x / (1.0f + exp(-x)); }

// Grouped RMSNorm over one HC stream: xn[row, s] = rms_norm(h[row, s]) * gamma[s].
// Grid: [hc, n_rows, 1], threads: [nt, 1, 1] (nt <= 256, multiple of 32).
kernel void q4_hc_norm(device const float *h [[buffer(0)]], device const float *gamma [[buffer(1)]],
                       device float *xn [[buffer(2)]], constant Q4HcParams &p [[buffer(3)]],
                       uint2 tgpig [[threadgroup_position_in_grid]],
                       uint2 tpitg [[thread_position_in_threadgroup]], uint2 ntg [[threads_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    const uint s = tgpig.x, row = tgpig.y, t = tpitg.x, nt = ntg.x;
    const uint n4 = p.n_embd / 4;
    const ulong off4 = (ulong(row) * p.hc + s) * n4;
    device const float4 *hr = ((device const float4 *)h) + off4;
    float4 reg[4];
    float sum = 0.0f;
    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = hr[i];
        if (k < 4) reg[k] = v;
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float acc = lane < (nt + 31) / 32 ? part[lane] : 0.0f;
        acc = simd_sum(acc);
        if (lane == 0) part[0] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(part[0] / float(p.n_embd) + p.eps);
    device const float4 *gr = ((device const float4 *)gamma) + ulong(s) * n4;
    device float4 *xr = ((device float4 *)xn) + off4;
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = (k < 4) ? reg[k] : hr[i];
        xr[i] = v * inv * gr[i];
    }
}

// Split and activate down_inject_raw [n_rows, low_rank + n_inject]:
//   lo[row, i] = silu(raw[row, i] / hc) for i < low_rank
//   inject[row, s] = raw[row, low_rank + s] / hc for s < n_inject
kernel void q4_hc_low(device const float *raw [[buffer(0)]], device float *lo [[buffer(1)]],
                      device float *inject [[buffer(2)]], constant Q4HcParams &p [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x, row = gid.y;
    const uint total = p.low_rank + p.n_inject;
    if (col >= total || row >= p.n_rows) return;
    const float v = raw[ulong(row) * total + col] / float(p.hc);
    if (col < p.low_rank) {
        lo[ulong(row) * p.low_rank + col] = q4_silu(v);
    } else {
        inject[ulong(row) * p.n_inject + (col - p.low_rank)] = v;
    }
}

// Fused gate sigmoid + stream mean: mixed[row, d] = mean_s(xn[row, s, d] * sigmoid(gate[row, s, d])).
kernel void q4_hc_mix(device const float4 *xn [[buffer(0)]], device const float4 *gate [[buffer(1)]],
                      device float4 *mixed [[buffer(2)]], constant Q4HcParams &p [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint n4 = p.n_embd / 4;
    const uint d4 = gid.x, row = gid.y;
    if (d4 >= n4 || row >= p.n_rows) return;
    const ulong base = ulong(row) * p.hc * n4 + d4;
    float4 acc = float4(0.0f);
    for (uint s = 0; s < p.hc; s++) {
        const ulong idx = base + ulong(s) * n4;
        acc += xn[idx] * q4_sigmoid4(gate[idx]);
    }
    mixed[ulong(row) * n4 + d4] = acc / float(p.hc);
}

// In-place combine: h[row, s, d] += block_out[row, d] * (2 * sigmoid(inject[row, s])).
kernel void q4_hc_combine(device float4 *h [[buffer(0)]], device const float4 *block_out [[buffer(1)]],
                          device const float *inject [[buffer(2)]], constant Q4HcParams &p [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const uint n4 = p.n_embd / 4;
    const uint d4 = gid.x, row = gid.y;
    if (d4 >= n4 || row >= p.n_rows) return;
    const float4 b = block_out[ulong(row) * n4 + d4];
    const ulong hbase = ulong(row) * p.hc * n4 + d4;
    const ulong ibase = ulong(row) * p.hc;
    for (uint s = 0; s < p.hc; s++) {
        const float w = 2.0f * q4_sigmoid(inject[ibase + s]);
        h[hbase + ulong(s) * n4] += b * w;
    }
}

// Fused in-place HC combine + next HC grouped RMSNorm (eliminates one read of h and one barrier).
kernel void q4_hc_combine_norm(device float *h [[buffer(0)]], device const float *block_out [[buffer(1)]],
                               device const float *inject [[buffer(2)]], device const float *gamma [[buffer(3)]],
                               device float *xn [[buffer(4)]], constant Q4HcParams &p [[buffer(5)]],
                               uint2 tgpig [[threadgroup_position_in_grid]],
                               uint2 tpitg [[thread_position_in_threadgroup]], uint2 ntg [[threads_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    const uint s = tgpig.x, row = tgpig.y, t = tpitg.x, nt = ntg.x;
    const uint n4 = p.n_embd / 4;
    const ulong off4 = (ulong(row) * p.hc + s) * n4;
    device float4 *hr = ((device float4 *)h) + off4;
    device const float4 *br = ((device const float4 *)block_out) + ulong(row) * n4;
    const float w = 2.0f * q4_sigmoid(inject[ulong(row) * p.hc + s]);
    float4 reg[4];
    float sum = 0.0f;
    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = hr[i] + br[i] * w;
        hr[i] = v;
        if (k < 4) reg[k] = v;
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float acc = lane < (nt + 31) / 32 ? part[lane] : 0.0f;
        acc = simd_sum(acc);
        if (lane == 0) part[0] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(part[0] / float(p.n_embd) + p.eps);
    device const float4 *gr = ((device const float4 *)gamma) + ulong(s) * n4;
    device float4 *xr = ((device float4 *)xn) + off4;
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = (k < 4) ? reg[k] : hr[i];
        xr[i] = v * inv * gr[i];
    }
}

// ============================================================================
// Gated Delta Net (GDN) kernels
// Ported from llama.cpp (MIT): qwen4exp.cpp, gated_delta_net.metal, ssm.metal.
// ============================================================================

struct Q4GdnParams {
    uint n_rows, k_heads, v_heads, head_dim;
    uint conv_dim, conv_kernel;
    uint qkv_stride, z_stride, beta_stride, alpha_stride;
    float eps;
};

static inline float q4_softplus(float x) {
    return (x > 20.0f) ? x : (x < -20.0f ? exp(x) : log(1.0f + exp(x)));
}

// Fused causal 4-tap conv1d + SiLU + in-place conv_state update + Q/K L2-norm.
// One simdgroup (32 lanes, 1 float4 per lane = 128 head_dim) per head in [q | k | v].
// Grid: [2*k_heads + v_heads, 1, 1], threads: [32, 1, 1].
kernel void q4_gdn_prep(device const float *qkv [[buffer(0)]], device const float *conv [[buffer(1)]],
                        device float *conv_state [[buffer(2)]], device float *qkv_proc [[buffer(3)]],
                        constant Q4GdnParams &p [[buffer(4)]],
                        uint head [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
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

    device float4 *cs4 = (device float4 *)conv_state;
    float4 x0 = cs4[0 * cd4 + c4];
    float4 x1 = cs4[1 * cd4 + c4];
    float4 x2 = cs4[2 * cd4 + c4];

    device const float4 *qkv4 = (device const float4 *)qkv;
    device float4 *dst4 = (device float4 *)qkv_proc;

    for (uint t = 0; t < p.n_rows; t++) {
        const float4 x3 = qkv4[ulong(t) * qs4 + c4];
        float4 y = q4_silu4(fma(x0, wt0, fma(x1, wt1, fma(x2, wt2, x3 * wt3))));
        if (is_qk) {
            const float sq = simd_sum(dot(y, y));
            y *= rsqrt(sq + p.eps);
        }
        dst4[ulong(t) * cd4 + c4] = y;
        x0 = x1; x1 = x2; x2 = x3;
    }

    cs4[0 * cd4 + c4] = x0;
    cs4[1 * cd4 + c4] = x1;
    cs4[2 * cd4 + c4] = x2;
}

// Single-row decode GDN recurrence for head_dim = 128 (zero threadgroup memory, 4 rows/SG, 256 TGs).
// Grid: [8, v_heads, 1], threads: [32, 4, 1].
kernel void q4_gdn_recur_1(device const float *qkv_proc [[buffer(0)]], device const float *beta [[buffer(1)]],
                           device const float *alpha [[buffer(2)]], device const float *dt [[buffer(3)]],
                           device const float *a [[buffer(4)]], device float *state [[buffer(5)]],
                           device float *out [[buffer(6)]], constant Q4GdnParams &p [[buffer(7)]],
                           uint2 tgpig [[threadgroup_position_in_grid]], uint2 tpitg [[thread_position_in_threadgroup]]) {
    const uint lane = tpitg.x;
    const uint h = tgpig.y;
    const uint kh = h % p.k_heads;
    const uint iv0 = (tgpig.x * 4 + tpitg.y) * 4;
    const float scale = 1.0f / sqrt(128.0f);

    device float4 *s4 = (device float4 *)(state + (ulong(h) * 128 + iv0) * 128) + lane;
    float4 ls0 = s4[0], ls1 = s4[32], ls2 = s4[64], ls3 = s4[96];

    const float b_t = q4_sigmoid(beta[h]);
    const float g_exp = exp(q4_softplus(alpha[h] + dt[h]) * a[h]);
    const float4 qt = ((device const float4 *)qkv_proc)[ulong(kh) * 32 + lane];
    const float4 kt = ((device const float4 *)qkv_proc)[ulong(p.k_heads + kh) * 32 + lane];
    const float4 vt = ((device const float4 *)qkv_proc)[ulong(2 * p.k_heads + h) * 32 + (iv0 / 4)];

    const float kq = simd_sum(dot(kt, qt));
    const float4 sk = simd_sum(float4(dot(ls0, kt), dot(ls1, kt), dot(ls2, kt), dot(ls3, kt)));
    const float4 sq = simd_sum(float4(dot(ls0, qt), dot(ls1, qt), dot(ls2, qt), dot(ls3, qt)));
    const float4 d = (vt - g_exp * sk) * b_t;
    const float4 y_out = (g_exp * sq + d * kq) * scale;
    if (lane == 0) *(device float4 *)(out + ulong(h) * 128 + iv0) = y_out;

    s4[0]  = fma(ls0, g_exp, kt * d.x);
    s4[32] = fma(ls1, g_exp, kt * d.y);
    s4[64] = fma(ls2, g_exp, kt * d.z);
    s4[96] = fma(ls3, g_exp, kt * d.w);
}

// Row-blocked multi-row GDN recurrence for head_dim = 128 (8 rows per simdgroup, 4 simdgroups per TG = 32 rows/TG,
// cooperative threadgroup P = 8 token prefetch sharing q, k, v, beta, decay across all 4 simdgroups).
// Updates state [v_heads, 128, 128] in place and writes y [n_rows, v_heads, 128] to out.
// Grid: [4, v_heads, 1], threads: [32, 4, 1].
kernel void q4_gdn_recur(device const float *qkv_proc [[buffer(0)]], device const float *beta [[buffer(1)]],
                         device const float *alpha [[buffer(2)]], device const float *dt [[buffer(3)]],
                         device const float *a [[buffer(4)]], device float *state [[buffer(5)]],
                         device float *out [[buffer(6)]], constant Q4GdnParams &p [[buffer(7)]],
                         uint2 tgpig [[threadgroup_position_in_grid]], uint2 tpitg [[thread_position_in_threadgroup]]) {
    threadgroup float4 tg_k[8][32];
    threadgroup float4 tg_q[8][32];
    threadgroup float4 tg_v[8][8];
    threadgroup float tg_b[8];
    threadgroup float tg_g[8];

    const uint lane = tpitg.x;
    const uint sg = tpitg.y;
    const uint h = tgpig.y;
    const uint kh = h % p.k_heads;
    const uint iv0 = (tgpig.x * 4 + sg) * 8;
    const float scale = 1.0f / sqrt(128.0f);
    const float dt_h = dt[h];
    const float a_h = a[h];

    device float4 *s4 = (device float4 *)(state + (ulong(h) * 128 + iv0) * 128) + lane;
    float4 ls0 = s4[0],   ls1 = s4[32],  ls2 = s4[64],  ls3 = s4[96];
    float4 ls4 = s4[128], ls5 = s4[160], ls6 = s4[192], ls7 = s4[224];

    const uint cd4 = p.conv_dim / 4;
    device const float4 *q4 = (device const float4 *)qkv_proc + ulong(kh) * 32 + lane;
    device const float4 *k4 = (device const float4 *)qkv_proc + ulong(p.k_heads + kh) * 32 + lane;
    device const float4 *v4 = (device const float4 *)qkv_proc + ulong(2 * p.k_heads + h) * 32 + (iv0 / 4);
    device float *y_dst = out + ulong(h) * 128 + iv0;

    for (uint t0 = 0; t0 < p.n_rows; t0 += 8) {
        for (uint u = 0; u < 2; u++) {
            const uint pi = sg * 2 + u;
            const uint tp = min(t0 + pi, p.n_rows - 1);
            tg_k[pi][lane] = k4[ulong(tp) * cd4];
            tg_q[pi][lane] = q4[ulong(tp) * cd4];
        }
        if (lane < 8) {
            const uint tp = min(t0 + lane, p.n_rows - 1);
            tg_v[lane][sg * 2 + 0] = v4[ulong(tp) * cd4 + 0];
            tg_v[lane][sg * 2 + 1] = v4[ulong(tp) * cd4 + 1];
            if (sg == 0) {
                tg_b[lane] = q4_sigmoid(beta[ulong(tp) * p.beta_stride + h]);
                tg_g[lane] = exp(q4_softplus(alpha[ulong(tp) * p.alpha_stride + h] + dt_h) * a_h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_step = min(8u, p.n_rows - t0);
        for (uint pi = 0; pi < n_step; pi++) {
            const float g_exp = tg_g[pi], b_t = tg_b[pi];
            const float4 kt = tg_k[pi][lane], qt = tg_q[pi][lane];
            const float4 vt0 = tg_v[pi][sg * 2 + 0], vt1 = tg_v[pi][sg * 2 + 1];
            ls0 *= g_exp; ls1 *= g_exp; ls2 *= g_exp; ls3 *= g_exp;
            ls4 *= g_exp; ls5 *= g_exp; ls6 *= g_exp; ls7 *= g_exp;
            const float4 sk0 = simd_sum(float4(dot(ls0, kt), dot(ls1, kt), dot(ls2, kt), dot(ls3, kt)));
            const float4 sk1 = simd_sum(float4(dot(ls4, kt), dot(ls5, kt), dot(ls6, kt), dot(ls7, kt)));
            const float4 d0 = (vt0 - sk0) * b_t;
            const float4 d1 = (vt1 - sk1) * b_t;
            ls0 = fma(kt, d0.x, ls0); ls1 = fma(kt, d0.y, ls1);
            ls2 = fma(kt, d0.z, ls2); ls3 = fma(kt, d0.w, ls3);
            ls4 = fma(kt, d1.x, ls4); ls5 = fma(kt, d1.y, ls5);
            ls6 = fma(kt, d1.z, ls6); ls7 = fma(kt, d1.w, ls7);
            const float4 y0 = simd_sum(float4(dot(ls0, qt), dot(ls1, qt), dot(ls2, qt), dot(ls3, qt))) * scale;
            const float4 y1 = simd_sum(float4(dot(ls4, qt), dot(ls5, qt), dot(ls6, qt), dot(ls7, qt))) * scale;
            if (lane == 0) {
                device float4 *yd = (device float4 *)(y_dst + ulong(t0 + pi) * p.v_heads * 128);
                yd[0] = y0;
                yd[1] = y1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    s4[0] = ls0;   s4[32] = ls1;  s4[64] = ls2;  s4[96] = ls3;
    s4[128] = ls4; s4[160] = ls5; s4[192] = ls6; s4[224] = ls7;
}

// Fused per-head RMSNorm (* norm) + sigmoid(z) gate in place on out [n_rows, v_heads, 128].
// Grid: [v_heads, n_rows, 1], threads: [32, 1, 1].
kernel void q4_gdn_norm_gate(device float *out [[buffer(0)]], device const float *norm [[buffer(1)]],
                             device const float *z [[buffer(2)]], constant Q4GdnParams &p [[buffer(3)]],
                             uint2 tgpig [[threadgroup_position_in_grid]], uint2 tpitg [[thread_position_in_threadgroup]]) {
    const uint h = tgpig.x, row = tgpig.y, lane = tpitg.x;
    device float4 *y4 = (device float4 *)(out + (ulong(row) * p.v_heads + h) * 128);
    device const float4 *n4 = (device const float4 *)norm;
    device const float4 *z4 = (device const float4 *)(z + ulong(row) * p.z_stride + ulong(h) * 128);
    const float4 yv = y4[lane];
    const float sq = simd_sum(dot(yv, yv));
    const float inv = rsqrt(sq / 128.0f + p.eps);
    y4[lane] = yv * inv * n4[lane] * q4_sigmoid4(z4[lane]);
}

// ============================================================================
// PLE (Per-Layer Embedding) injection kernels
// Ported from llama.cpp (MIT): qwen4exp.cpp (build_ple).
// ============================================================================

struct Q4PleParams { uint n_rows, n_embd, hc, kernel_size, dilation; float eps; };

// Fused grouped RMSNorm(key), RMSNorm(h), per-stream dot -> signed-sqrt sigmoid gate,
// and RMSNorm(value * gate) * norm_conv.
// Grid: [hc, n_rows, 1], threads: [nt, 1, 1] (nt <= 256, multiple of 32).
kernel void q4_ple_gate_norm(device const float *h [[buffer(0)]], device const float *key [[buffer(1)]],
                             device const float *value [[buffer(2)]], device const float *norm_key [[buffer(3)]],
                             device const float *norm_query [[buffer(4)]], device const float *norm_conv [[buffer(5)]],
                             device float *norm_gated [[buffer(6)]], device float *gate [[buffer(7)]],
                             constant Q4PleParams &p [[buffer(8)]],
                             uint2 tgpig [[threadgroup_position_in_grid]],
                             uint2 tpitg [[thread_position_in_threadgroup]], uint2 ntg [[threads_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 part[32];
    const uint s = tgpig.x, row = tgpig.y, t = tpitg.x, nt = ntg.x;
    const uint n4 = p.n_embd / 4;
    const ulong off4 = (ulong(row) * p.hc + s) * n4;

    device const float4 *hr  = ((device const float4 *)h) + off4;
    device const float4 *kr  = ((device const float4 *)key) + off4;
    device const float4 *vr  = ((device const float4 *)value) + ulong(row) * n4;
    device const float4 *wkr = ((device const float4 *)norm_key) + ulong(s) * n4;
    device const float4 *wqr = ((device const float4 *)norm_query) + ulong(s) * n4;

    float4 vreg[4];
    float4 sums = float4(0.0f);
    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        const float4 kv = kr[i];
        const float4 qv = hr[i];
        const float4 vv = vr[i];
        if (k < 4) vreg[k] = vv;
        sums.x += dot(kv, kv);
        sums.y += dot(qv, qv);
        sums.z += dot(kv * wkr[i], qv * wqr[i]);
        sums.w += dot(vv, vv);
    }

    sums = simd_sum(sums);
    if (lane == 0) part[sg] = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float4 acc = lane < (nt + 31) / 32 ? part[lane] : float4(0.0f);
        acc = simd_sum(acc);
        if (lane == 0) part[0] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 tot = part[0];
    const float inv_k = rsqrt(tot.x / float(p.n_embd) + p.eps);
    const float inv_q = rsqrt(tot.y / float(p.n_embd) + p.eps);
    const float s_val = tot.z * inv_k * inv_q * rsqrt(float(p.n_embd));
    const float mag = sqrt(max(fabs(s_val), 1e-6f));
    const float sgn = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
    const float g = q4_sigmoid(sgn * mag);
    if (t == 0) gate[ulong(row) * p.hc + s] = g;

    const float inv_g = rsqrt((g * g) * (tot.w / float(p.n_embd)) + p.eps);
    const float scale_v = g * inv_g;
    device const float4 *wcr = ((device const float4 *)norm_conv) + ulong(s) * n4;
    device float4 *ngr = ((device float4 *)norm_gated) + off4;
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        const float4 vv = (k < 4) ? vreg[k] : vr[i];
        ngr[i] = (vv * scale_v) * wcr[i];
    }
}

// Fused 4-tap dilation-3 causal depthwise conv + SiLU + in-place 9-row conv_state update
// + in-place residual injection: h += value * gate + silu(conv(norm_gated)).
// Grid: [(hc * n_embd / 4 + 63) / 64, 1, 1], threads: [64, 1, 1].
kernel void q4_ple_conv_add(device float *h [[buffer(0)]], device const float *value [[buffer(1)]],
                            device const float *norm_gated [[buffer(2)]], device const float *gate [[buffer(3)]],
                            device const float *conv [[buffer(4)]], device float *conv_state [[buffer(5)]],
                            constant Q4PleParams &p [[buffer(6)]],
                            uint c4 [[thread_position_in_grid]]) {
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

    device float4 *cs4 = (device float4 *)conv_state;
    float4 b0 = cs4[0 * hcd4 + c4], b1 = cs4[1 * hcd4 + c4], b2 = cs4[2 * hcd4 + c4];
    float4 b3 = cs4[3 * hcd4 + c4], b4 = cs4[4 * hcd4 + c4], b5 = cs4[5 * hcd4 + c4];
    float4 b6 = cs4[6 * hcd4 + c4], b7 = cs4[7 * hcd4 + c4], b8 = cs4[8 * hcd4 + c4];

    device const float4 *ng4  = (device const float4 *)norm_gated;
    device const float4 *val4 = (device const float4 *)value;
    device float4 *h4         = (device float4 *)h;

    for (uint t = 0; t < p.n_rows; t++) {
        const float4 x_cur = ng4[ulong(t) * hcd4 + c4];
        const float4 c = q4_silu4(fma(b0, wt0, fma(b3, wt1, fma(b6, wt2, x_cur * wt3))));
        const float g = gate[ulong(t) * p.hc + s];
        const float4 v = val4[ulong(t) * n4 + d4];
        h4[ulong(t) * hcd4 + c4] += fma(v, g, c);
        b0 = b1; b1 = b2; b2 = b3; b3 = b4; b4 = b5; b5 = b6; b6 = b7; b7 = b8; b8 = x_cur;
    }

    cs4[0 * hcd4 + c4] = b0; cs4[1 * hcd4 + c4] = b1; cs4[2 * hcd4 + c4] = b2;
    cs4[3 * hcd4 + c4] = b3; cs4[4 * hcd4 + c4] = b4; cs4[5 * hcd4 + c4] = b5;
    cs4[6 * hcd4 + c4] = b6; cs4[7 * hcd4 + c4] = b7; cs4[8 * hcd4 + c4] = b8;
}
