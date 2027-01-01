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
