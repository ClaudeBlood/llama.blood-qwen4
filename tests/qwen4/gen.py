"""Answer sheets for the Qwen4 kernels, computed in float64 from the reference formulas. Never made by the code under test.
Each folder: case.json (shapes, params) and raw little-endian files (.f32 .u32 .bin). Arrays are row-major, one token per row."""
import sys, os, json
import numpy as np
import types; _p = types.ModuleType('gguf'); _p.__path__ = ['llama.cpp/gguf-py/gguf']; sys.modules['gguf'] = _p  # only the formats, not the whole package
from gguf.constants import GGMLQuantizationType as T, GGML_QUANT_SIZES
from gguf import quants
rng = np.random.default_rng(20261226)
OUT = 'vec'
def put(d, meta, **arr):
    p = f'{OUT}/{d}'; os.makedirs(p, exist_ok=True)
    files = {}
    for k, a in arr.items():
        a = np.asarray(a)
        ext, b = ('bin', a) if a.dtype == np.uint8 else ('u32', a.astype('<u4')) if a.dtype.kind in 'iu' else ('f32', a.astype('<f4'))
        b.tofile(f'{p}/{k}.{ext}'); files[k] = {'file': f'{k}.{ext}', 'shape': list(a.shape)}
    json.dump({**meta, 'files': files}, open(f'{p}/case.json', 'w'), indent=1)
f32 = lambda a: np.asarray(a, np.float32).astype(np.float64)
sig = lambda x: 1/(1+np.exp(-x))
silu = lambda x: x*sig(x)
rms = lambda x, eps=1e-6: x/np.sqrt((x*x).mean(-1, keepdims=True)+eps)

# ---- quants -----------------------------------------------------------------------------------------------
def blocks(t, n_out, n_in):
    bs, ts = GGML_QUANT_SIZES[t]
    raw = rng.integers(0, 256, (n_out, n_in//bs, ts), dtype=np.uint8)
    # scales: every f16 'd' field gets a small finite value, everything else stays random (all index values are valid)
    d = (rng.uniform(0.002, 0.03, raw.shape[:2])).astype('<f2').view(np.uint8).reshape(*raw.shape[:2], 2)
    if t == T.IQ1_M:  # its f16 scale is cut in four nibbles: the top ones of the four u16 at the end of the block
        h = d.copy().view('<u2')[..., 0]; sc = raw[..., 48:56].copy().view('<u2')
        for i in range(4): sc[..., i] = (sc[..., i] & 0x0fff) | (((h >> (4*i)) & 15) << 12).astype('<u2')
        raw[..., 48:56] = sc.view(np.uint8); return raw.reshape(n_out, -1)
    raw[..., 0:2] = d
    if t in (T.Q4_K, T.Q5_K): raw[..., 2:4] = d[..., :]
    return raw.reshape(n_out, -1)
def deq(t, raw): return quants.dequantize(raw, t).astype(np.float64)
for t in (T.IQ1_S, T.IQ1_M, T.IQ2_XXS, T.IQ2_XS, T.IQ2_S, T.Q4_K, T.Q5_K, T.Q8_0, T.IQ4_NL):
    for n_in, n_out in ((512, 64), (2048, 260)):
        raw = blocks(t, n_out, n_in); w = deq(t, raw); assert np.isfinite(w).all()
        x = f32(rng.normal(0, 1, (5, n_in)))
        put(f'mm_{t.name}_{n_in}x{n_out}', dict(ggml_type=int(t), n_in=n_in, n_out=n_out, rows=5, row_bytes=raw.shape[1]),
            w=raw, w_dequant_first_rows=w[:2], x=x, y=x @ w.T)
# the routed experts: router softmax over all experts, best k, weights renormalised over the k, silu gate, weighted sum
for tn, (tg, td) in {'iq1s_iq2xxs': (T.IQ1_S, T.IQ2_XXS), 'iq2xxs_iq2xs': (T.IQ2_XXS, T.IQ2_XS), 'iq1m_iq2s': (T.IQ1_M, T.IQ2_S)}.items():
    D, F, E, K, R = 512, 256, 32, 8, 6
    gate, up = [np.stack([blocks(tg, F, D) for _ in range(E)]) for _ in range(2)]
    down = np.stack([blocks(td, D, F) for _ in range(E)])
    g, u, dn = [np.stack([deq(t, a) for a in arr]) for t, arr in ((tg, gate), (tg, up), (td, down))]
    router = f32(rng.normal(0, 0.12, (E, D))); x = f32(rng.normal(0, 1, (R, D)))
    logits = x @ router.T; p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    ids = np.argsort(-p, 1, kind='stable')[:, :K]; pw = np.take_along_axis(p, ids, 1); pw /= pw.sum(1, keepdims=True)
    y = np.stack([sum(pw[r, j] * (dn[e] @ (silu(g[e] @ x[r]) * (u[e] @ x[r]))) for j, e in enumerate(ids[r])) for r in range(R)])
    put(f'moe_{tn}', dict(n_embd=D, n_ff=F, experts=E, used=K, rows=R, gate_up_type=int(tg), down_type=int(td),
        layout='w[expert][n_out][row_bytes], experts one after another'), gate=gate, up=up, down=down, router=router, x=x,
        router_logits=logits, ids=ids, weights=pw, y=y)

# ---- hyper-connections (hc=4 streams) ---------------------------------------------------------------------
D, HC, LR = 256, 4, 32
for rows in (1, 7):
    h = f32(rng.normal(0, 1.5, (rows, HC, D))); gam = f32(rng.uniform(.5, 1.5, (HC, D)))
    down_inj = f32(rng.normal(0, .05, (LR+HC, HC*D))); up = f32(rng.normal(0, .3, (HC*D, LR))); blk = f32(rng.normal(0, 1, (rows, D)))
    xn = (rms(h)*gam).reshape(rows, -1); li = (xn @ down_inj.T)/HC; lo = silu(li[:, :LR]); inj = li[:, LR:]
    gt = lo @ up.T; mixed = (xn*sig(gt)).reshape(rows, HC, D).mean(1); out = h + blk[:, None]*(2*sig(inj))[..., None]
    put(f'hc_{rows}', dict(rows=rows, n_embd=D, hc=HC, low_rank=LR, eps=1e-6,
        steps='xn=rms_norm(h per stream)*gamma; li=(xn@down_inject)/hc; lo=silu(li[:lr]); inject=li[lr:]; gate=lo@up; mixed=mean over streams of xn*sigmoid(gate); out=h+block*2*sigmoid(inject)'),
        h=h, gamma=gam, down_inject=down_inj, up=up, block_out=blk, xn=xn, down_inject_raw=xn @ down_inj.T, lo=lo, inject=inj, gate=gt, mixed=mixed, h_out=out)

# ---- gated delta net (linear attention) -------------------------------------------------------------------
def gdn(rows, HK, HV, S, conv0, st0, W):
    Q, V = HK*S, HV*S; C = 2*Q+V
    seq = np.concatenate([conv0, W['qkv']]); cv = np.stack([(seq[t:t+4]*W['conv'].T).sum(0) for t in range(rows)]); cs = silu(cv)
    l2 = lambda a: a/np.sqrt((a*a).sum(-1, keepdims=True)+1e-6)
    q = l2(cs[:, :Q].reshape(rows, HK, S)); k = l2(cs[:, Q:2*Q].reshape(rows, HK, S)); v = cs[:, 2*Q:].reshape(rows, HV, S)
    beta = sig(W['beta']); g = np.log1p(np.exp(W['alpha']+W['dt']))*W['a']
    st = st0.copy(); y = np.zeros((rows, HV, S))
    for t in range(rows):
        for hh in range(HV):
            kk, qq = k[t, hh % HK], q[t, hh % HK]
            m = st[hh]*np.exp(g[t, hh]); m = m+np.outer((v[t, hh]-m @ kk)*beta[t, hh], kk); st[hh] = m
            y[t, hh] = (m @ qq)/np.sqrt(S)
    out = rms(y)*W['norm']*sig(W['z'].reshape(rows, HV, S))
    return dict(conv_out=cv, q=q, k=k, v=v, beta_sig=beta, gate=g, y=y, out=out.reshape(rows, -1), conv_state_out=seq[-3:], state_out=st)
S, HK, HV = 128, 4, 8; C = 2*HK*S+HV*S
base = dict(conv=f32(rng.normal(0, .4, (C, 4))), dt=f32(rng.normal(0, .5, HV)), a=f32(-rng.uniform(.02, 1, HV)), norm=f32(rng.uniform(.5, 1.5, S)))
c0 = np.zeros((3, C)); s0 = np.zeros((HV, S, S))
for rows, name in ((1, 'one'), (9, 'chunk')):
    W = dict(base, qkv=f32(rng.normal(0, 1, (rows, C))), z=f32(rng.normal(0, 1, (rows, HV*S))), beta=f32(rng.normal(0, 1, (rows, HV))), alpha=f32(rng.normal(0, 1, (rows, HV))))
    s0, c0 = f32(s0), f32(c0); r = gdn(rows, HK, HV, S, c0, s0, W)
    put(f'gdn_{name}', dict(rows=rows, k_heads=HK, v_heads=HV, head_dim=S, conv_kernel=4, eps=1e-6,
        layout='qkv channels: q then k then v; conv[c][j] multiplies history oldest first; state[v_head][value row][key col]; value head h uses key head h % k_heads',
        l2='x / sqrt(sum(x*x) + eps)'), conv_state_in=c0, state_in=s0, **W, **r)
    c0, s0 = r['conv_state_out'], r['state_out']

# ---- PLE: rows of the n-gram table, then the injection ----------------------------------------------------
mult = [23703573157769, 20109073645365, 8052911324071]; EOS = 248044
off = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
voc = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
toks = [int(x) for x in rng.integers(0, 248000, 40)]; toks[7] = toks[19] = toks[20] = EOS; toks[0] = 0; toks[30] = 248319
rows_ = []
for i, t in enumerate(toks):
    c, cut = [t], False
    for s in (1, 2):
        p = toks[i-s] if i-s >= 0 and not cut else -1
        cut = cut or p < 0 or p == EOS; c.append(EOS if cut else p)
    r = []
    for n in (2, 3):
        m = 0
        for j in range(n): m ^= (c[j]*mult[j]) & (2**64-1)
        r += [m % voc[(n-2)*8+g] + off[(n-2)*8+g] for g in range(8)]
    rows_.append(r)
put('ple_rows', dict(eos=EOS, multipliers=[str(m) for m in mult], head_offsets=off, head_vocab_sizes=voc, ngram_size=3, heads_per_ngram=8), tokens=np.array(toks, np.uint32), rows=np.array(rows_, np.uint32))
raw = blocks(T.IQ4_NL, 48, 128)
put('ple_table', dict(ggml_type=20, dim=128, rows=48, row_bytes=raw.shape[1]), table=raw, dequant=deq(T.IQ4_NL, raw))
D, rows, hist = 256, 13, 9
h = f32(rng.normal(0, 1, (rows, HC, D))); key = f32(rng.normal(0, 1, (rows, HC*D))); val = f32(rng.normal(0, 1, (rows, D)))
nk, nq, nc = [f32(rng.uniform(.5, 1.5, (HC, D))) for _ in range(3)]; cw = f32(rng.normal(0, .3, (HC*D, 4))); cs = f32(rng.normal(0, .5, (hist, HC*D)))
s = (rms(key.reshape(rows, HC, D))*nk*(rms(h)*nq)).sum(-1)/np.sqrt(D); ga = sig(np.sign(s)*np.sqrt(np.maximum(np.abs(s), 1e-6)))
gated = val[:, None]*ga[..., None]; nz = (rms(gated)*nc).reshape(rows, -1); pad = np.concatenate([cs, nz])
co = np.stack([sum(cw[:, k]*pad[t+hist-(3-k)*3] for k in range(4)) for t in range(rows)])
put('ple_inject', dict(rows=rows, n_embd=D, hc=HC, kernel=4, dilation=3, history=hist, eps=1e-6,
    steps='s=sum(norm(key)*norm(h))/sqrt(n_embd); g=sigmoid(sign(s)*sqrt(max(|s|,1e-6))); gated=value*g; c=silu(causal conv, dilation 3, of norm(gated)); out=h+gated+c'),
    h=h, key=key, value=val, norm_key=nk, norm_query=nq, norm_conv=nc, conv=cw, conv_state_in=cs, gate=ga, conv_out=co, conv_state_out=pad[-hist:], h_out=h+gated+silu(co).reshape(rows, HC, D))

# ---- gated attention and the sparse choice ----------------------------------------------------------------
def rope(x, pos, base=1e7, nd=64):
    n = min(nd, x.shape[-1]); hf = n//2; f = base**(-np.arange(hf)*2/n); a = np.asarray(pos, np.float64).reshape(-1, *[1]*(x.ndim-1))*f
    y = x.copy(); y[..., :hf] = x[..., :hf]*np.cos(a)-x[..., hf:n]*np.sin(a); y[..., hf:n] = x[..., :hf]*np.sin(a)+x[..., hf:n]*np.cos(a); return y
def attn(name, past, rows, H, KV, HD, budget, IH=4, ID=128, kp=4):
    n = past+rows; qf = f32(rng.normal(0, 1, (n, H, 2*HD))); k = f32(rng.normal(0, 1, (n, KV, HD))); v = f32(rng.normal(0, 1, (n, KV, HD)))
    qn, kn = [f32(rng.uniform(.5, 1.5, HD)) for _ in range(2)]; iqn, ikn = [f32(rng.uniform(.5, 1.5, ID)) for _ in range(2)]
    iq = f32(rng.normal(0, 1, (n, IH, ID))); ik = f32(rng.normal(0, 1, (n, ID))); pos = np.arange(n)
    q = rope(rms(qf[..., :HD])*qn, pos); kr = rope(rms(k)*kn, pos); gate = sig(qf[..., HD:])
    iqr = rope(rms(iq)*iqn, pos); npool = n//kp
    pk = rope((rms(ik[:npool*kp].reshape(npool, kp, ID).mean(1))*ikn), np.arange(npool)*kp)
    out = np.zeros((rows, H, HD)); keep = np.zeros((rows, n), np.uint32)
    for r in range(rows):
        t = past+r; full = (t+1)//kp                       # only whole blocks at or before this token are scored
        sc = np.maximum(iqr[t] @ pk[:full].T, 0).sum(0)/np.sqrt(ID); nb = min(full, budget//kp)
        for b in np.argsort(-sc, kind='stable')[:nb]: keep[r, b*kp:b*kp+kp] = 1
        keep[r, full*kp:t+1] = 1
        for hh in range(H):
            kk, vv = kr[:, hh//(H//KV)], v[:, hh//(H//KV)]; l = kk @ q[t, hh]/np.sqrt(HD); l[keep[r] == 0] = -np.inf
            p = np.exp(l-l.max()); out[r, hh] = (p/p.sum()) @ vv
    put(name, dict(past=past, rows=rows, heads=H, kv_heads=KV, head_dim=HD, rope_dim=64, rope_base=1e7, eps=1e-6, index_heads=IH, index_dim=ID, block=kp, budget=budget,
        rope='pairs (i, i+rope_dim/2) of the first rope_dim values, the rest is not turned', note='rows 0..past-1 fill the cache first; answers are for the last `rows` tokens; q_full holds q then gate per head; keep[r][cell]=1 for the cells the choice keeps. A pooled key is mean of 4 raw keys, then norm, then rope at the position of its first member.'),
        q_full=qf, k=k, v=v, q_norm=qn, k_norm=kn, index_q=iq, index_k=ik, index_q_norm=iqn, index_k_norm=ikn, q_ready=q[past:], k_ready=kr, pooled=pk, keep=keep, out=(out*gate[past:]).reshape(rows, -1))
attn('attn_dense_prefill', 0, 11, 4, 2, 256, 2048); attn('attn_dense_step', 37, 1, 4, 2, 256, 2048)
attn('attn_sparse_step', 201, 1, 4, 2, 256, 32); attn('attn_sparse_chunk', 90, 6, 4, 2, 256, 32)
print(len(os.listdir(OUT)), 'cases')
