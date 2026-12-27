"""Answer sheets for the Inkling kernels, from the real file and the reference that was checked against llama.cpp. gen.py MODEL SETS.json OUT"""
import sys, os, json, numpy as np, ref2
from ref2 import Model, run, T, quants, GGML_QUANT_SIZES
m = Model(sys.argv[1]); sets = json.load(open(sys.argv[2])); OUT = sys.argv[3]; rng = np.random.default_rng(20261227); cnt = {}
def put(d, meta, **arr):
    p = f'{OUT}/{d}'; os.makedirs(p, exist_ok=True); files = {}
    for k, a in arr.items():
        a = np.asarray(a); ext, b = ('bin', a) if a.dtype == np.uint8 else ('u32', a.astype('<u4')) if a.dtype.kind in 'iu' else ('f32', a.astype('<f4'))
        b.tofile(f'{p}/{k}.{ext}'); files[k] = {'file': f'{k}.{ext}', 'shape': list(a.shape)}
    json.dump({**meta, 'files': files}, open(f'{p}/case.json', 'w'), indent=1)
part = sys.argv[4] if len(sys.argv) > 4 else 'all'
if part in ('all', 'mm'):
    seen = set()
    for n, (sh, ty, _) in m.t.items():      # one matrix of every format and input width: its first 260 real rows
        if len(sh) < 2 or 'conv.weight' in n or 'clip' in n or 'query' in n or 'rel_bias' in n or (ty, sh[-1]) in seen: continue
        seen.add((ty, sh[-1])); a = m.raw(n)[0]; a = np.ascontiguousarray(a.reshape(-1, a.shape[-1])[:256 if sh[-2] >= 256 else sh[-2]//4*4])
        w = quants.dequantize(a, ty).astype(np.float64); x = rng.normal(0, 1, (5, sh[-1])).astype(np.float32).astype(np.float64)
        put(f'mm_{ty.name}_{sh[-1]}', dict(tensor=n, ggml_type=int(ty), n_in=sh[-1], n_out=len(a), rows=5, row_bytes=a.shape[1]), w=np.frombuffer(a.tobytes(), np.uint8).reshape(a.shape), x=x, y=x @ w.T)
    for layer in (0, 4, 6, 9, 10, 16):      # routed experts: 12 real experts of one layer
        E, K, R = 12, 8, 6; g = lambda n: m.get(f'blk.{layer}.{n}').astype(np.float64); f = rng.normal(0, 1, (R, 2304)).astype(np.float32).astype(np.float64)
        pr = ref2.sig(f @ g('ffn_gate_inp.weight')[:E].T); ids = np.argsort(-(pr+g('exp_probs_b.bias')[:E]), 1, kind='stable')[:, :K]; w = np.take_along_axis(pr, ids, 1); w = w/(w.sum(1, keepdims=True)+1e-20)*8
        y = np.zeros((R, 2304))
        for r in range(R):
            for j, e in enumerate(ids[r]):
                gu = m.get(f'blk.{layer}.ffn_gate_up_exps.weight', e).astype(np.float64) @ f[r]; ga, up = gu[:1152], gu[1152:]
                y[r] += w[r, j]*(m.get(f'blk.{layer}.ffn_down_exps.weight', e).astype(np.float64) @ (4*np.tanh(ga/4)*ref2.sig(ga)*25*np.tanh(up/25)))
        A, tg, _ = m.raw(f'blk.{layer}.ffn_gate_up_exps.weight'); B, td, _ = m.raw(f'blk.{layer}.ffn_down_exps.weight')
        put(f'moe_{tg.name}_{td.name}', dict(n_embd=2304, n_ff=1152, experts=E, used=K, rows=R, gate_up_type=int(tg), down_type=int(td), layout='[expert][n_out][row_bytes]; gate_up has n_out 2304: gate rows first, then up rows'),
            gate_up=np.array(A[:E]), down=np.array(B[:E]), router=g('ffn_gate_inp.weight')[:E], bias=g('exp_probs_b.bias')[:E], x=f, ids=ids, weights=w, y=y)
if part in ('all', 'taps'):
    def tapper(tag, tail):
        def tap(kind, slot, a):
            if kind == 'moe' or (tail and kind != 'attn'): return
            k = (tag, slot, kind); cnt[k] = cnt.get(k, 0)+1; put(f'{kind}_{tag}_slot{slot}_{cnt[k]}', dict(slot=slot), **a)
        return tap
    run(m, sets['short'], tap=tapper('short', False), slots=(0, 4, 5, 24, 29), workers=4)
if part in ('all', 'long'):
    def tap(kind, slot, a):
        if kind != 'attn': return
        N = len(a['q']); a = dict(a)
        for k in ('q', 'r', 'sink', 'gate', 'y'): a[k] = a[k][-8:]           # all cells of k and v, but only the last 8 questions
        put(f'attn_long_slot{slot}', dict(slot=slot, first_row=N-8), **a)
    d = {}; lg = run(m, sets['long'], d, tap=tap, slots=(0, 5), workers=4); np.savez(OUT+'/../ref_long.npz', **{'long.logits': lg}, **{'long.'+k: v for k, v in d.items()})
