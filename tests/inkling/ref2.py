"""Slow reference for Inkling 2 Mini (GGUF arch inkling2_loop), numpy, whole prompt at once (causal, no KV cache).
Written from llama.cpp's inkling2.cpp / inkling2-loop.cpp (MIT). Usage: ref.py MODEL TOKENS.json OUT.npz [dump]"""
import sys, os, json, struct, re, time, types
import numpy as np
from concurrent.futures import ThreadPoolExecutor
_p = types.ModuleType('gguf'); _p.__path__ = [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gguf_formats')]; sys.modules['gguf'] = _p
from gguf.constants import GGMLQuantizationType as T, GGML_QUANT_SIZES
from gguf import quants
F = np.float32
class Model:
    def __init__(s, path):
        f = open(path, 'rb'); assert f.read(4) == b'GGUF'
        _, nt, nk = struct.unpack('<IQQ', f.read(20))
        S = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
        def st(): n, = struct.unpack('<Q', f.read(8)); return f.read(n).decode('utf8', 'replace')
        def val(t):
            if t == 8: return st()
            if t == 9:
                et, n = struct.unpack('<IQ', f.read(12)); return [val(et) for _ in range(n)]
            return struct.unpack('<'+S[t], f.read(struct.calcsize('<'+S[t])))[0]
        s.kv = {}
        for _ in range(nk):
            k = st(); t, = struct.unpack('<I', f.read(4)); s.kv[k] = val(t)
        s.t = {}
        for _ in range(nt):
            n = st(); d, = struct.unpack('<I', f.read(4)); dims = struct.unpack('<%dQ' % d, f.read(8*d)); ty, off = struct.unpack('<IQ', f.read(12))
            s.t[n] = (dims[::-1], T(ty), off)
        al = s.kv.get('general.alignment', 32); s.base = (f.tell()+al-1)//al*al
        s.mm = np.memmap(path, np.uint8, 'r')
    def raw(s, n, i=None):
        shape, ty, off = s.t[n]; bs, ts = GGML_QUANT_SIZES[ty]; rb = shape[-1]//bs*ts
        if i is not None: off += i*rb*int(np.prod(shape[1:-1])); shape = shape[1:]
        a = s.mm[s.base+off : s.base+off+rb*int(np.prod(shape[:-1]))]
        return a.reshape(*shape[:-1], rb), ty, shape
    def get(s, n, i=None):
        a, ty, shape = s.raw(n, i)
        if ty == T.F32: return np.frombuffer(a.tobytes(), '<f4').reshape(shape)
        return quants.dequantize(np.ascontiguousarray(a), ty).reshape(shape).astype(F)
sig = lambda x: 1/(1+np.exp(-x))
def rms(x, eps): return x/np.sqrt((x.astype(np.float64)**2).mean(-1, keepdims=True)+eps).astype(F)
def smax(x):
    x = x-x.max(-1, keepdims=True); e = np.exp(x); return e/e.sum(-1, keepdims=True)
def run(m, toks, dump=None, workers=6, tap=None, slots=()):
    now = [None]; T_ = lambda kind, **a: tap(kind, now[0], a) if tap and now[0] in slots else None
    kv = lambda k: m.kv['inkling2_loop.'+k]
    find = lambda w: next(v for k, v in m.kv.items() if k.endswith(w))
    D = kv('embedding_length'); H = kv('attention.head_count'); G = kv('attention.head_count_kv'); hd = kv('attention.key_length')
    H, G = [x[0] if isinstance(x, list) else x for x in (H, G)]
    eps = find('attention.layer_norm_rms_epsilon'); qk = find('qk_clip'); rc = find('relative_clip'); fl = find('log_scale_floor'); al = find('log_scale_alpha')
    ext_full = find('relative_extent'); W = find('sliding_window'); pat = next(v for k, v in m.kv.items() if 'sliding_window' in k and isinstance(v, list))
    bsz = find('attn_res.block_size') if any(k.endswith('attn_res.block_size') for k in m.kv) else find('block_size')
    s0, s1, cnt = find('loop.start'), find('loop.end'), find('loop.count')
    beta, lb = find('situ_beta'), find('situ_linear_beta'); esc = find('expert_weights_scale'); cap = find('final_logit_softcapping'); K = find('expert_used_count'); K = K[0] if isinstance(K, list) else K
    NL = kv('block_count'); NC = find('shortconv.l_cache'); vocab = find('vocab_size_unpadded')
    if dump is not None: dump['hparams'] = json.dumps(dict(D=D,H=H,G=G,hd=hd,eps=eps,qk=qk,rc=rc,fl=fl,al=al,ext=ext_full,W=W,pat=[bool(x) for x in pat],bsz=bsz,s0=s0,s1=s1,cnt=cnt,beta=beta,lb=lb,esc=esc,cap=cap,K=K,NC=NC,vocab=vocab))
    toks = np.asarray(toks); N = len(toks); pool = ThreadPoolExecutor(workers)
    e, ty, sh = m.raw('token_embd.weight'); x = quants.dequantize(np.ascontiguousarray(e[toks]), ty).reshape(N, D).astype(F)
    x = rms(x, eps)*m.get('token_embd_norm.weight')
    pos = np.arange(N); tau = (1+al*np.log(np.maximum(1, (pos+1)/fl))).astype(F)
    dist = pos[:, None]-pos[None, :]
    def mix(blocks, cur, q):                     # q [D] or [nq, D] -> [N, D] or [nq, N, D]
        st = np.stack([rms(b, 1e-6) for b in blocks]+[rms(cur, 1e-6)], 1)      # [N, S, D]
        q2 = q.reshape(-1, D); w = smax(np.einsum('nsd,qd->nqs', st, q2, optimize=True)/np.sqrt(D))
        r = np.einsum('nqs,nsd->qnd', w, st, optimize=True).astype(F); T_('mix', states=np.stack(blocks+[cur], 1), query=q2, y=r); return r[0] if q.ndim == 1 else r
    def conv(c, w, dyn=None):                    # c [N, C], w [C, NC]; tap NC-1 is the current token
        p = np.concatenate([np.zeros((NC-1, c.shape[1]), F), c])
        out = sum(p[i:i+N]*w[:, i] for i in range(NC))
        if dyn is not None:
            h = dyn.shape[1]//NC; dyn = dyn.reshape(N, h, NC)
            for lag in range(NC): out = out+(p[NC-1-lag:NC-1-lag+N].reshape(N, h, -1)*dyn[:, :, lag:lag+1]).reshape(N, -1)
        y = ((c+out)/np.sqrt((2 if dyn is not None else 1)*NC+1)).astype(F); T_('conv', x=c, w=w, y=y, **({} if dyn is None else {'taps': dyn})); return y
    def clip(v, t): return v*(t/np.maximum(np.sqrt((v.astype(np.float64)**2).sum(-1, keepdims=True)), t)).astype(F)
    def control(c, msg, p, name):
        g = np.concatenate([rms(c, 1e-6), rms(msg, 1e-6)], 1) @ m.get(f'blk.{p}.loop_{name}_ctrl_down.weight').T
        gain = np.tanh(g @ m.get(f'blk.{p}.loop_{name}_ctrl_gain.weight').T); fo = np.tanh(g @ m.get(f'blk.{p}.loop_{name}_ctrl_forget.weight').T)
        y = c-fo*c+gain*msg; T_('control', x=c, msg=msg, down=m.get(f'blk.{p}.loop_{name}_ctrl_down.weight'), gain=m.get(f'blk.{p}.loop_{name}_ctrl_gain.weight'), forget=m.get(f'blk.{p}.loop_{name}_ctrl_forget.weight'), y=y); return y
    def layer(slot, p, cur, blocks, msgs):
        now[0] = slot; g = lambda n: m.get(f'blk.{p}.{n}'); swa = bool(pat[p]); inp = cur
        if p > 0:
            r = mix(blocks, cur, g('attn_res_query.weight')); I = [r]*3 if swa else [r[0], r[1], r[2]]
        else: I = [cur]*3
        if msgs is not None: I = [control(I[j], msgs[j], p, 'qkv'[j]) for j in range(3)]
        I = [rms(I[j], eps)*g('attn_norm.weight' if swa else f'attn_{"qkv"[j]}_inp_norm.weight') for j in range(3)]
        mm = lambda j, n: I[j] @ g(n).T
        qr = mm(0, 'attn_q.weight'); q = qr.reshape(N, H, hd)*g('attn_q_clip.weight'); q = clip(q, qk)
        k = conv(mm(1, 'attn_k.weight'), g('attn_k_conv.weight'), None if swa else mm(1, 'attn_k_conv_proj.weight')); kr = k; k = clip(k.reshape(N, G, hd), qk)
        v = conv(mm(2, 'attn_v.weight'), g('attn_v_conv.weight'), None if swa else mm(2, 'attn_v_conv_proj.weight')); vr = v; v = rms(v.reshape(N, G, hd), eps)
        rr_ = mm(0, 'attn_rel.weight'); r = clip(rr_.reshape(N, H, -1)*g('attn_rel_clip.weight'), rc)
        if not swa: q = q*tau[:, None, None]; r = r*tau[:, None, None]
        ext = W if swa else ext_full
        tab = np.concatenate([g('attn_rel_bias.weight'), np.zeros((1, r.shape[-1]), F)])       # [ext+1, n_rel], the last row is zero
        idx = np.where((dist >= 0) & (dist < ext), dist, ext); sink = mm(0, 'attn_sink_proj.weight')
        out = np.empty((N, H, hd), F)
        def head(h):
            kk, vv = k[:, h//(H//G)], v[:, h//(H//G)]
            s = (q[:, h] @ kk.T)/np.sqrt(hd)+np.take_along_axis(r[:, h] @ tab.T, idx, 1)-sink[:, h:h+1]
            s = np.where((dist < 0) | ((dist >= W) if swa else False), -np.inf, s).astype(np.float64)
            mx = np.maximum(s.max(-1, keepdims=True), 0); ex = np.exp(s-mx); out[:, h] = (ex/(np.exp(-mx)+ex.sum(-1, keepdims=True))) @ vv
        list(pool.map(head, range(H)))
        gr = mm(0, 'attn_gate.weight'); a = out.reshape(N, -1)*sig(gr); T_('attn', q=qr, k=kr, v=vr, r=rr_, sink=sink, gate=gr, q_clip=g('attn_q_clip.weight'), rel_clip=g('attn_rel_clip.weight'), rel_bias=g('attn_rel_bias.weight'), full=np.array([0 if swa else 1], np.uint32), y=a); a = conv(a @ g('attn_output.weight').T, g('attn_post_conv.weight'))
        if p % bsz == 0: blocks.append(inp); cur = a
        else: cur = inp+a
        ffn_in = cur; f = mix(blocks, cur, g('ffn_res_query.weight'))
        if msgs is not None: f = control(f, msgs[3], p, 'ffn')
        f = rms(f, eps)*g('ffn_norm.weight')
        pr = sig(f @ g('ffn_gate_inp.weight').T); ids = np.argsort(-(pr+g('exp_probs_b.bias')), 1, kind='stable')[:, :K]
        w = np.take_along_axis(pr, ids, 1); w = w/(w.sum(1, keepdims=True)+1e-20)*esc
        y = np.zeros((N, D), F)
        def expert(e):
            rr, j = np.nonzero(ids == e); gu = f[rr] @ m.get(f'blk.{p}.ffn_gate_up_exps.weight', e).T; n = gu.shape[1]//2; ga, up = gu[:, :n], gu[:, n:]
            h = beta*np.tanh(ga/beta)*sig(ga)*(lb*np.tanh(up/lb)); return rr, (h @ m.get(f'blk.{p}.ffn_down_exps.weight', e).T)*w[rr, j][:, None]
        for rr, o in pool.map(expert, np.unique(ids)): y[rr] += o
        T_('moe', x=f, ids=ids.astype(np.uint32), weights=w, y=y, layer=np.array([p], np.uint32));
        cur = ffn_in+conv(y, g('ffn_post_conv.weight'))
        if dump is not None: dump[f'l{slot}'] = cur[-1].copy(); dump[f'ids{slot}'] = ids[-1].copy(); dump[f'attn{slot}'] = a[-1].copy()
        return cur
    blocks = []; t0 = time.time()
    for il in range(s0): x = layer(il, il, x, blocks, None)
    pre, preb = x, list(blocks); bank = None
    for ps in range(cnt):
        if ps: bank = blocks[len(preb)+1:]; bo = x; x = pre; blocks = list(preb)
        for ip in range(s0, s1):
            slot = ip if ps == 0 else NL+(ps-1)*(s1-s0)+ip-s0
            x = layer(slot, ip, x, blocks, mix(bank, bo, m.get(f'blk.{ip}.loop_msg_query.weight')) if ps else None)
        now[0] = None; print(f'pass {ps} {time.time()-t0:.0f}s', file=sys.stderr, flush=True)
    for il in range(s1, NL): x = layer(il, il, x, blocks, None)
    now[0] = None
    x = rms(mix(blocks, x, m.get('output_res_query.weight')), eps)*m.get('output_norm.weight')
    lg = x[-4:] @ m.get('output.weight')[:vocab].T; return cap*np.tanh(lg/cap)
if __name__ == '__main__':
    m = Model(sys.argv[1]); sets = json.load(open(sys.argv[2])); d = {}
    for name, toks in sets.items():
        dd = {} if 'dump' in sys.argv else None; lg = run(m, toks, dd); d[name+'.logits'] = lg
        for k, v in (dd or {}).items(): d[f'{name}.{k}'] = v
        top = np.argsort(-lg[-1])[:5]; print(name, len(toks), [(int(i), round(float(lg[-1][i]), 3)) for i in top], flush=True)
    np.savez(sys.argv[3], **d)
