import json,glob,numpy as np,os
bad=0;n=0
for c in sorted(glob.glob('vec/*/case.json')):
    d=os.path.dirname(c); m=json.load(open(c)); a={k:np.fromfile(f"{d}/{v['file']}",{'f32':'<f4','u32':'<u4','bin':'u1'}[v['file'].split('.')[-1]]).reshape(v['shape']) for k,v in m['files'].items()}
    for k,v in a.items():
        n+=1
        if v.dtype.kind=='f' and not np.isfinite(v).all(): bad+=1; print('NOT FINITE',d,k)
    if 'w_dequant_first_rows' in a:
        w=a['w_dequant_first_rows'].astype('f8'); y=np.array([[float(sum(p*q for p,q in zip(r,s))) for s in w] for r in a['x'].astype('f8')])
        e=abs(y-a['y'][:,:2]).max()/abs(y).max(); bad+=e>1e-6
        if e>1e-6: print('MISMATCH',d,e)
    if d.endswith(('hc_7','hc_1')):
        y=np.einsum('ri,oi->ro',a['xn'].astype('f8'),a['down_inject'].astype('f8'),optimize=False); e=abs(y-a['down_inject_raw']).max()/abs(y).max(); print(d,'einsum',e); bad+=e>1e-5
print(n,'arrays, problems:',bad)
