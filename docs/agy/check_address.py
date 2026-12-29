"""Offline address model for N2-070 and N2-098. No shader or driver calls."""
from hashlib import sha256
from pathlib import Path
from itertools import product
import json
HERE=Path(__file__).resolve().parent
def require(cond,msg):
    if not cond:raise ValueError(msg)
def check():
    patch=(HERE/'n2-070-098-address.patch').read_bytes()
    require(sha256(patch).hexdigest()=='ee92c262a5da3658b148460d42db58a4e780c633163c572c93fdfe6ea7cce680','unexpected patch')
    # Integer operations wrap at 32 bits in the shader. No buffer access here.
    mask=(1<<32)-1
    routes={'token_zero':0,'other_tokens':0,'single':0,'contiguous':0,'strided':0}
    witnesses={'all_tokens_zero':0,'single_uses_used_stride':0,'always_flat':0}
    for cols,slots,rows,padding,broadcast in product((576,1152,2304),range(1,129),(32,64,96,2304),(0,7),[False,True]):
        # n_used indexes expert slots and can exceed one even for broadcast vectors.
        ids_stride=slots+padding
        ys=0 if broadcast else (16+cols)//4
        yt=(1 if broadcast else slots)*(16+cols)//4
        ds=rows+padding
        dt=slots*ds+padding
        for group in (*range(slots),slots,slots+1,2*slots-1,15*slots+1):
            t,u=divmod(group,slots)
            before=(t*ids_stride+u,t*yt+u*ys,t*dt+u*ds)
            fast=(group,group*ys,group*ds)
            if group<slots:
                result=fast
                routes['token_zero']+=1
            else:
                token=group//slots
                used=group-token*slots
                result=(token*ids_stride+used,token*yt+used*ys,token*dt+used*ds)
                routes['other_tokens']+=1
            require(before==result,'decode indexing')
            witnesses['all_tokens_zero']+=before!=fast
    for n_b,width,delta,pad in product((1,2,3,4,7,8,16,32,64,128),(576,1152,2304,3072),(0,1,32),(0,19,127)):
        stride=width+delta
        cases=[(stride,n_b*stride+pad),(0,width+pad),(0x80000001,(n_b*0x80000001+pad)&mask)]
        for used,token in cases:
            for g in (*range(n_b*33),0xfffb,0x7fffffff,0xfffffffe,0xffffffff):
                t,u=divmod(g,n_b)
                ref=(t*token+u*used)&mask
                if n_b==1:
                    kind='single'
                    got=g*token
                    witnesses['single_uses_used_stride']+=ref!=((g*used)&mask)
                elif (n_b*used)&mask==token:
                    kind='contiguous'
                    got=g*used
                else:
                    kind='strided'
                    q=g//n_b
                    got=q*token+(g-q*n_b)*used
                routes[kind]+=1
                require(got&mask==ref,'rotation indexing')
                witnesses['always_flat']+=ref!=((g*used)&mask)
    require(min(routes.values())>0 and min(witnesses.values())>0,'missing branch or counterexample')
    return dict(routes=routes,cases=sum(routes.values()),negative_controls=witnesses,patch_sha256=sha256(patch).hexdigest())
if __name__=='__main__': print(json.dumps(check(),sort_keys=True,indent=2))
