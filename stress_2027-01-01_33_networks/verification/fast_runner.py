"""Accelerated scenario-only evaluation; original base evaluation and scenario definitions remain unchanged."""
import ctypes as C
from pathlib import Path
import numpy as np
import stress_core as S
import copy
from functools import lru_cache
HERE=Path(__file__).resolve().parent
lib=C.CDLL(str(HERE/'fast_stress.so'))
I=np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
D=np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
lib.stress_eval.argtypes=[C.c_int,I,I,I,I,I,I,C.c_int,I,I,D,I,I,D,D,D]
lib.stress_eval.restype=C.c_int
def arr(xs):return np.array(xs,dtype=np.int32)
def flat(rows):
    x=[]; off=[0]
    for row in rows:
        x.extend(row);off.append(len(x))
    return arr(off),arr(x)
@lru_cache(maxsize=1)
def fixed():
    c=S._ctx()
    ods=[(o,d,w) for o in c['TD_dict'] for d,w in c['TD_dict'][o].items()]
    os,ds,ws=zip(*ods)
    sp=[c['v8']._fast_sp(c['TT_dict'],o,d) for o,d,w in ods]
    soff,snodes=flat([s[1] for s in sp])
    return len(ods),arr(os),arr(ds),np.array(ws,dtype=np.float64),soff,snodes,np.array([s[0] for s in sp],dtype=np.float64),np.array(c['TTl'],dtype=np.float64)
@lru_cache(maxsize=4096)
def posroutes(n):
    return flat([list(set(range(n)).difference([i,j])) for i in range(n) for j in range(n)])
def scenario_metrics(routes):
    # same canonicalisation and transfer-stop enumeration as evaluate_detailed
    rr=[[i for i in r if i!=-1] for r in [list(t) for t in set(tuple(x) for x in routes)] if len(r)>=2]
    off,nodes=flat(rr)
    n=len(rr)
    tr_off,tr_nodes=flat([list(set(r1).intersection(r2)) if r2!=r1 else [] for r1 in rr for r2 in rr])
    pr_off,pr_nodes=posroutes(n)
    out=np.empty(3,dtype=np.float64)
    status=lib.stress_eval(n,off,nodes,tr_off,tr_nodes,pr_off,pr_nodes,*fixed(),out)
    if status:
        x=S.evaluate_detailed(routes)
        return x['served_pct'],x['E'],x['att']
    return tuple(map(float,out))
def job(args):
    n,r,a,k,i,links=args
    val=scenario_metrics(S.cut_routes(r,[tuple(l) for l in links]))
    return dict(network=n,attack=a,k=k,scenario=i,served_pct=val[0],E=val[1],att=val[2])
