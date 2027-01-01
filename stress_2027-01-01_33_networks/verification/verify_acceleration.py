"""Re-run the original Python scenario evaluator for all targeted and two random
scenarios per k on each of the 16 networks not represented in prior data."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import sys
import time
import numpy as np
import pandas as pd
import stress_core as S

def orig_job(args):return S.job_attack(*args)
def main(folder):
    folder=Path(folder)
    nets=S.find_networks(Path(__file__).parent/'results',['rl'],[.05,.15],include_r0=False)
    assert len(nets)==16
    scen=S.random_scenarios(range(1,11),100,2025)
    tasks=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as ex:
        for n in nets:
            for k,i,links in scen:
                if i in (0,99):tasks.append((n['name'],n['routes'],'random',k,i,links))
        bases={name:rank for name,res,rank in ex.map(S.job_base,nets)}
        for n in nets:
            for k in range(1,11):tasks.append((n['name'],n['routes'],'targeted',k,0,bases[n['name']][:k]))
        results=list(ex.map(orig_job,tasks,chunksize=4))
    src=pd.DataFrame(results)
    # Wait until the complete regenerated scenario file is written.
    while not (folder/'stress_summary.csv').is_file(): time.sleep(2)
    dst=pd.read_csv(folder/'stress_scenarios.csv')
    keys=['network','attack','k','scenario']
    comp=src.merge(dst,on=keys,suffixes=('_original','_accelerated'),validate='one_to_one')
    assert len(comp)==480
    for col in ['served_pct','E','att']:
        a=comp[col+'_original'];b=comp[col+'_accelerated'];e=(a-b).abs();comp[col+'_abs_error']=e
        print(col,'max_abs_error',e.max(),flush=True)
        assert np.allclose(a,b,rtol=0,atol=1e-10,equal_nan=True)
    comp.to_csv(folder/'original_python_validation_480.csv',index=False)
    print('Original Python verified 480 new-network scenarios (320 random, 160 targeted)',flush=True)
if __name__=='__main__': main(sys.argv[1])
