"""Cross-check regenerated stress outputs against article v8 tables 4 and 5."""
from pathlib import Path
import numpy as np
import pandas as pd
import argparse
import json
from scipy.stats import spearmanr, rankdata, pearsonr
from docx import Document

def main(folder,old_folder,article):
    folder=Path(folder); old_folder=Path(old_folder)
    nets=pd.read_csv(folder/'stress_networks.csv')
    sc=pd.read_csv(folder/'stress_scenarios.csv')
    s=pd.read_csv(folder/'stress_summary.csv')
    assert len(nets)==33 and set(nets.p)=={0,.05,.1,.15,.2}
    assert len(sc)==33330 and len(s)==660
    assert not sc.duplicated(['network','attack','k','scenario']).any()
    assert set(sc.network)==set(nets.network)
    assert (sc.groupby(['network','attack','k']).size().unstack('attack')==[100,1]).all().all()
    # Full verification against original 17-network scenario file, not just aggregates.
    old=pd.read_csv(old_folder/'stress_scenarios.csv')
    common=sc.merge(old,on=['network','attack','k','scenario'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(common)==len(old)==17170
    maxerrs={}
    for col in ['served_pct','E','att']:
        a=common[col+'_new']; b=common[col+'_old']
        maxerrs[col]=float((a-b).abs().max())
        assert np.allclose(a,b,rtol=0,atol=1e-10,equal_nan=True), f'Original mismatch {col}'
    print('Original historical scenario comparisons',len(common),maxerrs)
    doc=Document(article)
    def table(index):
        return [[''.join(c._tc.xpath('.//w:t/text() | .//m:t/text()')) for c in r.cells] for r in doc.tables[index].rows]
    raw4=table(3); raw5=table(4)
    paper4={}
    attack=None
    for row in raw4[1:]:
        key=row[0]
        if key.startswith('Random disruptions'):attack='random';continue
        if key.startswith('Targeted disruptions'):attack='targeted';continue
        p=0 if key=='R0' else float(key.strip('p=%'))/100
        paper4[(attack,p)]=[float(x.strip('%+').replace('−','-')) if x not in ('–','-','') else None for x in row[1:]]
    m=s.groupby(['attack','p','k']).served_pct_mean.mean().rename('served_pct_mean')
    base=s[s.network=='R0'].set_index(['attack','k']).served_pct_mean
    tests4=[]
    wide4=[]
    labels=['k=1','k=5','k=10','Average relative gain (%)','Maximum relative gain (%)','Below R0 (count)']
    for (a,p),pv in paper4.items():
        vals=m.loc[(a,p)]
        vs=s[(s.attack==a)&(s.p==p)]
        bs=base.loc[a]
        rel=100*(vals-bs)/bs
        below=int(sum(vs.served_pct_mean < vs.k.map(bs)-1e-9))
        nv=[vals.loc[1],vals.loc[5],vals.loc[10],rel.mean(),rel.max(),below]
        for j,(label,x,y) in enumerate(zip(labels,pv,nv)):
            if x is None:continue
            r=round(float(y),0 if j==5 else 1)
            tests4.append(dict(attack=a,p=p,metric=label,article=x,recomputed=float(y),rounded=r,match=(r==x)))
        wide4.append([a,p,*[round(float(x),1) for x in nv[:5]],below])
    d4=pd.DataFrame(tests4);d4.to_csv(folder/'table4_crosscheck.csv',index=False)
    pd.DataFrame(wide4,columns=['attack','p','served_k1','served_k5','served_k10','average_gain_pct','max_gain_pct','below_R0']).to_csv(folder/'table4_recomputed.csv',index=False)
    print('Table 4:',int(d4.match.sum()),'/',len(d4),'matches');print(d4[~d4.match].to_string(index=False))
    paper5={row[0]:[float(x.replace('−','-')) for x in row[1:]] for row in raw5[2:]}
    tests5=[];wide5=[]
    for label,col in [('CEF','CEF'),('CEF2','CEF2'),('Exposed demand','exposure_pct'),('ATT','att')]:
        values=[]
        for a in ['random','targeted']:
            y=s[s.attack==a].groupby('network').served_pct_mean.mean().rename('y')
            df=nets.merge(y,on='network',validate='one_to_one')
            allrho=spearmanr(df[col],df.y).statistic
            des=df[df.policy=='rl'].copy()
            des['rx']=rankdata(des[col]); des['ry']=rankdata(des.y)
            des['rx']=des.rx-des.groupby('p').rx.transform('mean')
            des['ry']=des.ry-des.groupby('p').ry.transform('mean')
            withinrho=pearsonr(des.rx,des.ry).statistic
            values.extend([allrho,withinrho])
        for a,scope,x,y in zip(['random','random','targeted','targeted'],['all','within_p','all','within_p'],paper5[label],values):
            r=round(float(y),2)
            tests5.append(dict(indicator=label,attack=a,scope=scope,article=x,recomputed=float(y),rounded=r,match=r==x))
        wide5.append([label,*values])
    d5=pd.DataFrame(tests5);d5.to_csv(folder/'table5_crosscheck.csv',index=False)
    pd.DataFrame(wide5,columns=['indicator','random_all','random_within_p','targeted_all','targeted_within_p']).to_csv(folder/'table5_recomputed.csv',index=False)
    print('Table 5:',int(d5.match.sum()),'/',len(d5),'matches');print(d5.to_string(index=False))
    result={'networks':len(nets),'scenarios':len(sc),'random':int((sc.attack=='random').sum()),'targeted':int((sc.attack=='targeted').sum()),'historical_scenarios_checked':len(common),'historical_max_abs_errors':maxerrs,'table4_cells':len(d4),'table4_match':int(d4.match.sum()),'table5_cells':len(d5),'table5_match':int(d5.match.sum())}
    (folder/'verification_summary.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder');a.add_argument('old_folder');a.add_argument('article');args=a.parse_args();main(args.folder,args.old_folder,args.article)
