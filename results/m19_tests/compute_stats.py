import pandas as pd,numpy as np
from pathlib import Path
U=str(Path(__file__).parent)+'/'
rng=np.random.default_rng(42)
for s in ['text','table']:
    D={k:pd.read_csv(f'{U}{s}_{k}_run_metrics.csv').set_index('qid') for k in ['text','visual','hybrid']}
    n=len(D['text']); idx=rng.integers(0,n,(20000,n))
    for k,d in D.items():
        print(s,k,*[f"{d[c].mean():.3f} [{np.percentile(d[c].values[idx].mean(1),2.5):.3f}, {np.percentile(d[c].values[idx].mean(1),97.5):.3f}]" for c in ['recall_at_k','precision_at_k','mrr_at_k','ndcg_at_k']],sep=' | ')
    for c in ['recall_at_k','mrr_at_k','ndcg_at_k']:
        d=(D['hybrid'][c]-D['text'].loc[D['hybrid'].index,c]).values
        sg=rng.choice([-1,1],(200000,n)); p=(np.sum(np.abs((sg*d).mean(1))>=abs(d.mean())-1e-12)+1)/200001
        ci=np.percentile(d[idx].mean(1),[2.5,97.5]).round(3)
        print(s,'H-T',c,round(d.mean(),3),ci,round(p,4))
    t,h=D['text'].mrr_at_k,D['hybrid'].mrr_at_k.loc[D['text'].index]
    print(s,'down',(h<t).sum(),'up',(h>t).sum(),'lost rank1',((t==1)&(h<1)).sum())

# Table set: resample questions that share the same gold pages together
rng=np.random.default_rng(42)
q=pd.read_csv(U+'table_eval.csv').set_index('qid')
D={k:pd.read_csv(f'{U}table_{k}_run_metrics.csv').set_index('qid') for k in ['text','hybrid']}
for c in ['mrr_at_k','ndcg_at_k']:
    d=D['hybrid'][c]-D['text'][c]
    G=[g.values for _,g in d.groupby(q.gold_evidence_ids.loc[d.index])]
    b=[np.concatenate([G[i] for i in rng.integers(0,len(G),len(G))]).mean() for _ in range(10000)]
    print('cluster',len(G),c,np.percentile(b,[2.5,97.5]).round(3))
