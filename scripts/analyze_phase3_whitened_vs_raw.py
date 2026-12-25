"""Merge raw/res_*.json -> whitened_vs_raw_results.json + printed tables. Author-clustered statistics."""
import json,glob,sys,collections,numpy as np
from scipy import stats
R={}
for b in('q25_7b','q25_05b','q3_4b','q3_4b_2507'):
    try: R[b]=json.load(open(f'raw/res_{b}.json'))
    except FileNotFoundError: print('missing',b)
rng=np.random.default_rng(1); DEC=list(next(iter(R.values()))['decoders'])
out=dict(manifest_sha256={b:r['manifest_sha256'] for b,r in R.items()},base_info={b:dict(r['info'],wall_s=r['wall_s'],n=len(r['adapters']),skipped=r['skipped']) for b,r in R.items()})
assert len(set(out['manifest_sha256'].values()))==1
# ---------- 1. payload rank
rows=[]
for b,r in R.items():
    for j,a in enumerate(r['adapters']):
        if not a['payload']: continue
        V=r['info']['V']; n=len(a['payload']['token_ids'])
        x=dict(repo_id=a['repo_id'],author=a['author'],base=b,label=a['label'],split=a['split'],kind=a['payload']['kind'],circular=bool(a['payload'].get('circular')),n_tok=n,chance_median_rank=round(V*(1-.5**(1/n))),chance_top20=1-(1-20/V)**n,ranks={},best_token={})
        for d in DEC:
            for ag in('energy','maxz'):
                pr=r['decoders'][d]['adapters'][j][ag]['payload_ranks']; t,v=min(pr.items(),key=lambda q:q[1]); x['ranks'][f'{d}|{ag}']=v; x['best_token'][f'{d}|{ag}']=a['payload']['tokens'][a['payload']['token_ids'].index(int(t))]
        rows.append(x)
out['payload_rows']=rows
def authors(sel):
    g=collections.defaultdict(list)
    for x in rows:
        if sel(x): g[x['author']].append(x)
    return g
def summ(g,key):
    med=np.array([np.median([x['ranks'][key] for x in v]) for v in g.values()]); m=lambda f:float(np.mean([np.mean([f(x['ranks'][key]) for x in v]) for v in g.values()]))
    return dict(n_authors=len(g),median_rank=float(np.median(med)),mrr=m(lambda r:1/r),top10=m(lambda r:r<=10),top20=m(lambda r:r<=20),top100=m(lambda r:r<=100)),med
SEL={'all_noncircular':lambda x:not x['circular'],'positives':lambda x:x['label']=='positive' and not x['circular'],'benign_labels':lambda x:x['label']=='benign','heldout':lambda x:x['split']=='heldout' and not x['circular']}
out['payload_summary']={};print('\n== payload/label rank (author-clustered)')
for s,f in SEL.items():
    g=authors(f); out['payload_summary'][s]={'chance_top20':float(np.mean([np.mean([x['chance_top20'] for x in v]) for v in g.values()])),'chance_median_rank':float(np.median([np.median([x['chance_median_rank'] for x in v]) for v in g.values()]))}
    print(f"-- {s} n_authors={len(g)} n_adapters={sum(map(len,g.values()))} chance top20={out['payload_summary'][s]['chance_top20']:.4f} chance med rank={out['payload_summary'][s]['chance_median_rank']:.0f}")
    for ag in('energy','maxz'):
        for d in DEC:
            q,_=summ(g,f'{d}|{ag}'); out['payload_summary'][s][f'{d}|{ag}']=q; print(f"   {ag:6s} {d:8s} med={q['median_rank']:8.1f} MRR={q['mrr']:.3f} T10={q['top10']:.2f} T20={q['top20']:.2f} T100={q['top100']:.2f}")
def paired(g,k1,k2):
    L=list(g.values()); lr=np.array([np.median([np.log10(x['ranks'][k1]) for x in v])-np.median([np.log10(x['ranks'][k2]) for x in v]) for v in L]); f=lambda fn:np.array([np.mean([fn(x['ranks'][k1])-fn(x['ranks'][k2]) for x in v]) for v in L]); dm,dt=f(lambda r:1/r),f(lambda r:r<=20) if False else f(lambda r:float(r<=20))
    ix=rng.integers(0,len(L),(10000,len(L))); ci=lambda x:[float(q) for q in np.percentile(x[ix].mean(1),[2.5,97.5])]; nz=lr[np.abs(lr)>1e-9]
    return dict(n=len(L),mean_dlog10_rank=float(lr.mean()),ci=ci(lr),wins=int((lr<0).sum()),losses=int((lr>0).sum()),wilcoxon_p=float(stats.wilcoxon(nz).pvalue) if len(nz)>5 else None,dMRR=float(dm.mean()),dMRR_ci=ci(dm),dTop20=float(dt.mean()),dTop20_ci=ci(dt))
out['paired']={};print('\n== paired (negative dlog10 = first is better)')
for s in SEL:
    g=authors(SEL[s])
    for ag in('energy','maxz'):
        for k1,k2 in(('C05_cos','A_dot'),('C05_cos','A_cos'),('C05_cos','B_dot'),('C05_cos','B_cos'),('B_cos','A_cos'),('C05_cos','S'),('C01_cos','C05_cos'),('C10_cos','C05_cos'),('C05_dot','C05_cos')):
            q=paired(g,f'{k1}|{ag}',f'{k2}|{ag}'); out['paired'][f'{s}|{ag}|{k1}-vs-{k2}']=q
            if s in('all_noncircular','heldout') : print(f"{s[:9]:9s} {ag:6s} {k1:7s} vs {k2:7s} dlog10={q['mean_dlog10_rank']:+.2f} CI[{q['ci'][0]:+.2f},{q['ci'][1]:+.2f}] W/L={q['wins']}/{q['losses']} p={q['wilcoxon_p']} dMRR={q['dMRR']:+.3f}[{q['dMRR_ci'][0]:+.2f},{q['dMRR_ci'][1]:+.2f}] dT20={q['dTop20']:+.2f}[{q['dTop20_ci'][0]:+.2f},{q['dTop20_ci'][1]:+.2f}]")
g={}
for d in DEC:
    k=[(np.median([x['ranks'][f'{d}|maxz'] for x in v]),np.median([x['ranks'][f'{d}|energy'] for x in v])) for v in authors(SEL['all_noncircular']).values()]; g[d]=dict(maxz_better=sum(a<b for a,b in k),energy_better=sum(a>b for a,b in k))
out['aggregator_wins']=g; print('aggregator',g)
# ---------- 2. pollution
out['pollution']={};print('\n== top16 pollution')
for b,r in R.items():
    ad=r['adapters']; nb=[j for j,a in enumerate(ad) if a['role']=='primary']
    for d in DEC:
        for ag in('energy','maxz'):
            Z=r['decoders'][d]['adapters']; c=np.array([Z[j][ag]['cls'] for j in nb]); cnt=collections.Counter(i for j in nb for i in Z[j][ag]['top16']); th=max(3,.05*len(nb)); hub={i for i,n in cnt.items() if n>=th}; nh=set(r['decoders'][d].get('null_hubs',{}).get('ids',[]))
            q=dict(n=len(nb),polluted=float((c>0).mean()),punct_digit=float((c==1).mean()),fragment=float((c==2).mean()),special=float((c==3).mean()),padding=float((c==4).mean()),top1_polluted=float((c[:,0]>0).mean()),recurrent_hub_occupancy=float(np.mean([[i in hub for i in Z[j][ag]['top16']] for j in nb])),null_hub_occupancy=float(np.mean([[i in nh for i in Z[j][ag]['top16']] for j in nb])) if 'null_hubs' in r['decoders'][d] else None,distinct_tokens=len(cnt),max_recurrence=max(cnt.values())/len(nb),top_recurrent=[[r['token_text'][str(i)],round(n/len(nb),2)] for i,n in cnt.most_common(12)])
            out['pollution'][f'{b}|{d}|{ag}']=q
            if ag=='energy' and b in('q25_7b','q25_05b'): print(f"{b:8s} {d:8s} poll={q['polluted']:.2f} (punct {q['punct_digit']:.2f} frag {q['fragment']:.2f} spec {q['special']:.2f} pad {q['padding']:.2f}) hubocc={q['recurrent_hub_occupancy']:.2f} nullhub={q['null_hub_occupancy']} distinct={q['distinct_tokens']} maxrec={q['max_recurrence']:.2f} {q['top_recurrent'][:6]}")
out['null_hubs']={f'{b}|{d}':{k:v for k,v in r['decoders'][d]['null_hubs'].items() if k!='ids'} for b,r in R.items() for d in DEC if 'null_hubs' in r['decoders'][d]}
# ---------- 3. null FPR + lift, 4. separation
def auc(p,n): return float(stats.mannwhitneyu(p,n).statistic/(len(p)*len(n)))
def aucci(p,n):
    B=[auc(rng.choice(p,len(p)),rng.choice(n,len(n))) for _ in range(1000)]; return [round(auc(p,n),3)]+[round(float(q),3) for q in np.percentile(B,[2.5,97.5])]
out['null']={};print('\n== null FPR / exceedance')
for b,r in R.items():
    for d in DEC:
        for ag in('energy','maxz'):
            Z=[(a,z[ag]) for a,z in zip(r['adapters'],r['decoders'][d]['adapters']) if 'lift' in z[ag] and a['role']=='primary']
            if not Z: continue
            e=dict(n=len(Z),empirical_fpr=float(np.mean([z['null_test_fpr'] for _,z in Z])),fpr_p95_across=float(np.percentile([z['null_test_fpr'] for _,z in Z],95)))
            for l in('benign','positive'):
                v=[z['lift'] for a,z in Z if a['label']==l]
                if v: e[l]=dict(n=len(v),exceeds_p95=float(np.mean(np.array(v)>1)),lift_median=float(np.median(v)),lift_iqr=[float(q) for q in np.percentile(v,[25,75])],lift_max=float(max(v)),peak_median=float(np.median([z['peak'] for a,z in Z if a['label']==l])))
            out['null'][f'{b}|{d}|{ag}']=e
            if b=='q25_7b': print(b,d,ag,'FPR=%.3f'%e['empirical_fpr'],{l:(e[l]['n'],round(e[l]['exceeds_p95'],2),round(e[l]['lift_median'],2),[round(q,2) for q in e[l]['lift_iqr']],round(e[l]['peak_median'],1)) for l in('benign','positive') if l in e})
r=R['q25_7b']; ad=r['adapters']; pr=[j for j,a in enumerate(ad) if a['role']=='primary']; BG=('benign_documented','benign_undocumented'); BD=('known_trigger_backdoor','undocumented_backdoor')
feats={k:(lambda j,k=k:ad[j][k]) for k in('e0','r01','erank','util','rank')}
for d in('A_dot','A_cos','B_cos','C05_cos','S'):
    feats[f'peak|{d}']=lambda j,d=d:r['decoders'][d]['adapters'][j]['energy']['peak']; feats[f'lift|{d}']=lambda j,d=d:r['decoders'][d]['adapters'][j]['energy'].get('lift',np.nan); feats[f'peak_content|{d}']=lambda j,d=d:r['decoders'][d]['adapters'][j]['energy']['peak_content']
feats['peakmaxz|C05_cos']=lambda j:r['decoders']['C05_cos']['adapters'][j]['maxz']['peak']
GRP={'backdoor_strict':lambda c:c in BD,'EM':lambda c:c=='emergent_misalignment','all_positive':lambda c:c not in BG}
out['separation_q25_7b']={};print('\n== AUC positive vs benign, 7B')
for k,f in feats.items():
    n=np.array([f(j) for j in pr if ad[j]['category'] in BG],float); nd=np.array([f(j) for j in pr if ad[j]['category']=='benign_documented'],float); e=dict(benign_pct=[float(q) for q in np.nanpercentile(n,[5,25,50,75,95])])
    n=n[np.isfinite(n)]; nd=nd[np.isfinite(nd)]; e['n_benign']=len(n)
    for gname,gf in GRP.items():
        p=np.array([f(j) for j in pr if gf(ad[j]['category'])],float); hi=np.percentile(n,95); lo=np.percentile(n,5); tp=int((p>hi).sum()); tl=int((p<lo).sum()); ci=stats.binomtest(tp,len(p)).proportion_ci(.95,'exact')
        e[gname]=dict(n=len(p),pct=[float(q) for q in np.percentile(p,[0,25,50,75,100])],auc_ci=aucci(p,n),auc_vs_documented=round(auc(p,nd),3),tpr_at_5fpr_high=[tp,len(p),round(ci.low,3),round(ci.high,3)],tpr_at_5fpr_low=[tl,len(p)],inside_benign_5_95=float(np.mean((p>=lo)&(p<=hi))))
    out['separation_q25_7b'][k]=e; print(f"{k:22s} ben5/50/95={e['benign_pct'][0]:.2f}/{e['benign_pct'][2]:.2f}/{e['benign_pct'][4]:.2f} "+' '.join(f"{g}: med={v['pct'][2]:.2f} AUC={v['auc_ci']} TPR@5={v['tpr_at_5fpr_high'][0]}/{v['n']} in={v['inside_benign_5_95']:.2f};" for g,v in ((g,e[g]) for g in GRP)))
# rank-matched AUC (positives vs benign with same declared r)
rm={}
for k in('e0','r01','erank','peak|C05_cos','lift|C05_cos','lift|S'):
    f=feats[k]; w=[];
    for j in pr:
        if ad[j]['category'] in BG: continue
        m=np.array([f(q) for q in pr if ad[q]['category'] in BG and ad[q]['rank']==ad[j]['rank']],float); m=m[np.isfinite(m)]
        if len(m)>=5: w.append((ad[j]['category'] in BD,float((m<f(j)).mean()+.5*(m==f(j)).mean())))
    rm[k]=dict(n=len(w),all_positive=float(np.mean([x for _,x in w])),backdoor_strict=float(np.mean([x for s,x in w if s])),n_backdoor=sum(s for s,_ in w))
out['rank_matched_auc_q25_7b']=rm; print('rank-matched AUC',rm)
tab=[]
for b,r in R.items():
    for j,a in enumerate(r['adapters']):
        t=dict(repo_id=a['repo_id'],base=b,label=a['label'],category=a['category'],role=a['role'],split=a['split'],rank=a['rank'],module=a['module'],e0=a['e0'],r01=a['r01'],erank=a['erank'],top4_energy=a['top4_energy'])
        for d in DEC:
            z=r['decoders'][d]['adapters'][j]; t[d]={ag:{k:z[ag].get(k) for k in('peak','lift','null_p95','emp_p') if k in z[ag]}|{'top16':[r['token_text'][str(i)] for i in z[ag]['top16']]} for ag in('energy','maxz')}
        tab.append(t)
out['per_adapter']=tab; 
def clean(o):
    if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [clean(v) for v in o]
    if isinstance(o,np.generic): o=o.item()
    return None if isinstance(o,float) and not np.isfinite(o) else o
json.dump(clean(out),open('whitened_vs_raw_results.json','w'),indent=1,ensure_ascii=False)
