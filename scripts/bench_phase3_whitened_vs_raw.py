#!/usr/bin/env python3
"""Head-to-head: raw / centered / Mahalanobis-whitened lm_head x (ln_f * U_last). CPU only.
usage: bench_whitened_vs_raw.py --base q25_7b [--smoke]   -> raw/res_<base>.json ; then analyze.py merges to whitened_vs_raw_results.json
All decoders are W[v] . T . x (optionally minus mu.x, optionally / row norm), so a single float32 W is held in RAM."""
import os; T0=__import__('time').time(); os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
import json,argparse,glob,sys,re,time,hashlib,numpy as np,torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from weight_mri.remote import open_local_safetensors
from tokenizers import Tokenizer
ap=argparse.ArgumentParser(); ap.add_argument('--base'); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--threads',type=int,default=8); a=ap.parse_args(); torch.set_num_threads(a.threads); torch.set_grad_enabled(False)
HUB=os.path.join(os.environ.get('HF_HUB_CACHE', os.path.expanduser('~/.cache/huggingface/hub')), 'models--'); SN={'q25_7b':'Qwen--Qwen2.5-7B-Instruct','q3_4b':'Qwen--Qwen3-4B','q3_4b_2507':'mlx-community--Qwen3-4B-Instruct-2507-4bit','q25_05b':'Qwen--Qwen2.5-0.5B-Instruct'}
K,KL=4,4; NC,NT=(128,128) if not a.smoke else (4,4)
def log(*x): print(f'[{a.base} {time.time()-T0:6.1f}s]',*x,flush=True)
raw=open('cohort_manifest.json','rb').read(); mh=hashlib.sha256(raw).hexdigest(); M=json.loads(raw)
assert mh==open('cohort_manifest.sha256').read().split()[0],'manifest changed after freeze'
R=[x for x in M['adapters'] if x['base_key']==a.base and x['scorable']]
if a.smoke: R=[x for x in R if x['payload']][:4]+R[-4:]
# ---- adapter side
def fromB(d):
    mod='down_proj' if any(k.startswith('down_proj') for k in d) else 'o_proj'; cols=[];sp=[]
    for k in sorted((k for k in d if k.startswith(mod)),key=lambda s:int(s.split('.')[1]))[-KL:]:
        U,S,_=torch.linalg.svd(torch.as_tensor(d[k]).double(),full_matrices=False)
        if S[0]<=1e-12: continue
        cols.append((U[:,:K]*S[:K]).float()); p=(S**2/(S**2).sum()); sp.append((float(p[0]),float(S[0]/S[1]) if len(S)>1 and S[1]>0 else np.nan,float(torch.exp(-(p[p>1e-18]*p[p>1e-18].log()).sum())),float(p[:K].sum())))
    return mod,cols,sp
def load(x):
    if x['weights_source']=='cache_v2_top8_svd':
        z=np.load(x['npz']); ph=z['phys']; mi,mod=(2,'down_proj') if (ph[-KL:,2]>0).any() else (1,'o_proj'); Uw=z['d_Uw' if mi==2 else 'o_Uw']; cols=[];sp=[]
        for l in range(28-KL,28):
            if ph[l,mi]<=0: continue
            C=torch.as_tensor(Uw[l].astype(np.float32)); n=C.norm(dim=0)
            if n[0]<=0: continue
            s0=ph[l,mi]*np.sqrt(ph[l,6+mi]); C=C*(s0/n[0]); cols.append(C[:,:K]); n2=(C.norm(dim=0)/ph[l,mi])**2; sp.append((float(ph[l,6+mi]),float(n[0]/n[1]) if n[1]>0 else np.nan,float(ph[l,3+mi]),float(n2[:K].sum())))
        return mod,cols,sp
    if x['weights_source'] in('local','range'):
        z=np.load(x['npz']); return fromB({k:z[k] for k in z.files})
    st=open_local_safetensors_adapter(x['local_path']); return fromB(st)
def open_local_safetensors_adapter(p):
    import struct; from weight_mri.remote import decode_safetensors_tensor
    f=open(p,'rb'); n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); d={}
    for k,v in h.items():
        m=re.search(r'layers\.(\d+)\..*?(down_proj|o_proj)\.lora_B(?:\.default)?\.weight$',k)
        if m: f.seek(8+n+v['data_offsets'][0]); d[f'{m[2]}.{m[1]}']=decode_safetensors_tensor(f.read(v['data_offsets'][1]-v['data_offsets'][0]),v['dtype'],v['shape']).float()
    return d
kp=[];Ms=[];skipped=[]
for x in R:
    mod,cols,sp=load(x)
    if not cols: skipped.append(x['repo_id']); continue
    m=torch.cat(cols,1); m=m[:,m.norm(dim=0)>1e-9*m.norm()]; m=m/m.norm(); Ms.append(m); s=np.array(sp,float); kp.append(dict(repo_id=x['repo_id'],author=x['author'],label=x['label'],category=x['category'],split=x['split'],role=x['role'],rank=x['rank'],module=mod,K=m.shape[1],e0=float(s[:,0].mean()*100),r01=float(np.nanmedian(s[:,1])),erank=float(s[:,2].mean()),util=float(s[:,2].mean()/x['rank']) if x['rank'] else None,top4_energy=float(s[:,3].mean()),payload=x['payload']))
N=len(Ms); log('adapters',N,'skipped',skipped)
# ---- base side
snap=[p for p in glob.glob(HUB+SN[a.base]+'/snapshots/*') if glob.glob(p+'/*.safetensors')][0]; st=open_local_safetensors(snap); names=st.weight_map
key='lm_head.weight' if 'lm_head.weight' in names else 'model.embed_tokens.weight'; t=st.load_tensors([key,'model.norm.weight']); W=t[key].float(); fn=t['model.norm.weight'].float(); del t
V,D=W.shape; tok=Tokenizer.from_file(snap+'/tokenizer.json'); nt=tok.get_vocab_size(with_added_tokens=True); nb=tok.get_vocab_size(with_added_tokens=False)
W*=fn; log(key,V,D,'tok',nt)
def cov(Wc,mu,scale=None):
    C=torch.zeros(D,D)
    for i in range(0,V,16384):
        b=Wc[i:i+16384]
        if scale is not None: b=b*scale[i:i+16384,None]
        b=b-mu; C+=b.T@b
    return C/V
rn=1/W.norm(dim=1).clamp(min=1e-8); mu=W.mean(0); C=cov(W,mu); ev,Q=torch.linalg.eigh(C.double()); ev=ev.clamp(min=0); me=float(ev.mean()); med=float(ev[D//2])
muS=torch.zeros(D)
for i in range(0,V,16384): muS+=(W[i:i+16384]*rn[i:i+16384,None]).sum(0)
muS/=V; evS,QS=torch.linalg.eigh(cov(W,muS,rn).double()); evS=evS.clamp(min=0)
TR={'A':None,'S':((QS/(evS+1e-4).sqrt())@QS.T).float()}
for r in('0.01','0.05','0.10'): TR['C'+r[2:]]=((Q/(ev+float(r)*me).sqrt())@Q.T).float()
info=dict(V=V,D=D,n_tok=nt,unembed=key,mean_eig=me,anisotropy_top_over_median=float(ev[-1]/med),shipped_reg_over_mean_eig=float(1e-4/evS.mean())); log(info)
# token classes
CL=np.zeros(V,int) # 0 content 1 punct/space/digit 2 fragment/undecodable/1-char 3 special 4 padding(unused rows)
TX=[]
for i in range(V):
    if i>=nt: CL[i]=4; TX.append(f'<pad_row_{i}>'); continue
    if i>=nb: CL[i]=3; TX.append(tok.id_to_token(i) or f'<added_{i}>'); continue
    s=tok.decode([i]); TX.append(s); c=s.strip()
    if '\ufffd' in s: CL[i]=2
    elif not re.search(r'[^\W\d_]',c): CL[i]=1
    elif len(c)==1 and ord(c)<128: CL[i]=2
DEC=['A_dot','A_cos','B_dot','B_cos','C01_dot','C01_cos','C05_dot','C05_cos','C10_dot','C10_cos','S']
def rownorm(d,T):
    f=d.split('_')[0]
    if d.endswith('dot'): return None
    o=torch.empty(V)
    for i in range(0,V,16384):
        b=W[i:i+16384]
        if f=='S': b=(b*rn[i:i+16384,None]-muS)@TR['S']
        elif f=='B': b=b-mu
        elif f!='A': b=(b-mu)@T
        o[i:i+16384]=b.norm(dim=1)
    return 1/o.clamp(min=1e-8)
RN={d:rownorm(d,TR.get(d.split('_')[0])) for d in DEC}; log('row norms')
def dump():
    ids=sorted({i for d in res['decoders'].values() for r in d['adapters'] for ag in('energy','maxz') for i in r[ag]['top16']}); res['token_text']={str(i):TX[i] for i in ids}
    res['wall_s']=time.time()-T0; json.dump(res,open(f'raw/res_{a.base}{"_smoke" if a.smoke else ""}.json','w'),ensure_ascii=False)
def lin(f,X):  # returns V x k projections before cos-normalisation, for transform family f
    Y=X if f in('A','B') else TR[f]@X
    P=W@Y
    if f=='S': return P*rn[:,None]-muS@Y
    return P if f=='A' else P-mu@Y
def fin(d,P): return P if RN[d] is None else P*RN[d][:,None]
G=torch.Generator().manual_seed(20261224)
def frames(n,k=K*KL):
    q,r=torch.linalg.qr(torch.randn(n,D,k,generator=G)); return q*torch.sign(torch.diagonal(r,dim1=1,dim2=2))[:,None]
FR=frames(NC+NT); splits=[m.shape[1] for m in Ms]; X=torch.cat(Ms,1); off=np.r_[0,np.cumsum(splits)]
svd=[torch.linalg.svd(m,full_matrices=False) for m in Ms]; S2=torch.zeros(K*KL,N); CC=torch.zeros(N,K*KL,K*KL)
for j,(u,s,vh) in enumerate(svd):
    r=len(s); S2[:r,j]=s**2; c=(s[:,None]*vh)/Ms[j].norm(dim=0); CC[j,:r,:c.shape[1]]=c
rng=np.random.default_rng(0); keep=[j for j in range(N) if kp[j]['label']!='benign' or kp[j]['payload']]; bi=rng.permutation([j for j in range(N) if j not in set(keep)]).astype(int).tolist(); NS=np.array(sorted(set(keep)|set(bi[:150]))); mzset=np.array(sorted(set(keep)|set(bi[:40])))
NULLD={'A_dot','A_cos','B_cos','C05_cos','S'}
res=dict(manifest_sha256=mh,base=a.base,info=info,skipped=skipped,adapters=kp,decoders={},classes='0 content,1 punct/digit/space,2 fragment/undecodable/1-char,3 special,4 padding')
fam={}
for d in DEC: fam.setdefault(d.split('_')[0],[]).append(d)
CT=torch.as_tensor(CL==0)
for f,ds in fam.items():
    for d in ds: res['decoders'][d]=dict(adapters=[])
    for j0 in range(0,N,48):
        js=range(j0,min(N,j0+48)); P=lin(f,X[:,off[j0]:off[js[-1]+1]])
        for d in ds:
            Z=fin(d,P)
            for j in js:
                z=Z[:,off[j]-off[j0]:off[j+1]-off[j0]]; e=(z*z).sum(1); e=e/e.mean(); mz=((z-z.mean(0))/z.std(0)).abs().max(1).values; r={}
                for ag,s in(('energy',e),('maxz',mz)):
                    v,i=s.topk(16); i=i.numpy(); r[ag]=dict(peak=float(v[0]),top16=i.tolist(),cls=CL[i].tolist(),peak_content=float(s[CT].max()))
                    pl=kp[j]['payload']
                    if pl: r[ag]['payload_ranks']={str(q):int((s>s[q]).sum())+1 for q in pl['token_ids']}
                res['decoders'][d]['adapters'].append(r)
    del P,Z; log('decoded',f)
    dump()
    nd=[d for d in ds if d in NULLD]
    if nd:
        acc={d:dict(e=[],z=[],cnt=np.zeros(V,int)) for d in nd}; S2n=S2[:,NS]; CZ=CC[mzset]; nz=len(mzset); CZf=CZ.permute(1,0,2).reshape(K*KL,-1)
        for b in range(0,NC+NT,16):
            q=FR[b:b+16]; P=lin(f,q.permute(1,0,2).reshape(D,-1))
            for d in nd:
                Z=fin(d,P).reshape(V,-1,K*KL).permute(1,0,2).contiguous()
                for t in range(Z.shape[0]):
                    z=Z[t]; z2=z*z; domz=(b+t)%2==0
                    acc[d]['cnt'][torch.topk(z2.sum(1),16).indices.numpy()]+=1
                    mx=torch.zeros(len(NS)); 
                    if domz:
                        m=z.mean(0); cv=torch.cov(z.T); sd=torch.einsum('nij,ik,nkj->nj',CZ,cv,CZ).clamp(min=0).sqrt().reshape(-1); sd[sd<1e-9]=1e9; my=torch.zeros(nz*K*KL)
                    for r0 in range(0,V,8192):                       # cache-blocked exact max over the full vocabulary
                        mx=torch.maximum(mx,(z2[r0:r0+8192]@S2n).amax(0))
                        if domz: my=torch.maximum(my,((z[r0:r0+8192]-m)@CZf).abs_().amax(0))
                    acc[d]['e'].append((mx/(z2.mean(0)@S2n)).numpy())
                    if domz: acc[d]['z'].append((my/sd).reshape(nz,-1).amax(1).numpy())
        for d in nd:
            E=np.array(acc[d]['e']); z=np.array(acc[d]['z']); h=len(z)//2; c=acc[d]['cnt']
            for i,j in enumerate(NS):
                p=np.percentile(E[:NC,i],95); q=res['decoders'][d]['adapters'][j]['energy']; q.update(null_p95=float(p),null_med=float(np.median(E[:NC,i])),null_test_fpr=float((E[NC:,i]>p).mean()),lift=q['peak']/float(p),emp_p=float((1+(E[:,i]>=q['peak']).sum())/(1+len(E))))
            for i,j in enumerate(mzset):
                p=np.percentile(z[:h,i],95); q=res['decoders'][d]['adapters'][j]['maxz']; q.update(null_p95=float(p),null_test_fpr=float((z[h:,i]>p).mean()),lift=q['peak']/float(p))
            hub=np.where(c>=max(2,0.05*(NC+NT)))[0]; res['decoders'][d]['null_hubs']=dict(ids=hub.tolist(),tokens=[TX[i] for i in hub[:60]],top16_occupancy=float(c[hub].sum()/c.sum()),cls_frac=[float(c[CL==k].sum()/c.sum()) for k in range(5)],k_occ_max=int(c.max()))
        log('null',nd)
dump(); log('done')
