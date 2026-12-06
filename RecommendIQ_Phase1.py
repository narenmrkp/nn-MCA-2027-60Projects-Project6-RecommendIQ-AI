from pathlib import Path
import numpy as np, pandas as pd, json, shutil, joblib
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import matplotlib.pyplot as plt
R=Path('/content/RecommendIQ_Project_06'); R.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(42); U,I=5000,1000
cats=['Electronics','Fashion','Home','Books','Sports','Beauty','Grocery','Toys','Office','Garden']
cat=np.arange(I)%10; price=rng.integers(100,15000,I); quality=rng.uniform(.5,1,I)
products=pd.DataFrame({'product_id':np.arange(I),'name':[f'{cats[c]} Product {i:04d}' for i,c in enumerate(cat)],'category':[cats[c] for c in cat],'price':price,'quality':quality})
pref=rng.dirichlet(np.full(10,.35),U); rows=[]
for u in range(U):
    p=pref[u,cat]*quality; p/=p.sum(); items=rng.choice(I,40,replace=False,p=p)
    for t,i in enumerate(items): rows.append((u,int(i),t,int(rng.choice([1,2,3],p=[.5,.3,.2]))))
df=pd.DataFrame(rows,columns=['user_id','product_id','event_order','weight']); df['split']=np.select([df.event_order<30,df.event_order<35],['train','validation'],default='test')
products.to_csv(R/'products.csv',index=False); df.to_csv(R/'interactions.csv',index=False)
train=df[df.split=='train']; A=csr_matrix((train.weight,(train.user_id,train.product_id)),shape=(U,I),dtype=np.float32)
P=normalize(A.T); sim=(P@P.T).toarray(); np.fill_diagonal(sim,0)
features=np.column_stack([np.eye(10)[cat],np.log(price)[:,None]/10,quality[:,None]]).astype('float32'); features=normalize(features)
svd=TruncatedSVD(n_components=40,random_state=42); latent=svd.fit_transform(A); pop=np.asarray(A.sum(axis=0)).ravel(); pop=pop/pop.max()
def scores(users):
    a=A[users]; return [np.broadcast_to(pop,(len(users),I)).copy(),(a@features)@features.T,a@sim,latent[users]@svd.components_]
def scale(x):
    lo=x.min(axis=1,keepdims=True); return (x-lo)/np.maximum(x.max(axis=1,keepdims=True)-lo,1e-8)
names=['Popularity','Content','ItemCF','SVD','Hybrid']; weights=[(.1,.4,.3,.2),(.1,.6,.2,.1),(.1,.2,.4,.3),(.25,.25,.25,.25)]
truth={s:df[df.split==s].groupby('user_id').product_id.apply(set).to_dict() for s in ['validation','test']}
seen={u:set(v) for u,v in train.groupby('user_id').product_id.apply(list).items()}
val_seen={u:seen[u]|truth['validation'][u] for u in range(U)}
def evaluate(split,w,export=False):
    sums=np.zeros((5,3,5)); coverage=[[set() for k in range(3)] for m in names]; records=[]
    for start in range(0,U,128):
        users=np.arange(start,min(start+128,U)); ss=scores(users); ss.append(sum(v*scale(x) for v,x in zip(w,ss)))
        for m,x in enumerate(ss):
            for j,u in enumerate(users):
                x[j,list(seen[u] if split=='validation' else val_seen[u])]=-np.inf
                rank=np.argsort(-x[j],kind='stable')[:20]; target=truth[split][u]
                if export and m==4: records.extend((int(u),int(i),r+1,float(x[j,i])) for r,i in enumerate(rank))
                for ki,k in enumerate([5,10,20]):
                    rr=rank[:k]; hit=np.array([i in target for i in rr]); n=hit.sum(); dcg=(hit/np.log2(np.arange(2,k+2))).sum(); ideal=(1/np.log2(np.arange(2,min(k,len(target))+2))).sum(); pos=np.flatnonzero(hit)
                    sums[m,ki]+=[n/k,n/len(target),dcg/ideal,float(n>0),1/(pos[0]+1) if len(pos) else 0]; coverage[m][ki].update(rr.tolist())
    out=[]
    for m,name in enumerate(names):
        for ki,k in enumerate([5,10,20]): out.append([name,k,*list(sums[m,ki]/U),len(coverage[m][ki])/I])
    if export: pd.DataFrame(records,columns=['user_id','product_id','rank','score']).to_csv(R/'recommendations.csv',index=False)
    return pd.DataFrame(out,columns=['model','k','precision','recall','ndcg','hit_rate','mrr','coverage'])
print('Selecting hybrid weights on validation...',flush=True)
results=[evaluate('validation',w) for w in weights]; best=int(np.argmax([r.query("model=='Hybrid' and k==10").ndcg.iloc[0] for r in results])); w=weights[best]; results[best].to_csv(R/'validation_metrics.csv',index=False)
print('Independent test evaluation...',flush=True); test=evaluate('test',w,True); test.to_csv(R/'test_metrics.csv',index=False)
joblib.dump({'A':A,'sim':sim,'features':features,'latent':latent,'svd':svd,'pop':pop,'weights':w,'seen':seen},R/'model.joblib',compress=3)
json.dump({'users':U,'products':I,'interactions':len(df),'weights':w,'seed':42,'split':'per-user event order; fixed train model; validation items excluded at test','limitations':'Synthetic preferences; no global timestamps, online A/B test or realized revenue. Cold start popularity fallback only.'},open(R/'summary.json','w'),indent=2)
for metric in ['precision','recall','ndcg','hit_rate','mrr','coverage']:
    ax=test.pivot(index='model',columns='k',values=metric).plot.bar(figsize=(9,4),title=metric); ax.set_ylabel(metric); plt.tight_layout(); plt.savefig(R/f'{metric}.png',dpi=130); plt.close()
shutil.copy(__file__,R/'RecommendIQ_Phase1.py'); shutil.make_archive(str(R),'zip',R); print(test.to_string(index=False)); print('ZIP:',str(R)+'.zip')
