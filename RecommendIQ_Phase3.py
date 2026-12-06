from pathlib import Path
import zipfile, json, shutil, threading
import numpy as np, pandas as pd, joblib
import os, secrets, time, hmac
from typing import Literal
from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import APIKeyHeader
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, ConfigDict
from typing import Annotated
BASE=Path(os.environ.get('RECOMMENDIQ_HOME','/content')); ROOT=BASE/'RecommendIQ_Project_06'; ROOT.mkdir(exist_ok=True)
with zipfile.ZipFile(BASE/'RecommendIQ_Project_06.zip') as z:
    for n in ['model.joblib','products.csv','interactions.csv','test_metrics.csv','validation_metrics.csv','summary.json','recommendations.csv']:
        (ROOT/n).write_bytes(z.read(n))
m=joblib.load(ROOT/'model.joblib'); A=m['A']; F=m['features']; P=pd.read_csv(ROOT/'products.csv'); D=pd.read_csv(ROOT/'interactions.csv'); T=pd.read_csv(ROOT/'test_metrics.csv'); V=pd.read_csv(ROOT/'validation_metrics.csv'); S=json.loads((ROOT/'summary.json').read_text()); REF=pd.read_csv(ROOT/'recommendations.csv'); names=['Popularity','Content','ItemCF','SVD','Hybrid']; W=np.array(m['weights']); seen=D[D.split!='test'].groupby('user_id').product_id.apply(list).to_dict(); history=[]; lock=threading.Lock()
def components(u):
    a=A[u:u+1]; return np.vstack([m['pop'],((a@F)@F.T).ravel(),(a@m['sim']).ravel(),(m['latent'][u:u+1]@m['svd'].components_).ravel()])
def normalized(x): return (x-x.min(axis=1,keepdims=True))/np.maximum(x.max(axis=1,keepdims=True)-x.min(axis=1,keepdims=True),1e-8)
def rank(u,method,k,w=W):
    u=int(u); k=int(k)
    if not 0<=u<A.shape[0] or not 1<=k<=20: raise ValueError('Invalid user or K')
    x=components(u); w=np.asarray(w,dtype=float)
    if np.any(w<0) or not np.isfinite(w).all() or w.sum()<=0: raise ValueError('Weights must be nonnegative with positive sum')
    w=w/w.sum(); y=sum(v*r for v,r in zip(w,normalized(x))) if method=='Hybrid' else x[names.index(method)].copy(); y[seen[u]]=-np.inf
    ids=np.argsort(-y,kind='stable')[:k]; out=P.iloc[ids][['product_id','name','category','price']].copy(); out.insert(0,'rank',np.arange(1,k+1)); out['score']=y[ids]; return out
# Reproduce Phase 1 batch arithmetic; verify near-ties by product ID.
maxerr=0.; mismatches=0; invalid=0; tie_rows=0
TOL=1e-5
for start in range(0,A.shape[0],128):
    users=np.arange(start,min(start+128,A.shape[0])); a=A[users]
    ss=[np.broadcast_to(m['pop'],(len(users),A.shape[1])).copy(),(a@F)@F.T,a@m['sim'],m['latent'][users]@m['svd'].components_]
    batch=sum(v*normalized(x) for v,x in zip(m['weights'],ss))
    for j,u in enumerate(users):
        g=REF[REF.user_id==u].sort_values('rank'); ids=g.product_id.to_numpy(dtype=int)
        x=components(u); y=sum(v*r for v,r in zip(W/W.sum(),normalized(x))); y[seen[u]]=-np.inf
        actual=np.argsort(-y,kind='stable')[:20]
        batch[j,seen[u]]=-np.inf
        err=float(np.max(np.abs(y[ids]-g.score.to_numpy())))
        maxerr=max(maxerr,err)
        diff=actual!=ids; mismatches+=int(diff.sum())
        tie_rows+=int(np.sum(diff & (np.abs(y[actual]-y[ids])<=TOL)))
        if len(ids)!=20 or len(set(ids))!=20 or not np.isfinite(y[ids]).all() or err>TOL or np.any(np.abs(y[actual]-y[ids])>TOL) or np.any(np.abs(batch[j,ids]-g.score.to_numpy())>TOL): invalid+=1
parity={'rows':len(REF),'rank_mismatches':mismatches,'verified_near_tie_rows':tie_rows,'max_score_error':maxerr,'invalid_users':invalid,'status':('PASS' if mismatches==0 else 'PASS_WITH_NEAR_TIES') if invalid==0 and len(REF)==A.shape[0]*20 else 'FAIL'}
print(parity,flush=True)
if parity['status']=='FAIL': raise RuntimeError('Reference parity failed: non-tie ranking or score discrepancy')

app=FastAPI(title="RecommendIQ AI",version="1.0")
KEY=os.environ.get("RECOMMENDIQ_API_KEY") or secrets.token_urlsafe(32)
header=APIKeyHeader(name="X-API-Key",auto_error=False)
def auth(key=Depends(header)):
    if not key or not hmac.compare_digest(key,KEY): raise HTTPException(401,"Invalid API key")
protected=[Depends(auth)]
Method=Literal['Popularity','Content','ItemCF','SVD','Hybrid']
K=Literal[5,10,20]
UID=Annotated[int,Field(strict=True,ge=0,lt=5000)]
class Strict(BaseModel):
    model_config=ConfigDict(extra='forbid')
class Query(Strict):
    user_id:UID
    method:Method='Hybrid'
    k:K=10
class Batch(Strict):
    user_ids:list[UID]=Field(min_length=1,max_length=200)
    method:Method='Hybrid'
    k:K=10
class Similar(Strict):
    product_id:Annotated[int,Field(strict=True,ge=0,lt=1000)]
    k:K=10
class Cold(Strict):
    category:str='All'
    k:K=10
class Custom(Query):
    weights:list[float]=Field(min_length=4,max_length=4)
def records(df): return json.loads(df.to_json(orient='records',double_precision=15))
@app.get('/health')
def health(): return {'status':'ok','parity':parity}
@app.post('/recommend',dependencies=protected)
def recommend(q:Query):
    r=rank(q.user_id,q.method,q.k)
    with lock:
        history.append({'user_id':q.user_id,'method':q.method,'k':q.k,'top_product':int(r.product_id.iloc[0])}); del history[:-1000]
    return records(r)
@app.post('/recommend/batch',dependencies=protected)
def batch(q:Batch): return records(pd.concat([rank(u,q.method,q.k).assign(user_id=u) for u in q.user_ids]))
@app.post('/similar-products',dependencies=protected)
def similar(q:Similar):
    x=F@F[q.product_id]; x[q.product_id]=-np.inf; ids=np.argsort(-x,kind='stable')[:q.k]; r=P.iloc[ids].copy(); r['similarity']=x[ids]; return records(r)
@app.get('/preferences/{user_id}',dependencies=protected)
def preferences(user_id:int):
    if not 0<=user_id<5000: raise HTTPException(422,'Invalid user')
    r=D[(D.user_id==user_id)&(D.split=='train')].merge(P,on='product_id'); return records(r.groupby('category',as_index=False).weight.sum())
@app.post('/cold-start',dependencies=protected)
def cold(q:Cold):
    if q.category!='All' and q.category not in set(P.category): raise HTTPException(422,'Invalid category')
    r=P.assign(score=m['pop']); return records((r if q.category=='All' else r[r.category==q.category]).sort_values('score',ascending=False,kind='stable').head(q.k))
@app.post('/hybrid/custom',dependencies=protected)
def custom(q:Custom):
    if q.method!='Hybrid': raise HTTPException(422,'Hybrid required')
    try: return records(rank(q.user_id,'Hybrid',q.k,q.weights))
    except ValueError as e: raise HTTPException(422,str(e))
@app.post('/explain',dependencies=protected)
def explain(q:Query):
    if q.method!='Hybrid': raise HTTPException(422,'Hybrid required')
    r=rank(q.user_id,'Hybrid',q.k); x=normalized(components(q.user_id))[:,r.product_id.to_numpy()]*(W/W.sum())[:,None]
    for j,n in enumerate(names[:4]): r[n]=x[j]
    return records(r)
@app.post('/diversity',dependencies=protected)
def diversity(q:Query):
    r=rank(q.user_id,q.method,q.k); f=F[r.product_id.to_numpy()]; return {'unique_categories':int(r.category.nunique()),'mean_pairwise_distance':float((1-f@f.T).sum()/(q.k*(q.k-1))),'recommendations':records(r)}
@app.get('/metrics',dependencies=protected)
def metrics(): return records(T)
@app.get('/models',dependencies=protected)
def models(): return {'algorithms':names,'weights':W.tolist(),'summary':S}
@app.get('/history',dependencies=protected)
def get_history():
    with lock: return list(history)
def run_tests():
    c=TestClient(app); h={'X-API-Key':KEY}; out=BASE/'RecommendIQ_API_Reports'; out.mkdir(exist_ok=True); results=[]
    def check(name,method,path,body=None,status=200,headers=h,verify=lambda x:True):
        start=time.perf_counter(); r=c.request(method,path,headers=headers,**({'json':body} if body is not None else {})); ms=(time.perf_counter()-start)*1000
        try: ok=r.status_code==status and bool(verify(r.json()))
        except Exception: ok=False
        results.append({'test':name,'expected':status,'actual':r.status_code,'pass':ok,'ms':ms}); (out/(name+'.json')).write_text(json.dumps(r.json(),indent=2)); print(name,'PASS' if ok else 'FAIL')
    q={'user_id':1024,'k':10}
    check('health','GET','/health',verify=lambda x:x['parity']['status']!='FAIL')
    check('openapi','GET','/openapi.json')
    for method in names:
        check('recommend_'+method,'POST','/recommend',dict(q,method=method),verify=lambda x:len(x)==10 and len({r['product_id'] for r in x})==10 and not set(r['product_id'] for r in x)&set(seen[1024]) and all(a['score']>=b['score'] for a,b in zip(x,x[1:])))
    check('batch','POST','/recommend/batch',{'user_ids':[0,1024,4999]},verify=lambda x:len(x)==30)
    check('similar','POST','/similar-products',{'product_id':42},verify=lambda x:len(x)==10 and all(r['product_id']!=42 for r in x))
    check('preferences','GET','/preferences/1024',verify=lambda x:len(x)>0)
    check('cold','POST','/cold-start',{'category':'Books'},verify=lambda x:len(x)==10 and all(r['category']=='Books' for r in x))
    check('custom','POST','/hybrid/custom',dict(q,weights=W.tolist()),verify=lambda x:[r['product_id'] for r in x]==rank(1024,'Hybrid',10).product_id.tolist())
    check('explain','POST','/explain',q,verify=lambda x:len(x)==10 and all(abs(sum(r[n] for n in names[:4])-r['score'])<1e-5 for r in x))
    check('diversity','POST','/diversity',q,verify=lambda x:1<=x['unique_categories']<=10 and -1e-5<=x['mean_pairwise_distance']<=2)
    for path in ['metrics','models','history']: check(path,'GET','/'+path,verify=lambda x:len(x)>0)
    for i,b in enumerate([{'user_id':-1},{'user_id':5000},{'user_id':1.5},{'user_id':'1'},{'user_id':1,'k':7},{'user_id':1,'method':'bad'},{'user_id':1,'extra':1},{}]): check('invalid_query_'+str(i),'POST','/recommend',b,422)
    for i,w in enumerate([[0,0,0,0],[-1,1,1,1],[1,2,3]]): check('invalid_weights_'+str(i),'POST','/hybrid/custom',dict(q,weights=w),422)
    check('invalid_batch','POST','/recommend/batch',{'user_ids':[]},422)
    check('invalid_product','POST','/similar-products',{'product_id':1000},422)
    check('invalid_category','POST','/cold-start',{'category':'bad'},422)
    check('invalid_preferences','GET','/preferences/-1',status=422)
    for i,headers in enumerate([{}, {'X-API-Key':'wrong'}]):
        for path,method,body in [('/recommend','POST',q),('/metrics','GET',None),('/history','GET',None)]: check('auth_'+str(i)+path.replace('/','_'),method,path,body,401,headers)
    latency=[]
    for _ in range(20):
        t=time.perf_counter(); r=c.post('/recommend',json=q,headers=h); assert r.status_code==200; latency.append((time.perf_counter()-t)*1000)
    summary={'tests':len(results),'passed':sum(r['pass'] for r in results),'parity':parity,'latency_mean_ms':float(np.mean(latency)),'latency_p95_ms':float(np.percentile(latency,95)),'latency_scope':'20 sequential in-process requests; excludes network'}
    pd.DataFrame(results).to_csv(out/'tests.csv',index=False); (out/'summary.json').write_text(json.dumps(summary,indent=2)); shutil.make_archive(str(out),'zip',out); print(json.dumps(summary,indent=2)); assert all(r['pass'] for r in results)
if __name__=='__main__':
    run_tests()
    if os.environ.get('RECOMMENDIQ_SERVE')=='1':
        import uvicorn
        uvicorn.run(app,host='127.0.0.1',port=8000)
