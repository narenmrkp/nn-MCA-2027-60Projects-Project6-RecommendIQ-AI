from pathlib import Path
import zipfile, json, shutil, threading
import numpy as np, pandas as pd, joblib, gradio as gr
import plotly.express as px
ROOT=Path('/content/RecommendIQ_Project_06'); ROOT.mkdir(exist_ok=True)
with zipfile.ZipFile('/content/RecommendIQ_Project_06.zip') as z:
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
def chart(df,x,y,color=None,title=''):
    fig=px.bar(df,x=x,y=y,color=color,barmode='group',title=title,color_discrete_sequence=['#7c3aed','#f59e0b','#0891b2','#16a34a','#db2777']); fig.update_layout(height=285,margin=dict(l=35,r=12,t=45,b=35),paper_bgcolor='#faf5ff',plot_bgcolor='#faf5ff',legend_orientation='h'); return fig
def display(r): return r.round(5)
def recommend(u,method,k):
    r=rank(u,method,k)
    with lock: history.append({'user_id':int(u),'method':method,'k':int(k),'top_product':int(r.product_id.iloc[0])})
    return display(r),chart(r,'category','score',title='Ranked product scores (summed by category)')
def similar(i,k):
    i=int(i); x=F@F[i]; x[i]=-np.inf; ids=np.argsort(-x,kind='stable')[:int(k)]; r=P.iloc[ids].copy(); r['similarity']=x[ids]; return display(r)
def prefs(u):
    r=D[(D.user_id==int(u))&(D.split=='train')].merge(P,on='product_id'); g=r.groupby('category',as_index=False).weight.sum(); return chart(g,'category','weight',title='Training interaction preferences'),r[['product_id','name','category','weight']]
def cold(cat,k):
    r=P.copy(); r['score']=m['pop']; r=r if cat=='All' else r[r.category==cat]; return display(r.sort_values('score',ascending=False,kind='stable').head(int(k)))
def custom(u,k,a,b,c,d): return display(rank(u,'Hybrid',k,[a,b,c,d]))
def compare(k):
    r=T[T.k==int(k)]; return display(r),chart(r,'model','ndcg',title='Independent test NDCG'),chart(r,'model','hit_rate',title='Independent test hit rate')
def diversity(u,method,k):
    r=rank(u,method,k); f=F[r.product_id.to_numpy()]; n=len(f); div=float((1-f@f.T).sum()/(n*(n-1))) if n>1 else 0.; return display(r),f'Unique categories: {r.category.nunique()} | Mean pairwise content distance: {div:.4f}',chart(T[T.k==int(k)],'model','coverage',title='Offline catalogue coverage') if int(k) in [5,10,20] else chart(T[T.k==10],'model','coverage',title='Offline coverage @10')
def batch(file,method,k):
    df=pd.read_csv(file); ids=df['user_id'];
    if len(ids)>200 or len(ids)==0 or not np.all(ids==ids.astype(int)): raise gr.Error('Provide 1–200 integer user_id rows')
    r=pd.concat([rank(u,method,k).assign(user_id=int(u)) for u in ids]); path='/content/RecommendIQ_batch.csv'; r.to_csv(path,index=False); return display(r.head(100)),path
def explain(u,k):
    r=rank(u,'Hybrid',k); ids=r.product_id.to_numpy(); x=normalized(components(int(u)))[:,ids]*W[:,None]; out=r[['rank','product_id','name','score']].copy()
    for j,n in enumerate(names[:4]): out[n]=x[j]
    return display(out),chart(out.melt(id_vars=['rank'],value_vars=names[:4]),'rank','value','variable','Weighted ranking contributions')
def export():
    out=Path('/content/RecommendIQ_Phase2_Reports'); out.mkdir(exist_ok=True)
    for n in ['test_metrics.csv','validation_metrics.csv','summary.json']: shutil.copy(ROOT/n,out/n)
    (out/'reference_parity.json').write_text(json.dumps(parity,indent=2)); pd.DataFrame(history,columns=['user_id','method','k','top_product']).to_csv(out/'history.csv',index=False); shutil.copy(__file__,out/'RecommendIQ_Phase2.py'); return shutil.make_archive(str(out),'zip',out),pd.DataFrame(history)
CSS=''' .gradio-container{max-width:100%!important;padding:10px 18px!important;background:#f7f2ff!important} #hero{background:linear-gradient(110deg,#35116b,#7835bd);color:white;padding:16px;border-radius:14px;border:2px solid #eebc55} #hero h1,#hero p{color:white;margin:4px} .inputs{background:#ffebcf!important;border:1px solid #efb55b!important;padding:10px!important;border-radius:12px} .outputs{background:#eee4ff!important;border:1px solid #c4a5f8!important;padding:10px!important;border-radius:12px} .kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.kpis div{background:linear-gradient(135deg,#5b21b6,#8b5cf6);color:white;padding:12px;border-radius:10px;text-align:center}.kpis b{font-size:24px;color:#ffe39b} button.primary{background:linear-gradient(90deg,#6d28d9,#9333ea)!important;color:white!important} .tab-nav button.selected{background:#6d28d9!important;color:white!important} @media(max-width:700px){.kpis{grid-template-columns:repeat(2,1fr)}} '''
def uid(): return gr.Number(value=1024,label='Customer ID (0–4999)',precision=0)
def kk(): return gr.Slider(5,20,value=10,step=5,label='Top K')
def algo(): return gr.Dropdown(names,value='Hybrid',label='Algorithm')
def table(): return gr.Dataframe(interactive=False,wrap=False,max_height=360)
with gr.Blocks(title='RecommendIQ AI') as demo:
    gr.HTML('<div id="hero"><h1>RecommendIQ AI | Project 06/60</h1><p>Enterprise E-Commerce Recommendation Intelligence</p><p>Author: Narendra Nandyala — Former Jr Works Manager (Group-B Gazetted, Ministry of Defence, Govt of India) · MCA Cyber Security, SRM-IST (Pursuing)</p></div>')
    with gr.Tab('01 Dashboard'):
        gr.HTML('<div class="kpis"><div>Customers<br><b>5,000</b></div><div>Products<br><b>1,000</b></div><div>Interactions<br><b>200,000</b></div><div>Hybrid NDCG@10<br><b>0.04775</b></div></div>')
        with gr.Row(): gr.Plot(chart(T[T.k==10],'model','ndcg',title='Ranking quality @10')); gr.Plot(chart(T[T.k==10],'model','coverage',title='Catalogue coverage @10'))
        gr.Dataframe(display(T[T.k==10]),interactive=False)
    with gr.Tab('02 Personalized'):
        with gr.Row():
            with gr.Column(scale=1,elem_classes=['inputs']): u=uid(); a=algo(); k=kk(); b=gr.Button('Recommend',variant='primary')
            with gr.Column(scale=3,elem_classes=['outputs']): r=table(); p=gr.Plot()
        b.click(recommend,[u,a,k],[r,p])
    with gr.Tab('03 Similar products'):
        with gr.Row():
            with gr.Column(scale=1,elem_classes=['inputs']): i=gr.Number(value=42,precision=0,label='Product ID (0–999)'); k=kk(); b=gr.Button('Find similar',variant='primary')
            with gr.Column(scale=3,elem_classes=['outputs']): r=table()
        b.click(similar,[i,k],r)
    with gr.Tab('04 Preferences'):
        with gr.Row(elem_classes=['inputs']): u=uid(); b=gr.Button('Analyze',variant='primary')
        with gr.Row(elem_classes=['outputs']): p=gr.Plot(); r=table()
        b.click(prefs,u,[p,r])
    with gr.Tab('05 Cold start'):
        with gr.Row(elem_classes=['inputs']): c=gr.Dropdown(['All']+sorted(P.category.unique().tolist()),value='All',label='Category'); k=kk(); b=gr.Button('Recommend',variant='primary')
        gr.Markdown('Popularity fallback for new customers; no separate cold-start evaluation.'); r=table(); b.click(cold,[c,k],r)
    with gr.Tab('06 Hybrid weights'):
        with gr.Row(elem_classes=['inputs']): u=uid(); k=kk(); sliders=[gr.Slider(0,1,value=float(v),step=.05,label=n) for n,v in zip(names,W)]
        b=gr.Button('Apply weights',variant='primary'); r=table(); b.click(custom,[u,k,*sliders],r)
    with gr.Tab('07 Model comparison'):
        with gr.Row(elem_classes=['inputs']): k=kk(); b=gr.Button('Compare',variant='primary')
        with gr.Row(elem_classes=['outputs']): p=gr.Plot(); q=gr.Plot()
        r=table(); b.click(compare,k,[r,p,q])
    with gr.Tab('08 Top-K analytics'):
        with gr.Row(): gr.Plot(chart(T,'model','recall','k','Recall by K')); gr.Plot(chart(T,'model','ndcg','k','NDCG by K'))
        gr.Dataframe(display(T),interactive=False,max_height=300)
    with gr.Tab('09 Coverage & diversity'):
        with gr.Row(elem_classes=['inputs']): u=uid(); a=algo(); k=kk(); b=gr.Button('Analyze diversity',variant='primary')
        t=gr.Textbox(label='Diversity summary');
        with gr.Row(elem_classes=['outputs']): r=table(); p=gr.Plot()
        b.click(diversity,[u,a,k],[r,t,p])
    with gr.Tab('10 Batch'):
        with gr.Row(elem_classes=['inputs']): f=gr.File(label='CSV with user_id column',file_types=['.csv'],type='filepath'); a=algo(); k=kk(); b=gr.Button('Run batch',variant='primary')
        with gr.Row(elem_classes=['outputs']): r=table(); o=gr.File(label='Full CSV')
        b.click(batch,[f,a,k],[r,o])
    with gr.Tab('11 Explanations'):
        with gr.Row(elem_classes=['inputs']): u=uid(); k=kk(); b=gr.Button('Explain hybrid ranking',variant='primary')
        with gr.Row(elem_classes=['outputs']): r=table(); p=gr.Plot()
        b.click(explain,[u,k],[r,p])
    with gr.Tab('12 Reports & history'):
        gr.JSON(parity,label='Reference parity'); b=gr.Button('Export reports & refresh history',variant='primary');
        with gr.Row(): f=gr.File(); r=table()
        b.click(export,None,[f,r])
if __name__=='__main__': demo.launch(share=True,theme=gr.themes.Soft(primary_hue='violet',secondary_hue='amber'),css=CSS)
