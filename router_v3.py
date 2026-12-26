"""Validation-trained, budgeted multi-expert routing over published model traces.

The policy sees only initial model score and product evidence until an expert is selected.
No new provider inference is claimed. Test scores are read only by the replay adapter.
"""
from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
import json,re,hashlib,math
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import precision_recall_curve,precision_recall_fscore_support,accuracy_score,brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
ROOT=Path('v3_data')
PRIMARY='pplx_v12'
SECONDARIES=('jev','clef','luna_decisions','clef_flash','kev')
MODELS=(PRIMARY,)+SECONDARIES
BUDGETS=(.05,.10,.20,.40)
def norm(s):return re.sub(r'[^\w]+',' ',str(s or '').lower()).strip()
def jac(a,b):return len(a&b)/len(a|b) if a|b else 0.
def overlap(a,b):return len(a&b)/min(len(a),len(b)) if a and b else 0.
def price(n):
 try:
  v=float(str(n).replace(',','.'));return v if v>0 else None
 except Exception:return None
def codes(s):
 return {w for w in re.findall(r'[A-Za-z0-9]+(?:[-_/][A-Za-z0-9]+)*',s) if len(w)>=4 and re.search('[a-zA-Z]',w) and re.search('[0-9]',w)}
def evidence(x):
 a,b=x['records']['left'],x['records']['right'];al=norm(a.get('title',a.get('name')));bl=norm(b.get('title',b.get('name')))
 ad=norm(a.get('description',a.get('desc')))[:600];bd=norm(b.get('description',b.get('desc')))[:600]
 ab,bb=norm(a.get('brand')),norm(b.get('brand'));at,bt=set(al.split()),set(bl.split())
 an,bn=set(re.findall(r'\b\d+(?:[.,]\d+)?\b',al)),set(re.findall(r'\b\d+(?:[.,]\d+)?\b',bl))
 ac,bc=codes(al),codes(bl);ap,bp=price(a.get('price')),price(b.get('price'));same_cur=(a.get('priceCurrency')==b.get('priceCurrency')) and bool(a.get('priceCurrency') or (x['benchmark']=='billiger-de'))
 return [jac(at,bt),overlap(at,bt),jac(set((al+' '+ad).split()),set((bl+' '+bd).split())),jac(an,bn),bool(an and bn and not an&bn),jac(ac,bc),bool(ac and bc and not ac&bc),bool(ab and bb and ab==bb),bool(ab and bb and ab!=bb),bool(not ab or not bb),bool(not ad or not bd),min(len(al),len(bl))/max(1,len(al),len(bl)),math.log1p(len(al)+len(bl)),math.log1p(len(ad)+len(bd)),bool(same_cur and ap and bp),abs(math.log(ap/bp)) if same_cur and ap and bp else 0.,bool(al==bl and al),bool(al in bl or bl in al)]
def load(domain,split):
 z=np.load(ROOT/f'{domain}-{split}.npz');cases=json.load(open(ROOT/'paper_repo'/'data'/domain/('valid.json' if split=='valid' else 'test.json')))
 assert list(z['pair_id'])==[x['pair_id'] for x in cases]
 out={k:z[k] for k in z.files};out['e']=np.asarray([evidence(x) for x in cases],dtype=float);return out
def logit(p):
 p=np.clip(p,1e-5,1-1e-5);return np.log(p/(1-p))
def inputs(p,e):
 p=np.asarray(p);p=p[:,None] if p.ndim==1 else p
 return np.column_stack([logit(p),e])
def model():return make_pipeline(StandardScaler(),LogisticRegression(C=.35,max_iter=300))
def choose_threshold(y,p):
 pr,re,ts=precision_recall_curve(y,p);f=2*pr[:-1]*re[:-1]/np.maximum(pr[:-1]+re[:-1],1e-12)
 return float(ts[np.flatnonzero(f==f.max())[-1]]) if len(ts) else .5
def metric(y,pred):
 pr,rc,f,_=precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
 return {'precision':float(pr),'recall':float(rc),'f1':float(f),'accuracy':float(accuracy_score(y,pred)),'fp':int(((y==0)&(pred==1)).sum()),'fn':int(((y==1)&(pred==0)).sum()),'tp':int(((y==1)&(pred==1)).sum())}
def cost_array(d,m,mean):
 return np.where(np.isfinite(d[m+'_cost']),d[m+'_cost'],mean)
def wilson_low(k,n,z=1.96):
 if n==0:return 0
 p=k/n;return (p+z*z/(2*n)-z*math.sqrt((p*(1-p)+z*z/(4*n))/n))/(1+z*z/n)
def gate(y,p):
 # Conservative positive precision: observed >=95%, 95% Wilson lower >=90%, at least 30 positives.
 # Negative: observed >=99%, lower >=98%, at least 100 decisions.
 highs=[];lows=[]
 for t in np.unique(p):
  hi=p>=t;lo=p<=t;nh=hi.sum();nl=lo.sum()
  if nh>=30 and y[hi].mean()>=.95 and wilson_low(int(y[hi].sum()),int(nh))>=.90:highs.append(t)
  if nl>=100 and (1-y[lo]).mean()>=.99 and wilson_low(int((1-y[lo]).sum()),int(nl))>=.98:lows.append(t)
 hi=float(min(highs,default=2));lo=float(max([k for k in lows if k<hi],default=-1))
 return {'hi':hi,'lo':lo}
def selective(y,p,g):
 plus=p>=g['hi'];minus=p<=g['lo'];nplus=plus.sum();nminus=minus.sum()
 return {'auto_positive':int(nplus),'positive_precision':float(y[plus].mean()) if nplus else None,'positive_recall':float(y[plus].sum()/max(1,y.sum())),'auto_negative':int(nminus),'negative_precision':float(1-y[minus].mean()) if nminus else None,'review':int((~(plus|minus)).sum()),'coverage':float((plus|minus).mean())}
def crossfit(X,y,groups):
 oof=np.empty(len(y));folds=GroupKFold(5)
 for tr,va in folds.split(X,y,groups):
  q=model().fit(X[tr],y[tr]);oof[va]=q.predict_proba(X[va])[:,1]
 return model().fit(X,y),oof
@dataclass
class Router:
 base:object
 base_t:float
 stacks:dict
 stack_t:dict
 risk:dict
 full:object
 full_t:float
 gate:dict
 cost_mean:dict
 fixed:str
 error_risk:object
 validation:dict
 def score_base(self,p,e):return self.base.predict_proba(inputs(p,e))[:,1]
 def route(self,p,e,k,kind):
  # The only input to dispatch is primary probability and evidence; no secondary or labels.
  pb=self.score_base(p,e);X=np.column_stack([inputs(p,e),pb,pb>=self.base_t])
  if kind=='confidence':
   order=np.argsort(np.abs(pb-self.base_t),kind='stable')[:k]
   return order,np.repeat(self.fixed,len(order))
  gains=np.column_stack([self.risk[m].predict(X) for m in SECONDARIES])
  if kind=='costaware':
   objective=gains/np.array([max(self.cost_mean[m],1e-9) for m in SECONDARIES])
  else:objective=gains
  a=np.argmax(objective,axis=1);best=objective[np.arange(len(p)),a]
  order=np.argsort(-best,kind='stable')[:k]
  return order,np.array(SECONDARIES)[a[order]]
 def score_secondary(self,p,e,sec,m):return self.stacks[m].predict_proba(inputs(np.column_stack([p,sec]),e))[:,1]
def train(d):
 y=d['label'];e=d['e'];g=d['left_id'];p=d[PRIMARY+'_p']
 base,boof=crossfit(inputs(p,e),y,g);bt=choose_threshold(y,boof);base_pred=(boof>=bt).astype(int);tau=metric(y,base_pred)['f1'];X=np.column_stack([inputs(p,e),boof,base_pred])
 stacks={};st={};risk={};valmodels={};mean={}
 for m in MODELS:
  finite=d[m+'_cost'][np.isfinite(d[m+'_cost'])];mean[m]=float(np.mean(finite)) if len(finite) else 0.
 for m in SECONDARIES:
  Xs=inputs(np.column_stack([p,d[m+'_p']]),e);s,soof=crossfit(Xs,y,g);t=choose_threshold(y,soof);pred=(soof>=t).astype(int)
  # Differential utility of the F1 fractional objective, using validation-only decisions.
  gain=(2*y-tau)*(pred-base_pred)
  r=HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=9,min_samples_leaf=40,l2_regularization=2,learning_rate=.055,random_state=20261226).fit(X,gain)
  stacks[m]=s;st[m]=t;risk[m]=r;valmodels[m]={**metric(y,pred),'threshold':t,'cost_mean':mean[m]}
 fixed=max(SECONDARIES,key=lambda m:valmodels[m]['f1'])
 full,foof=crossfit(inputs(np.column_stack([d[m+'_p'] for m in MODELS]),e),y,g);ft=choose_threshold(y,foof);gate_=gate(y,foof)
 er=HistGradientBoostingRegressor(max_iter=65,max_leaf_nodes=9,min_samples_leaf=40,l2_regularization=2,learning_rate=.055,random_state=20261226).fit(X,((base_pred!=y)*(np.where(y==1,2-tau,tau))))
 return Router(base,bt,stacks,st,risk,full,ft,gate_,mean,fixed,er,{'base_oof':metric(y,base_pred),'base_threshold':bt,'stacks_oof':valmodels,'full_oof':metric(y,foof>=ft),'full_threshold':ft,'full_gate':gate_,'full_selective_oof':selective(y,foof,gate_)})
class Replay:
 def __init__(self,d,r):
  self.d=d;self.r=r;self.calls=[];self.cost=0.;self.partial=0;self.imputed=0
 def call(self,m,idx):
  idx=np.asarray(idx,dtype=int);self.calls.extend((m,int(i)) for i in idx)
  ca=self.d[m+'_cost'][idx];finite=np.isfinite(ca)
  fallback=self.r.cost_mean.get(m,float(np.nanmean(self.d[m+'_cost'])))
  self.cost+=float(np.where(finite,ca,fallback).sum());self.imputed+=int((~finite).sum());self.partial+=int(self.d[m+'_cost_partial'][idx].sum())
  return self.d[m+'_p'][idx] if m!='argon4' else self.d[m+'_pred'][idx]
 def stats(self,n):
  return {'calls':len(self.calls),'extra_calls':len(self.calls)-n,'cost_usd_per_1k_pairs':self.cost*1000/n,'imputed_cost_calls':self.imputed,'partial_attempt_cost_calls':self.partial}
def run_route(d,r,order,experts):
 n=len(d['label']);y=d['label'];e=d['e'];replay=Replay(d,r);p=replay.call(PRIMARY,np.arange(n));pb=r.score_base(p,e);pred=(pb>=r.base_t).astype(int)
 for m in set(experts):
  ix=order[experts==m]
  if len(ix):
   sec=replay.call(m,ix);pred[ix]=(r.score_secondary(p[ix],e[ix],sec,m)>=r.stack_t[m]).astype(int)
 return {**metric(y,pred),**replay.stats(n),'expert_counts':{str(m):int((experts==m).sum()) for m in set(experts)}},pred,pb
def evaluate(d,r):
 n=len(d['label']);y=d['label'];e=d['e'];p=d[PRIMARY+'_p'];pb=r.score_base(p,e)
 base,pred,_=run_route(d,r,np.array([],dtype=int),np.array([],dtype=str));results={'primary_calibrated':base,'primary_raw':metric(y,d[PRIMARY+'_pred']),'single_raw':{},'routes':{}}
 # Explicitly separate single-model baselines from the cascade.
 for m in MODELS+('argon4',):
  ca=d[m+'_cost'];fallback=r.cost_mean.get(m,float(np.nanmean(ca)));results['single_raw'][m]={**metric(y,d[m+'_pred']),'cost_usd_per_1k_pairs':float(np.nan_to_num(ca,nan=fallback).sum()*1000/n),'imputed_cost_calls':int((~np.isfinite(ca)).sum()),'partial_attempt_cost_calls':int(d[m+'_cost_partial'].sum())}
 R=Replay(d,r);probs=[R.call(m,np.arange(n)) for m in MODELS];full=r.full.predict_proba(inputs(np.column_stack(probs),e))[:,1];results['full_ensemble']={**metric(y,full>=r.full_t),**R.stats(n),'selective':selective(y,full,r.gate),'brier':float(brier_score_loss(y,full))}
 preds={}
 for budget in BUDGETS:
  k=round(n*budget);key=str(budget);results['routes'][key]={};preds[key]={}
  for kind in ('confidence','gain','costaware'):
   ix,ex=r.route(p,e,k,kind);out,pr,_=run_route(d,r,ix,ex);results['routes'][key][kind]=out;preds[key][kind]=pr
  # Same-count random controls, fixed secondary; use average over 10 seeds.
  rng=np.random.default_rng(20261226);rs=[]
  for _ in range(10):
   ix=rng.choice(n,k,replace=False);rs.append(run_route(d,r,ix,np.repeat(r.fixed,k))[0])
  results['routes'][key]['random_mean']={m:float(np.mean([x[m] for x in rs])) for m in ('f1','precision','recall','cost_usd_per_1k_pairs')}
  # Separate frontier escalation, no frontier labels/validation responses used in router.
  X=np.column_stack([inputs(p,e),pb,pb>=r.base_t]);risk=r.error_risk.predict(X)
  for label,ix in [('frontier_confidence',np.argsort(np.abs(pb-r.base_t),kind='stable')[:k]),('frontier_risk',np.argsort(-risk,kind='stable')[:k])]:
   replay=Replay(d,r);pp=replay.call(PRIMARY,np.arange(n));pr=(r.score_base(pp,e)>=r.base_t).astype(int);pr[ix]=replay.call('argon4',ix)
   results['routes'][key][label]={**metric(y,pr),**replay.stats(n)}
 return results,preds
def bootstrap(y,a,b,groups,seed=20261226):
 # Paired left-offer clustered interval; right-side dependencies may remain.
 unique=np.unique(groups);ix=[np.flatnonzero(groups==u) for u in unique];rng=np.random.default_rng(seed);vals=[]
 def f(y,p):
  tp=((y==1)&(p==1)).sum();return 2*tp/max(1,y.sum()+p.sum())
 for _ in range(300):
  j=np.concatenate([ix[i] for i in rng.integers(0,len(ix),len(ix))]);vals.append(f(y[j],a[j])-f(y[j],b[j]))
 return [float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5))]
def main():
 valid=load('wdc','valid');r=train(valid);print('trained',r.fixed,r.validation['base_oof'],r.validation['full_oof'],flush=True)
 report={'source':'Steiner, Peeters, Bizer (2026), Entity Matching using Decision Models. Published numerical trace replay only.','paper_url':'https://arxiv.org/abs/2610.34626','commit':'e8ca6853ba1d54fde79fa786b19aa89a53aa8a52','validation_count':len(valid['label']),'validation_groups':len(set(valid['left_id'])),'validation':r.validation,'fixed_expert':r.fixed,'primary':PRIMARY,'mean_cost_on_validation':r.cost_mean,'paper_published_reference':{'wdc_roberta_2024_unseen_f1':.6975,'ditto_2026_unseen_f1':.7123,'best_pplx_default_2026_unseen_f1':.8701,'reported_best_cascade_2026_unseen_f1':.9153},'tests':{}}
 for domain in ('wdc','billiger-de'):
  for split in ('test2','test3'):
   d=load(domain,split);assert not(set(d['left_id'])&set(valid['left_id'])) if domain=='wdc' else True
   result,preds=evaluate(d,r);result['gain_vs_confidence_f1_ci_20pct']=bootstrap(d['label'],preds['0.2']['gain'],preds['0.2']['confidence'],d['left_id'])
   report['tests'][domain+'-'+split]=result
   print(domain,split,'base',result['primary_calibrated']['f1'],'full',result['full_ensemble']['f1'],'20%',{k:round(v['f1'],4) for k,v in result['routes']['0.2'].items()},flush=True)
 Path('v3_outputs/router_results.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
