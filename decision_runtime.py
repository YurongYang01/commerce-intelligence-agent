"""Production-facing decision manager: bounded escalation, typed worker interface, versioned cache."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,json,sqlite3,math
import numpy as np
from router_v3 import evidence,inputs
def canonical(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def cache_key(case,model_revision,prompt_revision):
    # Ordered offer contents, not seller SKU alone; one changed source attribute invalidates.
    return hashlib.sha256(canonical({'records':case['records'],'benchmark':case['benchmark'],'model_revision':model_revision,'prompt_revision':prompt_revision}).encode()).hexdigest()
@dataclass(frozen=True)
class Decision:
    probability:float|None
    prediction:int
    cost:float
    def validate(self,primary=False):
        if self.prediction not in (0,1) or self.cost<0 or not math.isfinite(self.cost):raise ValueError('invalid decision')
        if self.probability is not None and not (math.isfinite(self.probability) and 0<=self.probability<=1):raise ValueError('invalid probability')
        if primary and self.probability is None:raise ValueError('primary probability missing')
class Cache:
    def __init__(self,path):
        self.db=sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS decisions(key TEXT PRIMARY KEY,payload TEXT NOT NULL)')
        self.db.commit()
    def call(self,case,model,revision,prompt,worker):
        key=cache_key(case,revision,prompt);row=self.db.execute('SELECT payload FROM decisions WHERE key=?',(key,)).fetchone()
        if row:
            d=Decision(**json.loads(row[0]));d.validate(model=='pplx_v12');return d,True
        d=worker(model,case);d.validate(model=='pplx_v12')
        self.db.execute('INSERT OR REPLACE INTO decisions VALUES(?,?)',(key,canonical(d.__dict__)));self.db.commit()
        return d,False
def primary_prob(policy,p,features):
    x=inputs(np.asarray(p),np.asarray(features));z=(x-np.asarray(policy['mean']))/np.asarray(policy['scale'])
    q=z@np.asarray(policy['coef'])+policy['intercept'];return 1/(1+np.exp(-np.clip(q,-40,40)))
def run_manager(cases,policy,worker,cache,*,allow_domain=False):
    # Unvalidated domain cannot auto-approve matches. Forced prediction is for offline evaluation only.
    if len(cases)==0:return {'predictions':[],'escalated':[],'new_calls':0,'cache_hits':0,'recorded_new_cost':0,'auto_merge_allowed':False}
    p=[];new=hits=0;cost=0.;failures=[]
    for c in cases:
        try:
            d,h=cache.call(c,'pplx_v12',policy['model_revisions']['pplx_v12'],policy['prompt_revision']['pplx_v12'],worker);p.append(d.probability);hits+=int(h);new+=int(not h);cost+=0 if h else d.cost
        except Exception:
            p.append(None);failures.append(c['pair_id'])
    valid=np.array([i for i,x in enumerate(p) if x is not None],dtype=int)
    pred=[None]*len(cases);escalated=[]
    if len(valid):
        pb=primary_prob(policy,[p[i] for i in valid],[evidence(cases[i]) for i in valid]);t=policy['threshold']
        for i,v in zip(valid,pb):pred[i]=int(v>=t)
        cap=min(len(valid),round(len(cases)*policy['max_escalation_fraction']))
        order=valid[np.argsort(np.abs(pb-t),kind='stable')[:cap]]
        for i in order:
            c=cases[int(i)]
            try:
                d,h=cache.call(c,'argon4',policy['model_revisions']['argon4'],policy['prompt_revision']['argon4'],worker)
                hits+=int(h);new+=int(not h);cost+=0 if h else d.cost;pred[int(i)]=d.prediction;escalated.append(c['pair_id'])
            except Exception:pred[int(i)]=None;failures.append(c['pair_id'])
    return {'predictions':pred,'escalated':escalated,'new_calls':new,'cache_hits':hits,'recorded_new_cost':cost,'failed_pairs':failures,'auto_merge_allowed':False}
