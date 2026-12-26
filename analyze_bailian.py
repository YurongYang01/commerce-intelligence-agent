"""Aggregate actual benchmark results without exposing key, raw records, or private model reasoning."""
import json,statistics
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_fscore_support,brier_score_loss
from router_v3 import load,train,PRIMARY,metric
OUT=Path('v4_outputs')
def read(name):
 p=OUT/(name+'.jsonl')
 return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
def scores(a):return {k:v/100 for x in a if x.get('valid') for k,v in zip(x['pair_ids'],x['scores'])}
def summarize(a):
 usage={k:sum(x.get('usage',{}).get(k,0) for x in a) for k in ('input_tokens','output_tokens','reasoning_tokens','equivalent_yuan')}
 sec=[x['seconds'] for x in a if 'seconds' in x]
 return {'http_calls':len(a),'valid_batches':sum(x.get('valid',False) for x in a),'valid_pairs':sum(len(x['pair_ids']) for x in a if x.get('valid')),'usage':usage,'p50_batch_seconds':float(np.percentile(sec,50)) if sec else None,'p95_batch_seconds':float(np.percentile(sec,95)) if sec else None}
def main():
 report=json.load(open(OUT/'live_report.json'))
 if 'test_base' not in report:raise RuntimeError('test incomplete')
 stages={k:summarize(read(k)) for k in ('pilot_single','pilot_batch','validation','test','thinking_escalation')}
 base=scores(read('test'));es=scores(read('thinking_escalation'));cs={**base,**es};ids=report['requested_test_ids'];t=report['threshold']
 d=load('wdc','test2');ix={x:i for i,x in enumerate(d['pair_id'])};indices=np.array([ix[x] for x in ids]);y=d['label'][indices]
 # Historical replay comparators on identical actual test sample, not new inference.
 v=load('wdc','valid');r=train(v)
 p=r.score_base(d[PRIMARY+'_p'][indices],d['e'][indices]);pred=(p>=r.base_t).astype(int);sel=np.argsort(np.abs(p-r.base_t),kind='stable')[:round(len(ids)*.05)];q=pred.copy();q[sel]=d['argon4_pred'][indices][sel]
 comparators={'pplx_calibrated_trace':metric(y,pred),'v3_5pct_trace':metric(y,q),'argon_full_trace':metric(y,d['argon4_pred'][indices])}
 actual=np.array([base.get(k,-1)>=t for k in ids]);cascade=np.array([cs.get(k,-1)>=t for k in ids]);z=np.array([base.get(k,np.nan) for k in ids]);valid=np.isfinite(z)
 eq=sum(stages[k]['usage']['equivalent_yuan'] for k in ('test','thinking_escalation'))
 base_cost=stages['test']['usage']['equivalent_yuan'];reasoning=stages['thinking_escalation']['usage']['reasoning_tokens']
 out={'model':report['model'],'test_count':len(ids),'test_positives':int(y.sum()),'threshold':t,'base':metric(y,actual),'cascade':metric(y,cascade),'coverage':float(valid.mean()),'stage_usage':stages,'reported_total_usage':report['totals'],'base_equivalent_yuan_per_1k_pairs':base_cost*1000/len(ids),'cascade_equivalent_yuan_per_1k_pairs':eq*1000/len(ids),'thinking_reasoning_tokens':reasoning,'base_brier_self_scores':float(brier_score_loss(y[valid],z[valid])),'same_sample_historical_comparators':comparators,'test_wall_seconds':report['test_wall_seconds'],'escalation':report.get('escalation'),'note':'Actual Qwen API calls, same-sample comparators are historical trace replay. Self-reported match score is not a native probability. Listed yuan equivalent ignores discounts/free quotas, not an actual bill.'}
 Path(OUT/'analysis.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
