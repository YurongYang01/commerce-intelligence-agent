import json, numpy as np
from pathlib import Path
from router_v3 import load,train,bootstrap,PRIMARY,metric
def main():
 r=train(load('wdc','valid'));out={}
 for domain in ('wdc','billiger-de','dn7-walmart-amazon'):
  for split in ('test2','test3'):
   d=load(domain,split);n=len(d['label']);p=r.score_base(d[PRIMARY+'_p'],d['e']);base=(p>=r.base_t).astype(int)
   ix=np.argsort(np.abs(p-r.base_t),kind='stable')[:round(n*.05)];cascade=base.copy();cascade[ix]=d['argon4_pred'][ix]
   out[domain+'-'+split]={'difference_vs_calibrated_primary_f1':metric(d['label'],cascade)['f1']-metric(d['label'],base)['f1'],'ci_vs_primary':bootstrap(d['label'],cascade,base,d['left_id']),'difference_vs_full_argon_f1':metric(d['label'],cascade)['f1']-metric(d['label'],d['argon4_pred'])['f1'],'ci_vs_full_argon':bootstrap(d['label'],cascade,d['argon4_pred'],d['left_id'])}
 Path('v3_outputs/intervals.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
