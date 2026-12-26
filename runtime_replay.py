"""Export independently trained policy; exercise cold/warm actual trace-worker interface."""
import json, tempfile
from pathlib import Path
import numpy as np
from router_v3 import train,load,metric,ROOT
from decision_runtime import Cache,Decision,run_manager
def main():
 r=train(load('wdc','valid'));sc=r.base.named_steps['standardscaler'];clf=r.base.named_steps['logisticregression']
 p={'policy_version':'v3-confidence-5pct','model_revisions':{'pplx_v12':'pplx-decider-v1.2-paper-traces-oct2026','argon4':'gemini-4-argon-paper-traces-nov2026'},'prompt_revision':{'pplx_v12':'paper-DP-B0','argon4':'paper-E0-frontier'},'mean':sc.mean_.tolist(),'scale':sc.scale_.tolist(),'coef':clf.coef_[0].tolist(),'intercept':float(clf.intercept_[0]),'threshold':r.base_t,'max_escalation_fraction':.05,'auto_merge_allowed':False}
 Path('v3_outputs/policy.json').write_text(json.dumps(p,indent=2))
 d=load('wdc','test2');cases=json.load(open(ROOT/'paper_repo/data/wdc/test.json'));index={x['pair_id']:i for i,x in enumerate(cases)}
 def worker(m,c):
  i=index[c['pair_id']];p_=d[m+'_p'][i];return Decision(None if np.isnan(p_) else float(p_),int(d[m+'_pred'][i]),float(d[m+'_cost'][i]))
 with tempfile.TemporaryDirectory() as tmp:
  cache=Cache(Path(tmp)/'db');cold=run_manager(cases,p,worker,cache);warm=run_manager(cases,p,worker,cache)
  assert cold['predictions']==warm['predictions'];assert cold['new_calls']==len(cases)+225 and warm['new_calls']==0
  out={'cold':{k:v for k,v in cold.items() if k not in ('predictions','escalated')},'warm':{k:v for k,v in warm.items() if k not in ('predictions','escalated')},'cold_f1':metric(d['label'],np.array(cold['predictions']))['f1'],'escalated':len(cold['escalated']),'note':'Published model trace worker, not live provider calls. Warm run cache hit test, no claimed API bill.'}
 Path('v3_outputs/runtime_replay.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
