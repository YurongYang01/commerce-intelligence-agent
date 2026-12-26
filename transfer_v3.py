"""Locked WDC-trained policy transferred to untouched hard Dn7 retail pairs; no retuning."""
import json
from pathlib import Path
import numpy as np
from router_v3 import load,train,evaluate,bootstrap,metric,PRIMARY,Replay,inputs
def main():
 v=load('wdc','valid');r=train(v);out={'training':'WDC validation only; no Dn7 labels used for calibration','tests':{}}
 # Predictable 5% budget from prior protocol. 20% also predeclared as sensitivity.
 for split in ('test2','test3'):
  d=load('dn7-walmart-amazon',split);z,preds=evaluate(d,r)
  z['gain_vs_confidence_f1_ci_20pct']=bootstrap(d['label'],preds['0.2']['gain'],preds['0.2']['confidence'],d['left_id'])
  out['tests'][split]=z
  print(split,'base',z['primary_calibrated']['f1'],'frontier',z['single_raw']['argon4']['f1'],'5%',z['routes']['0.05']['frontier_confidence']['f1'],'20%',z['routes']['0.2']['frontier_risk']['f1'],flush=True)
 Path('v3_outputs/transfer_dn7.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
