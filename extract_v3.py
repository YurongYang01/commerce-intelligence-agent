"""Reduce published per-pair trace archives to numerical replay inputs. Never retain provider reasoning or raw records."""
from pathlib import Path
import json, tarfile, re, hashlib
import numpy as np
ROOT=Path('v3_data');REPO=ROOT/'paper_repo';DOMAINS=('wdc','billiger-de','dn7-walmart-amazon')
MODELS=('pplx_v12','jev','clef','luna_decisions','clef_flash','kev')
EXPECTED={'zeroshot_dp_runs123.tar.gz':'aa7c827a043b68b47622e5531bf5bc09fe23335baa91c4f291c5ebb37a11e0ca','frontier_llms_runs123.tar.gz':'679a17857e35cd247c794b41d91e7530efcb30dabc02e2fc761bda04eeb38f9d','prompt_and_threshold_validation.tar.gz':'920516a70bcde8458ec963f4d7e23bdcdc1e3c68e3ca995e6471b54b07ff0513'}
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def pick(name,archive):
 p=name.split('/')
 if len(p)<6:return None
 domain=p[-2];model=p[-4];variant=p[-3];filename=p[-1]
 if domain not in DOMAINS:return None
 if archive.startswith('prompt_and') and 'promptval_run01' in name and variant=='B0' and filename=='valid.jsonl' and model in MODELS:return (domain,'valid',model)
 if archive.startswith('zeroshot') and variant=='B0' and filename=='test.jsonl':
  run=p[1]
  if run.startswith('pplx12_b0_run02') and model=='pplx_v12':return (domain,'test2',model)
  if run.startswith('pplx12_b0_run03') and model=='pplx_v12':return (domain,'test3',model)
  if run in ('run2','run3') and model in MODELS and model!='pplx_v12': return (domain,'test'+run[-1],model)
 if archive.startswith('frontier') and 'sota_run0' in name and model=='argon4' and filename=='test.jsonl':
  return (domain,'test'+('2' if 'sota_run02' in name else '3'),'argon4')
 return None
def main():
 out={}
 for file,expected in EXPECTED.items():
  path=ROOT/file;actual=sha(path);assert actual==expected,(file,actual)
  with tarfile.open(path,'r|gz') as tar:
   for m in tar:
    if not m.isfile():continue
    key=pick(m.name,file)
    if not key:continue
    assert key not in out,key
    scores={}
    for line in tar.extractfile(m):
     x=json.loads(line)
     p=x.get('probability_match')
     pred=x.get('prediction')
     attempts=x.get('attempts') or []
     cost_values=[a.get('cost') for a in attempts]
     costs=[float(v) for v in cost_values if isinstance(v,(int,float)) and not isinstance(v,bool)]
     # No provider response or generated explanation is extracted.
     scores[x['pair_id']]={'input_hash':x.get('input_hash'),'p':float(p) if isinstance(p,(int,float)) else None,'pred':int(pred) if pred in (0,1) else None,'cost':sum(costs) if costs else None,'cost_partial':len(costs)!=len(attempts),'attempts':len(attempts)}
    out[key]=scores
    print(key,len(scores),m.name,flush=True)
 for domain in DOMAINS:
  for split in ('valid','test2','test3'):
   cases=json.load(open(REPO/'data'/domain/('valid.json' if split=='valid' else 'test.json')))
   keys=[x['pair_id'] for x in cases];hashes={x['pair_id']:x['input_hash'] for x in cases};models=MODELS if split=='valid' else MODELS+('argon4',)
   arrays={'pair_id':np.array(keys),'label':np.array([int(x['label']) for x in cases]),'left_id':np.array([x['entity_ids']['left'] for x in cases])}
   for model in models:
    d=out[(domain,split,model)];assert set(d)==set(keys),(domain,split,model,len(d),len(keys),len(set(keys)-set(d)),len(set(d)-set(keys)))
    assert all(d[k]['input_hash']==hashes[k] for k in keys),(domain,split,model,'input hash mismatch')
    assert all(d[k]['pred'] is not None for k in keys),(domain,split,model,'missing prediction')
    missing=sum(d[k]['cost'] is None for k in keys);partial=sum(d[k]['cost_partial'] for k in keys);print('cost audit',domain,split,model,missing,partial,flush=True)
    if model!='argon4':assert all(d[k]['p'] is not None and 0<=d[k]['p']<=1 for k in keys),(domain,split,model,'missing probability')
    arrays[model+'_p']=np.array([d[k]['p'] if d[k]['p'] is not None else np.nan for k in keys]);arrays[model+'_pred']=np.array([d[k]['pred'] for k in keys]);arrays[model+'_cost']=np.array([d[k]['cost'] if d[k]['cost'] is not None else np.nan for k in keys]);arrays[model+'_cost_partial']=np.array([d[k]['cost_partial'] for k in keys])
   np.savez_compressed(ROOT/f'{domain}-{split}.npz',**arrays)
   print('verified',domain,split,len(keys),flush=True)
if __name__=='__main__':main()
