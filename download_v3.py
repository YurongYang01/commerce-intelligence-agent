"""Fetch published artifacts at pinned revision and verify hashes. No paid API."""
import hashlib,subprocess,urllib.request
from pathlib import Path
from extract_v3 import EXPECTED
ROOT=Path('v3_data');ROOT.mkdir(exist_ok=True)
BASE='https://github.com/wbsg-uni-mannheim/decision-models-4-entity-matching/releases/download/raw-results-v1/'
COMMIT='e8ca6853ba1d54fde79fa786b19aa89a53aa8a52'
for name,expected in EXPECTED.items():
 p=ROOT/name
 if not p.exists():
  tmp=p.with_suffix(p.suffix+'.part')
  with urllib.request.urlopen(urllib.request.Request(BASE+name,headers={'User-Agent':'CommerceResearchLab/0.3'}),timeout=240) as r,open(tmp,'wb') as f:
   for b in iter(lambda:r.read(1024*1024),b''):f.write(b)
  tmp.replace(p)
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 assert h.hexdigest()==expected,(name,h.hexdigest())
 print('verified',name)
repo=ROOT/'paper_repo'
if not repo.exists():
 subprocess.run(['git','clone','https://github.com/wbsg-uni-mannheim/decision-models-4-entity-matching.git',str(repo)],check=True)
 subprocess.run(['git','-C',str(repo),'checkout','--detach',COMMIT],check=True)
assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==COMMIT
