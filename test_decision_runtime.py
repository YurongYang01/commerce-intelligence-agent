import unittest,tempfile
from pathlib import Path
from decision_runtime import Decision,cache_key,Cache,run_manager
def case(i=1,title='Pico 2'):
 return {'benchmark':'wdc','pair_id':str(i),'records':{'left':{'title':title,'brand':'Raspberry Pi'},'right':{'title':'Pico 2','brand':'Raspberry Pi'}}}
class Tests(unittest.TestCase):
 def test_content_version(self):self.assertNotEqual(cache_key(case(),'m','p'),cache_key(case(title='Pico W'),'m','p'))
 def test_model_version(self):self.assertNotEqual(cache_key(case(),'m1','p'),cache_key(case(),'m2','p'))
 def test_prompt_version(self):self.assertNotEqual(cache_key(case(),'m','p1'),cache_key(case(),'m','p2'))
 def test_order(self):
  a=case(title='Pico W');b={**a,'records':{'left':a['records']['right'],'right':a['records']['left']}};self.assertNotEqual(cache_key(a,'m','p'),cache_key(b,'m','p'))
 def test_validation(self):
  for d in (Decision(-.1,1,0),Decision(float('nan'),1,0),Decision(.5,2,0),Decision(.5,1,-1),Decision(None,1,0)):
   with self.assertRaises(ValueError):d.validate(primary=True)
 def test_cache(self):
  with tempfile.TemporaryDirectory() as tmp:
   c=Cache(Path(tmp)/'db');calls=[]
   def w(m,x):calls.append(m);return Decision(.7,1,.001)
   d,h=c.call(case(),'pplx_v12','m','p',w);self.assertFalse(h)
   d,h=c.call(case(),'pplx_v12','m','p',w);self.assertTrue(h)
   d,h=c.call(case(title='Pico W'),'pplx_v12','m','p',w);self.assertFalse(h);self.assertEqual(len(calls),2)
 def test_pending_failure(self):
  with tempfile.TemporaryDirectory() as tmp:
   c=Cache(Path(tmp)/'db')
   p={'model_revisions':{'pplx_v12':'m'},'prompt_revision':{'pplx_v12':'p'}}
   def fail(m,x):raise RuntimeError('blocked')
   r=run_manager([case()],p,fail,c);self.assertEqual(r['predictions'],[None]);self.assertFalse(r['auto_merge_allowed'])
 def test_budget(self):
  with tempfile.TemporaryDirectory() as tmp:
   c=Cache(Path(tmp)/'db');p={'model_revisions':{'pplx_v12':'m','argon4':'m2'},'prompt_revision':{'pplx_v12':'p','argon4':'p2'},'mean':[0]*19,'scale':[1]*19,'coef':[1]+[0]*18,'intercept':0.,'threshold':.5,'max_escalation_fraction':.05}
   calls=[]
   def w(m,x):calls.append(m);return Decision(.51 if m=='pplx_v12' else None,1,0.)
   cases=[case(i,title='Pico '+str(i)) for i in range(40)]
   r=run_manager(cases,p,w,c);self.assertEqual(calls.count('argon4'),2);self.assertEqual(r['new_calls'],42);self.assertFalse(r['auto_merge_allowed'])
if __name__=='__main__':unittest.main()
