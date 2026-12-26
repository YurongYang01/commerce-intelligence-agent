import unittest
from bailian_live import parse,record,prompt,extract,scrub
class Tests(unittest.TestCase):
 def test_schema(self):self.assertEqual(parse('{"scores":[98,3]}',2),[98,3])
 def test_cardinality(self):
  with self.assertRaises(ValueError):parse('{"scores":[1,2,3]}',2)
 def test_range(self):
  with self.assertRaises(ValueError):parse('{"scores":[101]}',1)
 def test_type(self):
  with self.assertRaises(ValueError):parse('{"scores":[true]}',1)
 def test_scrub(self):
  x=scrub('Product x, email hello@example.com https://example.com',400)
  self.assertNotIn('hello@example.com',x);self.assertNotIn('https://example.com',x)
 def test_no_labels(self):
  x={'pair_id':'secret-pair-id','label':1,'records':{'left':{'title':'Pico'},'right':{'title':'Pico W'}}}
  p=prompt([x]);self.assertNotIn('secret-pair-id',p);self.assertNotIn('"label"',p)
 def test_reasoning_not_extracted(self):
  d={'output':[{'type':'reasoning','summary':[{'text':'private model reasoning'}]},{'type':'message','content':[{'type':'output_text','text':'{"scores":[20]}'}]}]}
  self.assertEqual(extract(d),'{"scores":[20]}')
if __name__=='__main__':unittest.main()
