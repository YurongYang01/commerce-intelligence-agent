import json, tempfile, unittest
from pathlib import Path
from commerce import Board, Manager, Workers, extract, validate, canonical_groups
def item(i=1,**kw):
    x={"id":i,"gtin":"12345678","name":"Test product","shop":"https://example.com","location_type":"ONLINE","price":4.99,"currency":"EUR","per":None,"date":"2026-01-01","proof_id":1,"duplicate_of":None,"source":"fixture"}
    x.update(kw);return x
class Tests(unittest.TestCase):
    def test_packaged_price_null_unit(self):self.assertEqual(validate(item()),[])
    def test_zero_price_reject(self):self.assertIn("invalid price",validate(item(price=0)))
    def test_missing_name_reject(self):self.assertIn("missing product name",validate(item(name=None)))
    def test_mixed_currency_not_compared(self):self.assertEqual(canonical_groups([item(),item(2,currency="USD")]),[])
    def test_same_gtin_group(self):self.assertEqual(len(canonical_groups([item(),item(2,date="2026-02-01")])),1)
    def test_duplicate_source_reject(self):self.assertIn("source marked duplicate",validate(item(duplicate_of=42)))
    def test_privacy(self):
        raw={"id":1,"owner":"private contributor","owner_comment":"private","proof":{"owner":"private"},"product_code":"12345678","location":{"type":"ONLINE","website_url":"https://example.com"}}
        x=extract(raw,"url","hash");self.assertTrue(not ({"owner","owner_comment","proof"}&x.keys()))
    def test_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            b=Board(Path(d)/"db");b.put(item());b.put(item());b.db.commit();self.assertEqual(len(b.rows()),1)
    def test_restart(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"db";b=Board(p);b.add("discover:1","discover",1);b.db.commit();b.start("discover:1")
            b.db.close();b=Board(p);self.assertEqual(b.tasks()[0]["status"],"pending");self.assertEqual(b.tasks()[0]["attempts"],1)
    def test_replan_and_review(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);b=Board(p/"db");m=Manager(b,pages=1,max_enrich=1)
            self.assertEqual(m.select()["key"],"discover:1")
            b.put(item(name=None));b.complete("discover:1");b.db.commit()
            self.assertEqual(m.select()["key"],"enrich:12345678")
            b.fail("enrich:12345678","not found",False);b.db.commit()
            self.assertEqual(m.select()["key"],"verify")
    def test_stale_verification_blocks_match(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);b=Board(p/"db");w=Workers(b,p);b.put(item());w.run({"kind":"verify","arg":None});b.put(item(2))
            with self.assertRaises(ValueError):w.run({"kind":"match","arg":None})
    def test_report_requires_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);b=Board(p/"db");w=Workers(b,p)
            with self.assertRaises(ValueError):w.run({"kind":"report","arg":None})
if __name__=="__main__": unittest.main()
