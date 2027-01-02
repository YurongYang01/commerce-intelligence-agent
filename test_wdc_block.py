import unittest
import numpy as np
from wdc_block import BM25,text_of,rrf,choose_order,retrieve,evaluate,price_replay,price_admissible
class BlockingTests(unittest.TestCase):
    def test_allowlist_disallows_identity_and_gold(self):
        row={"title":"Great Product","cluster_id":"secret","id":"id123","page_url":"secreturl","label":"1"}
        self.assertEqual(text_of(row),text_of({"title":"Great Product"}))
    def test_ranking(self):
        i=BM25(["red phone 128gb","blue phone 256gb","red camera"],"word")
        rank,w,_=i.rank(i.tokens("blue phone 256gb"))
        self.assertEqual(rank[0],1);self.assertEqual(w,i.estimate(i.tokens("blue phone 256gb")))
    def test_rrf_rank_and_uniqueness(self):
        self.assertEqual(rrf(np.array([1,2,3]),np.array([2,5,3]))[0],2)
        self.assertEqual(len(rrf(np.array([1,2,3]),np.array([2,5,3]))),4)
    def test_exact_call_cap_and_no_candidate_inflation(self):
        docs=[str(i)+" phone" for i in range(120)]
        ix={k:BM25(docs,k) for k in ("word","char")}
        q=["0 phone","1 phone","3 phone","4 phone"]
        rows,w=retrieve(["a","b","c","d"],q,ix,"word","manager")
        self.assertEqual(w["alt_calls"],1);self.assertEqual(w["ranking_calls"],5)
        self.assertTrue(all(len(x)==100 for x in rows))
    def test_work_cap(self):
        docs=[str(i)+" long phone" for i in range(120)]
        ix={k:BM25(docs,k) for k in ("word","char")}
        _,w=retrieve(["a","b","c","d"],["0 phone","1 phone","3 phone","4 phone"],ix,"word","margin",mode="work")
        self.assertLessEqual(w["alt_postings"],w["possible_alt_postings"]//4)
        self.assertLessEqual(w["alt_calls"],1)
    def test_missing_positives_counted(self):
        rows=[{"ltable_id":"a","rtable_id":"b","label":"1"},{"ltable_id":"missing","rtable_id":"b","label":"1"}]
        res=evaluate(["a"],["b"],[np.array([0])],rows,({"a"},{"b"}))
        self.assertEqual(res["5"]["positive_hits"],1);self.assertEqual(res["5"]["positive_total"],2)
        self.assertEqual(res["5"]["missing_positive_offers"],1);self.assertEqual(res["5"]["unseen_total"],1)
    def test_price_contract(self):
        self.assertEqual(len(price_replay()),10)
        self.assertEqual(price_admissible({},{}, "unknown"),"identity_unverified")
if __name__=="__main__":unittest.main()
