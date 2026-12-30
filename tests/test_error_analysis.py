import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from error_analysis import audit,fingerprint
T=[("negligence",["a","b","c","d","e"],0),("contract",["a","b","c","d","e"],1),("appeal",["a","b","c","d","e"],2)]
P={"base":[1,1,0],"tuned":[0,0,2]}
class Tests(unittest.TestCase):
    def test_disagreement(self):
        r=audit(T,P,"base","tuned",20)["slices"]["all"]
        self.assertEqual(r["corrected_baseline_errors"],2)
        self.assertEqual(r["candidate_regressions"],1)
        self.assertAlmostEqual(r["difference"],1/3)
    def test_invalid(self):
        with self.assertRaises(ValueError): audit(T,{"base":[1],"tuned":[0,0,2]},"base","tuned",20)
    def test_fingerprint(self):
        self.assertNotEqual(fingerprint(T),fingerprint(list(reversed(T))))
    def test_empty_slice(self):
        r=audit(T,P,"base","tuned",20)
        self.assertEqual(r["slices"]["gold_E"],{"n":0})
if __name__=="__main__": unittest.main()
