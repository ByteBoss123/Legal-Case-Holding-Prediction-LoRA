"""Post-hoc paired CaseHOLD error slices for existing notebook predictions.
Runs only on the official test data; never chooses a model or threshold.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import lh

def fingerprint(test):
    return hashlib.sha256(json.dumps(test,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def audit(test,predictions,baseline="qwen1.5b_zeroshot",candidate="qwen1.5b_lora",draws=2000):
    if draws<1 or not test: raise ValueError("Invalid bootstrap size or empty test set")
    n=len(test)
    gold=np.array([r[2] for r in test])
    if not np.isin(gold,range(5)).all(): raise ValueError("Invalid gold label")
    if baseline not in predictions or candidate not in predictions: raise ValueError("Required predictions missing")
    for name,p in predictions.items():
        if len(p)!=n or not np.isin(p,range(5)).all(): raise ValueError("Invalid predictions: "+name)
    a,b=np.array(predictions[baseline]),np.array(predictions[candidate])
    ca,cb=(a==gold),(b==gold)
    lengths=np.array([len(x[0].split()) for x in test])
    tort=np.array([lh.is_tort(x[0]) for x in test])
    slices={"all":np.ones(n,bool),"tort_keyword":tort,"other":~tort,
            "context_1_64_words":lengths<=64,"context_65_128_words":(lengths>64)&(lengths<=128),
            "context_129_plus_words":lengths>128}
    slices.update({"gold_"+c:gold==i for i,c in enumerate(lh.LETTERS)})
    rng=np.random.default_rng(0)
    def stats(mask):
        if not mask.any(): return {"n":0}
        x,y=ca[mask],cb[mask]
        d=y.astype(int)-x.astype(int)
        boots=[]
        for _ in range(draws):
            boots.append(float(d[rng.integers(len(d),size=len(d))].mean()))
        return {"n":len(d),"baseline_accuracy":float(x.mean()),"candidate_accuracy":float(y.mean()),
                "difference":float(d.mean()),"difference_ci95":np.percentile(boots,[2.5,97.5]).tolist(),
                "corrected_baseline_errors":int((~x&y).sum()),"candidate_regressions":int((x&~y).sum()),
                "both_wrong":int((~x&~y).sum()),"both_correct":int((x&y).sum())}
    return {"baseline":baseline,"candidate":candidate,"test_sha256":fingerprint(test),
            "slices":{k:stats(v) for k,v in slices.items()},
            "candidate_confusion":[[int(((gold==i)&(b==j)).sum()) for j in range(5)] for i in range(5)],
            "bootstrap_draws":draws,"seed":0,"scope":"descriptive post-hoc slices; no multiple-testing correction"}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions",type=Path,required=True)
    ap.add_argument("--expected-test-sha256",required=True,help="Fingerprint saved when predictions were generated")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--baseline",default="qwen1.5b_zeroshot")
    ap.add_argument("--candidate",default="qwen1.5b_lora")
    ap.add_argument("--draws",type=int,default=2000)
    a=ap.parse_args()
    from cpu_baselines import load
    data,source=load()
    test=data["test"]
    if fingerprint(test)!=a.expected_test_sha256: raise ValueError("Dataset/order differs from saved test manifest")
    result=audit(test,json.loads(a.predictions.read_text()),a.baseline,a.candidate,a.draws)
    result["dataset_source"]=source
    result["prediction_file_sha256"]=hashlib.sha256(a.predictions.read_bytes()).hexdigest()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
