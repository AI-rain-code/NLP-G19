"""Recompute the locked core metrics from anonymous NB10 predictions."""
from collections import defaultdict
from pathlib import Path
from statistics import mean,stdev
import csv, math

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"
LABELS = ("Positive","Negative","Neutral","Mixed")
SYSTEMS = [
 ("TFIDF_combined","R","fixed","TF--IDF + LR, raw"),
 ("TFIDF_combined","Nc","fixed","TF--IDF + LR, normalized"),
 ("XLMR","R","three_seed_or_demo","XLM-R, raw"),
 ("XLMR","Nc","three_seed_or_demo","XLM-R, normalized"),
 ("Qwen","R","zero_shot","Qwen, zero-shot raw"),
 ("Qwen","R","three_seed_or_demo","Qwen, raw"),
 ("Qwen","Nc","three_seed_or_demo","Qwen, normalized"),
 ("Qwen","RAIS","three_seed_or_demo","Qwen, RAIS"),
 ("Qwen","confidence2","three_seed_or_demo","Qwen, two calls"),
]

def read(name):
    with (DATA/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def metrics(matrix):
    """Invalid predictions count toward support and false negatives."""
    expected={(a,b) for a in LABELS for b in LABELS+("INVALID",)}
    if set(matrix)!=expected or any(v<0 for v in matrix.values()):
        raise ValueError("Incomplete matrix or negative count")
    f1=[]
    for label in LABELS:
        true=sum(n for (g,p),n in matrix.items() if g==label)
        predicted=sum(n for (g,p),n in matrix.items() if p==label)
        f1.append(2*matrix[label,label]/(true+predicted) if true+predicted else 0)
    return mean(f1),sum(matrix[c,c] for c in LABELS)/sum(matrix.values())

def compute():
    matrices=defaultdict(dict)
    for r in read("NB10_04_TEST_CONFUSION.csv"):
        if r['cohort']!='core1500':continue
        matrix=matrices[r['method'],r['view'],r['seed']]
        cell=r['gold'],r['predicted']
        if cell in matrix:raise ValueError("Duplicate cell")
        matrix[cell]=int(r['count'])
    predictions=read("core_predictions.csv")
    if len(predictions)!=1500:
        raise ValueError("Expected 1,500 prediction rows")
    reference={(r['method'],r['view'],r['configuration_family']):r
               for r in read("NB10_06_SEED_MEAN_SD.csv") if r['cohort']=='core1500'}
    for m,v,f,display in SYSTEMS:
        seeds={'fixed':['fixed'],'zero_shot':['zero']}.get(f,['42','123','2026'])
        runs=[]
        for seed in seeds:
            key=m,v,seed
            matrix={(g,p):0 for g in LABELS for p in LABELS+("INVALID",)}
            for case in predictions:
                matrix[case["gold"],case["/".join(key)]] += 1
            if matrix != matrices[key]:
                raise ValueError(f"Confusion matrix mismatch for {key}")
            runs.append(matrix)
        if any(sum(x.values())!=1500 for x in runs):raise ValueError("Incorrect cohort size")
        vals=[]
        for col in zip(*(metrics(x) for x in runs)):
            vals.extend([mean(col),stdev(col) if len(col)>1 else None])
        ref=reference[m,v,f]
        for k,a in zip(('macro_f1_mean','macro_f1_sd','accuracy_mean','accuracy_sd'),vals):
            if (a is None and ref[k]) or (a is not None and not math.isclose(a,float(ref[k]),rel_tol=0,abs_tol=1e-12)):
                raise ValueError(f"Archive mismatch: {m} {v} {k}")
        yield display,len(runs),*vals

def format_score(value,sd):
    return f'{value:.4f}'+(r' $\pm$ '+f'{sd:.4f}' if sd is not None else '')

def main():
    out=ROOT/'results'
    out.mkdir(exist_ok=True)
    rows=list(compute())
    with (out/'main.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['method','runs','macro_f1_mean','macro_f1_sd','accuracy_mean','accuracy_sd'])
        w.writerows(rows)
    with (out/'main_rows.tex').open('w',encoding='utf-8') as f:
        for name,n,m,s,a,b in rows:
            line=' & '.join([name,str(n),format_score(m,s),format_score(a,b)])
            print(line)
            print(line+r' \\',file=f)
    print("All 9 rows agree with the archived NB10 metrics within 1e-12.")
if __name__=='__main__':main()
