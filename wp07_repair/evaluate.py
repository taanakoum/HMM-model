"""Audit and summarize the locked source-development warning comparisons."""
import gzip
import json
from itertools import combinations
import numpy as np
import torch
from wp01.acquire import sha, write_json
from wp06.train_real_force import load_dataset
from .guard import verify
from .train import SETTINGS, check_saved
from .warning import OUT

def read(path):
    return json.loads(path.read_bytes())

def independent_cut(rows, head):
    risks = np.concatenate([r[head] for r in rows])
    # Enumerate every possible decision on the calibration sample, including silence.
    best = (0., 0., 1.00000001)
    groups = [(np.asarray(r[head]), np.asarray(r["y"]) <= 300) for r in rows]
    for t in np.unique(risks):
        hit = np.mean([np.mean(p[y] >= t) for p,y in groups])
        fp = np.mean([np.mean(p[~y] >= t) for p,y in groups])
        if fp <= .1 + 1e-12:
            best = max(best, (round(hit,12), -round(fp,12), t))
    return best[2]

def measured(ds, series):
    root = OUT / "features"
    geo = OUT / "geometry"
    mf = read(root/"manifest.json")
    gm = read(geo/"manifest.json")
    assert mf["release"] == gm["release"]
    total = dict(force=0, image=0, report=0, valid_chunks=0)
    known = {k:np.zeros(5,int) for k in ("qf","qi","qt")}
    for u in series:
        p = root / f"{ds}-{u}.npz"
        g = geo / f"{ds}-{u}.jsonl.gz"
        assert mf["files"][p.name] == sha(p) and gm["files"][g.name] == sha(g)
        with np.load(p) as a, gzip.open(g,"rt") as f:
            rows = [json.loads(line) for line in f]
            assert [r["event"] for r in rows] == a["ids"].tolist()
            for i,r in enumerate(rows):
                counts = np.zeros((3,4),int)
                np.add.at(counts,(np.array(r["axis"],int),np.array(r["bin"],int)),1)
                np.testing.assert_array_equal(counts,r["counts"])
                np.testing.assert_array_equal(counts>0,a["masks"][i])
                np.testing.assert_allclose(counts*512/r["rate_hz"],r["coverage_s"])
                iv = np.asarray(r["intervals_s"]).reshape(-1,2)
                np.testing.assert_allclose(iv[:,1]-iv[:,0],512/r["rate_hz"])
                assert np.all(iv[:,1] <= r["last_sample_s"]+1/r["rate_hz"]+1e-8)
                np.testing.assert_allclose(np.array(r["quality"],float),a["qf"][i],equal_nan=True)
                total["valid_chunks"] += int(counts.sum())
            for key in known:
                known[key] += np.isfinite(a[key]).sum(0).astype(int)
            total["force"] += len(rows)
            total["image"] += len(a["images"])
            total["report"] += int(np.isfinite(a["qt"]).any(1).sum())
    return {**total,"known_quality":{k:v.tolist() for k,v in known.items()}}

def score(r, cuts):
    y = np.asarray(r["y"])
    pred = np.asarray(r["mean"])
    lo, hi = np.asarray(r["lo"]),np.asarray(r["hi"])
    assert np.isfinite([pred,lo,hi,r["ctmc"],r["neural"]]).all() and np.all(lo<=hi)
    row = dict(mae=float(abs(y-pred).mean()), interval_score=float((hi-lo+20*(lo-y).clip(0)+20*(y-hi).clip(0)).mean()), coverage=float(((lo<=y)&(y<=hi)).mean()))
    near = y<=300
    for k in cuts:
        p = np.asarray(r[k])
        assert np.all((0<=p)&(p<=1))
        a = p>=cuts[k]
        hits,fp=int(sum(near&a)),int(sum(~near&a))
        row[k] = dict(hits=hits,false=fp,positive=int(sum(near)),negative=int(sum(~near)),recall=float(a[near].mean()),fpr=float(a[~near].mean()),brier=float(np.mean((p-near)**2)),lead=float(y[a&near][0]) if hits else None)
    return row

def paired(x):
    # Resample complete physical tools, keeping both arms together.
    a=np.array(x)
    idx=np.random.default_rng(0).integers(len(a),size=(10000,len(a)))
    return [float(a.mean()),*np.percentile(a[idx].mean(1),[2.5,97.5]).tolist()]

def summarize(rows):
    v=list(rows.values())
    m={k:float(np.mean([r[k] for r in v])) for k in ("mae","interval_score","coverage")}
    for h in ("ctmc","neural"):
        s=[r[h] for r in v]
        d={k:float(np.mean([r[k] for r in s])) for k in ("recall","fpr","brier")}
        d.update({k:sum(r[k] for r in s) for k in ("hits","positive","false","negative")})
        leads=[r["lead"] for r in s if r["lead"] is not None]
        d.update(tools_detected=len(leads),tools_with_false_alert=sum(r["false"]>0 for r in s),median_correct_lead_s=float(np.median(leads)) if leads else None,gate=d["recall"]>=.5 and d["fpr"]<=.1)
        m[h]=d
    return m

def main():
    lock=verify()
    result={}
    for ds in ("nonastreda","matwi"):
        fold,s,tails,labels=load_dataset(ds)
        features=measured(ds,s)
        arms={}
        identity={}
        for arch,ablation,prefix in [(*a,False) for a in SETTINGS["comparisons"]]+[("A2","both",True)]:
            tag=arch+"-"+ablation+("-prefix" if prefix else "")
            rows={}
            for i in range(4):
                p=OUT/"verified-fits"/ds/tag/f"{i}.json"
                check_saved(p,ds,arch,ablation,prefix,s)
                ck=torch.load(p.with_suffix(".pt"),weights_only=True)
                data=read(p)
                groups=[set(data[k]) for k in ("fit","monitor","calibration","query")]
                assert set.union(*groups)==set(s) and all(a.isdisjoint(b) for a,b in combinations(groups,2))
                assert set(data["query"])==set(fold["inner"][i]["validation"])
                assert set(ck["basis"]["fit_scope"])==groups[0]
                assert set(data["curves"])=={"fusion","hmm","expert","joint"} and all(np.isfinite(v).all() and len(v)>0 for v in data["curves"].values())
                from wp05.pilot import suites
                assert set(data["monitors"]["joint"]["views"]) == {name for name, _ in suites(True)}
                for h,t in data["thresholds"].items():
                    alt=independent_cut(list(data["calibration_predictions"].values()),h)
                    # Identical operating points can have different floating-point sums.
                    for r in data["calibration_predictions"].values():
                        np.testing.assert_array_equal(np.array(r[h])>=alt,np.array(r[h])>=t)
                for u,r in data["predictions"].items():
                    assert u not in rows
                    ids=[str(e) for e in s[u].ids if e in labels]
                    assert ids==r["events"] and [labels[e] for e in ids]==r["y"]
                    layout=[data[k] for k in ("fit","monitor","calibration","query")]
                    assert identity.setdefault(u,layout)==layout
                    rows[u]=score(r,data["thresholds"])
            assert set(rows)==set(s)
            arms[tag]=dict(metrics=summarize(rows),tools=rows)
        diffs={}
        for tag in arms:
            ref="A2-off" if tag.startswith("A2-") and not tag.endswith("-prefix") else "A2-both"
            if ref==tag: continue
            diffs[tag+" minus "+ref]={k:paired([arms[tag]["tools"][u][k]-arms[ref]["tools"][u][k] for u in sorted(s)]) for k in ("mae","interval_score")}
        result[ds]=dict(features=features,arms=arms,paired_tool_differences=diffs)
        print(ds,features,flush=True)
    write_json(OUT/"comparison.json",dict(execution_lock=lock,scope="strict held source-development tools",target_exposed=False,operational_use=False,outer_unlocked=False,datasets=result))

if __name__=="__main__":
    main()
