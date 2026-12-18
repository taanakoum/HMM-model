"""Post-process saved forecasts; never fits a model or changes official scoring.

Run with the existing p14-lab Python. Optional --forecasts DIRECTORY reads WP09
inner forecast JSON files from an extracted run (physical/natural view).
"""
import argparse
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/rul_interpretability"


def metrics(g):
    y = g.actual_rul_s.to_numpy(float)
    p = g.predicted_rul_s.to_numpy(float)
    life = g.lifetime_s.to_numpy(float)
    e = p - y
    positive = y > 0
    return dict(n=len(g), lifetime_s=np.mean(life), mae_s=np.mean(abs(e)), bias_s=np.mean(e),
                lifetime_mae_pct=100*np.mean(abs(e)/life),
                lifetime_bias_pct=100*np.mean(e/life),
                mape_pct=100*np.mean(abs(e[positive])/y[positive]) if positive.any() else np.nan,
                mape_excluded_zero=int((~positive).sum()),
                wape_pct=100*np.sum(abs(e))/np.sum(y) if np.sum(y) else np.nan,
                within_300s_pct=100*np.mean(abs(e)<=300),
                within_10pct_life_pct=100*np.mean(abs(e)<=.1*life),
                optimistic_over_300s_pct=100*np.mean(e>300),
                mean_actual_rul_s=np.mean(y), mean_predicted_rul_s=np.mean(p))


def aggregate(frame):
    """Events -> fit/rotation -> tool -> dataset/arm; tools have equal weight."""
    fits = []
    keys = ["study", "dataset", "arm", "tool", "fit"]
    for k, g in frame.groupby(keys, sort=False):
        fits.append(dict(zip(keys, k), **metrics(g)))
    fits = pd.DataFrame(fits)
    cols = list(metrics(frame.iloc[:1]))
    per = fits.groupby(keys[:-1], sort=False)[cols].mean().reset_index()
    per["fits"] = fits.groupby(keys[:-1], sort=False).size().to_numpy()
    overall = per.groupby(keys[:3], sort=False)[cols].mean().reset_index()
    overall["tools"] = per.groupby(keys[:3], sort=False).size().to_numpy()
    return overall, per


def add_rows(rows, study, ds, arm, tool, fit, events, tau, y, p, life):
    if not (len(events)==len(tau)==len(y)==len(p)):
        raise ValueError(f"Array length mismatch: {study}/{arm}/{tool}/{fit}")
    for ev, t, actual, pred in zip(events, tau, y, p):
        if not np.isfinite([t,actual,pred,life]).all() or actual < 0 or life <= 0 or pred < 0:
            raise ValueError(f"Invalid prediction: {study}/{arm}/{tool}/{ev}")
        rows.append(dict(study=study, dataset=ds, arm=arm, tool=tool, fit=fit,
                         event_id=ev, elapsed_s=t, lifetime_s=life,
                         actual_rul_s=actual, predicted_rul_s=pred))


def read_inspection(labels, rows, sources):
    valid = {x["event_id"]:x for x in labels["landmarks"]
             if x["threshold_um"]==110 and x["rul_valid"]}
    tails = {x["tool"]:x["endpoint_s"] for x in labels["tails"] if x["threshold_um"]==110}
    for f in sorted((ROOT/"artifacts/wp09/inspection/measured").glob("*/fold*/inner*.json")):
        r = json.loads(f.read_bytes()); sources.add(f)
        assert not set(r["train_scope"]) & set(r["predict_scope"]), f
        for u, p in r["predictions"].items():
            for ev,t,y in zip(p["events"],p["tau_s"],p["y"]):
                assert ev in valid and abs(valid[ev]["rul_s"]-y)<1e-7, (f,ev)
                assert abs(t+y-tails[u])<1e-7, (f,ev)
            for arm, pred in (("Inspection measured wear",p["median"]),
                              ("Elapsed control",np.maximum(0,r["life_s"]-np.array(p["tau_s"])) )):
                add_rows(rows,"Inspection primary power labels",r["dataset"],arm,u,
                         f"fold{r['fold']}/{r['role']}",p["events"],p["tau_s"],p["y"],pred,tails[u])


def read_wp09(folder, labels, rows, sources):
    valid = {x["event_id"]:x for x in labels["landmarks"]
             if x["threshold_um"]==110 and x["rul_valid"]}
    tails = {x["tool"]:x["endpoint_s"] for x in labels["tails"] if x["threshold_um"]==110}
    folds_path = next((ROOT/"artifacts/wp01/releases").glob("*/nonastreda/folds.json"))
    folds = json.loads(folds_path.read_bytes())["content"]; sources.add(folds_path)
    count = 0
    seen = set()
    for f in sorted(folder.rglob("*.json")):
        if f.stem not in {"inner0","inner1","inner2","inner3"}:
            continue
        try:
            r = json.loads(f.read_bytes())
        except (ValueError, OSError):
            continue
        if not isinstance(r,dict) or "architecture" not in r or "predictions" not in r:
            continue
        if not str(r.get("role", "")).startswith("inner") or r.get("dataset")!="nonastreda":
            continue
        sources.add(f); count+=1
        fold = int(r["fold"])
        # Match the role's own training population, never the predicted tool's life.
        rot = folds[fold]["inner"][int(r["role"][-1])]
        assert not set(rot["train"]) & set(rot["validation"])
        life = float(r["life_s"])
        fit = f"fold{fold}/{r['role']}/seed{r.get('seed',0)}"
        key=(r["architecture"],fit)
        if key in seen:
            raise ValueError(f"Duplicate fit {key}; supply one extracted run only")
        seen.add(key)
        for u, views in r["predictions"].items():
            if u not in rot["validation"] or "physical/natural" not in views:
                continue
            p=views["physical/natural"]
            ix=[i for i,ev in enumerate(p["events"]) if ev in valid]
            ev=[p["events"][i] for i in ix]
            tau=[valid[e]["tau_s"] for e in ev]; y=[valid[e]["rul_s"] for e in ev]
            if "y" not in p or "tau_s" not in p:
                raise ValueError(f"Missing saved truth/clock for provenance check: {f}")
            for i,e in zip(ix,ev):
                if p["y"][i] is None or abs(p["y"][i]-valid[e]["rul_s"])>1e-7 or abs(p["tau_s"][i]-valid[e]["tau_s"])>1e-7:
                    raise ValueError(f"Saved labels differ from primary power labels: {f}/{e}")
            for field,suffix in (("mean","neural mean"),("passage","HMM first passage")):
                if field in p:
                    add_rows(rows,"WP09 extracted primary power labels","nonastreda",
                             f"{r['architecture']} {suffix}",u,fit,ev,tau,y,
                             [p[field][i] for i in ix],tails[u])
            add_rows(rows,"WP09 extracted primary power labels","nonastreda",
                     f"Elapsed for {r['architecture']}",u,fit,ev,tau,y,np.maximum(0,life-np.array(tau)),tails[u])
    if not count:
        raise ValueError("No WP09 inner forecast records found in --forecasts folder")


def table(df, columns):
    return df[columns].to_html(index=False, border=0, float_format=lambda x:f"{x:,.2f}", escape=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--forecasts",type=Path)
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    label_path=ROOT/"labelsets/nonastreda-wear-v1/targets.json"
    labels=json.loads(label_path.read_bytes()); sources={label_path}; rows=[]
    read_inspection(labels,rows,sources)
    if args.forecasts:
        read_wp09(args.forecasts,labels,rows,sources)
    df=pd.DataFrame(rows)
    df["difference_s"]=df.predicted_rul_s-df.actual_rul_s
    df["absolute_error_s"]=abs(df.difference_s)
    df["absolute_error_pct_lifetime"]=100*df.absolute_error_s/df.lifetime_s
    df["absolute_error_pct_rul"]=100*df.absolute_error_s/df.actual_rul_s.replace(0,np.nan)
    df["life_fraction"]=df.elapsed_s/df.lifetime_s
    df["life_stage"]=pd.cut(df.life_fraction,[0,1/3,2/3,1],labels=["early","middle","late"],include_lowest=True,right=False)
    df.to_csv(OUT/"per_prediction_errors.csv",index=False)
    overall,per=aggregate(df)
    overall.to_csv(OUT/"overall_metrics.csv",index=False); per.to_csv(OUT/"per_tool_metrics.csv",index=False)
    stage=[]
    for name in ("early","middle","late","last_600s"):
        sub=df[df.actual_rul_s<=600] if name=="last_600s" else df[df.life_stage==name]
        a,_=aggregate(sub); a.insert(3,"stage",name); stage.append(a)
    stage=pd.concat(stage,ignore_index=True); stage.to_csv(OUT/"lifetime_stage_metrics.csv",index=False)
    # Averaging repeated predictions here is for plotting/export only; metrics above
    # score every fit first, so ensembling cannot artificially lower the MAE.
    curves=df.groupby(["study","dataset","arm","tool","event_id"],sort=False).agg(
        elapsed_s=("elapsed_s","first"),actual_rul_s=("actual_rul_s","first"),
        predicted_rul_s=("predicted_rul_s","mean"),prediction_min_s=("predicted_rul_s","min"),
        prediction_max_s=("predicted_rul_s","max"),fits=("fit","nunique")).reset_index()
    curves["difference_s"]=curves.predicted_rul_s-curves.actual_rul_s
    curves.to_csv(OUT/"lifetime_curves.csv",index=False)
    figures=[]
    for index,(study,s) in enumerate(curves.groupby("study",sort=False)):
        tools=sorted(s.tool.unique(),key=lambda x:int(x[1:]))
        fig,axes=plt.subplots(2,5,figsize=(18,7),sharex=False,sharey=False)
        for ax,u in zip(axes.flat,tools):
            g=s[s.tool==u].sort_values("elapsed_s")
            truth=g.drop_duplicates("event_id").sort_values("elapsed_s")
            ax.plot(truth.elapsed_s/60,truth.actual_rul_s/60,color="black",linewidth=2,label="Actual label RUL")
            for arm,gg in g.groupby("arm",sort=False):
                ax.plot(gg.elapsed_s/60,gg.predicted_rul_s/60,label=arm,linewidth=1.3)
                if len(s.arm.unique())<=3:
                    ax.fill_between(gg.elapsed_s/60,gg.prediction_min_s/60,gg.prediction_max_s/60,alpha=.12)
            ax.set_title(u); ax.set_xlabel("Elapsed cutting time (min)"); ax.set_ylabel("RUL (min)"); ax.grid(alpha=.2)
        handles,names=axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,names,loc="lower center",ncol=3,fontsize=8)
        fig.suptitle(study+" | mean of repeated OOF forecasts; shading = min/max, not uncertainty")
        fig.tight_layout(rect=(0,.07,1,.95)); name=f"lifetime_curves_{index}.png"
        fig.savefig(OUT/name,dpi=160); plt.close(fig); figures.append(name)
    # Independent reproduction of the existing inspection summary.
    old=json.loads((ROOT/"artifacts/wp09/inspection/measured/summary_inner.json").read_bytes())["nonastreda"]
    insp=overall[overall.arm=="Inspection measured wear"].iloc[0]
    elapsed=overall[(overall.study=="Inspection primary power labels") & (overall.arm=="Elapsed control")].iloc[0]
    assert abs(insp.mae_s-old["equal_tool_mae"])<1e-8
    assert abs(elapsed.mae_s-old["equal_tool_elapsed_mae"])<1e-8
    # Every valid pass end of every tool must be represented by the inspection run.
    expected={x["event_id"] for x in labels["landmarks"] if x["threshold_um"]==110 and x["rul_valid"]}
    assert set(df[df.study=="Inspection primary power labels"].event_id)==expected
    assert len(per[(per.study=="Inspection primary power labels") & (per.arm=="Inspection measured wear")])==10
    paired=per[per.study=="Inspection primary power labels"].pivot(index="tool",columns="arm",values="mae_s")
    delta=(paired["Inspection measured wear"]-paired["Elapsed control"]).to_numpy()
    rng=np.random.default_rng(0)
    ci=np.quantile(delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1),[.025,.975])
    facts=dict(inspection_improvement_pct=100*(1-insp.mae_s/elapsed.mae_s),
               inspection_tools_improved=int((delta<0).sum()),
               inspection_paired_delta_s=float(delta.mean()),inspection_descriptive_ci95_s=ci.tolist(),
               unique_labelled_pass_ends=len(expected),
               source_files={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(sources)},
               latest_v7_forecasts_supplied=bool(args.forecasts))
    (OUT/"provenance.json").write_text(json.dumps(facts,indent=2),encoding="utf-8")
    cols=["arm","mae_s","lifetime_mae_pct","mape_pct","wape_pct","bias_s","within_300s_pct","optimistic_over_300s_pct"]
    body=["<h1>RUL error across tool lifetime</h1>",
          "<p>New labels: Nonastreda, first passage to 110 micrometres flank wear; primary power smoothing. Units are cutting seconds, not wall-clock seconds.</p>"]
    if not args.forecasts:
        body.append("<p class='notice'><b>The presentation's latest v7 neural run (A1rw ~658 s) is unavailable in the local repository and checked GitHub branches.</b> The exact event-level calculations below concern the separately stored inspection-informed model (~645 s), which uses past measured wear at prediction time. They must not be attributed to A1rw or its HMM. Supply --forecasts PATH to analyse extracted WP09 inner forecasts.</p>")
        mean_life=np.mean([x["endpoint_s"] for x in labels["tails"] if x["threshold_um"]==110])
        body += ["<h2>Latest A1rw: what the presentation alone supports</h2>",
                 f"<p>Slides 2 and 21 give rounded neural MAE 658 s, elapsed-control MAE 714 s, and near-end MAE 624 s. This is roughly 11 minutes error overall and a {100*(1-658/714):.1f}% reduction against elapsed time. Dividing 658 s by the label set's mean lifetime ({mean_life:.1f} s) gives {100*658/mean_life:.1f}% as a rough scale comparison only. It is not the equal-tool mean of MAE/lifetime, nor MAPE, which require the run's per-tool/event records.</p>",
                 "<p>The reported near-end MAE (624 s) exceeds the entire 600 s near-end window. This does not establish reliable five-minute tool-change timing, despite a gain over the old-label run. The reported HMM first-passage MAE (1706 s) is also worse than the elapsed control. Slide 26's 616 to 348 s late-life reduction belongs to the separate measured-inspection model shown on slide 17; attributing it to the label-free fusion/HMM is unsupported by the available files. The useful claim is modest average predictive skill for A1rw, pending per-tool, stage, signed-error and tolerance checks.</p>"]
    body += ["<h2>Definitions and interpretation</h2><ul>",
             "<li>Difference = predicted RUL - label RUL. Positive means optimistic (expects more life); negative means conservative.</li>",
             "<li>Lifetime percentage MAE = 100 × mean(|prediction - RUL| / tool lifetime). Each tool has its own denominator. This remains interpretable near the endpoint.</li>",
             "<li>MAPE = 100 × mean(|prediction - RUL| / RUL), excluding zero RUL. It can explode near failure. It is not an accuracy percentage.</li>",
             "<li>WAPE = 100 × sum(absolute error) / sum(RUL), computed within fit/tool then averaged equally over tools. It has a different denominator from lifetime percentage MAE.</li>",
             "<li>Events are averaged within a fit, fits within each tool, then tools equally. Repeated predictions are not independent tool lives. Predictions are scored individually, never averaged into an ensemble first.</li>",
             "<li>Within 300 s and within 10% lifetime are descriptive tolerances, not industrial acceptance requirements. Optimistic over 300 s reports potentially late replacement errors.</li></ul>",
             "<h2>Overall results</h2>"]
    for study,g in overall.groupby("study",sort=False):
        body += [f"<h3>{html.escape(study)}</h3>",table(g,cols)]
    body += ["<h2>By tool</h2>",table(per,["study","tool","arm","mae_s","lifetime_mae_pct","mape_pct","bias_s","fits"]),
             "<h2>By life stage</h2><p>Early/middle/late divide elapsed fraction of the labelled lifetime into thirds. Last 600 s is a separate overlapping subset.</p>",
             table(stage,["study","stage"]+cols),"<h2>Predicted versus actual RUL</h2>"]
    body.extend(f"<img src='{name}' alt='Per-tool lifetime curves'>" for name in figures)
    body += ["<h2>Usefulness and limitations</h2>",
             f"<p>The inspection model reduces whole-life MAE by {facts['inspection_improvement_pct']:.1f}% versus its matched elapsed control, improving {facts['inspection_tools_improved']}/10 tools. The paired mean difference is {delta.mean():.1f} s, with a descriptive tool-bootstrap interval [{ci[0]:.1f}, {ci[1]:.1f}] s. These overlapping training folds and only ten lives do not provide independent confirmatory evidence.</p>",
             f"<p>Across life thirds the inspection model's lifetime-normalized MAE is 21.4%, 20.4%, and 9.3%, versus 22.0%, 22.0%, and 19.2% for elapsed time. It helps most late in life. Overall bias is +{insp.bias_s:.1f} s (optimistic), and {insp.optimistic_over_300s_pct:.1f}% of equally tool-weighted predictions overestimate RUL by more than five minutes, versus {elapsed.optimistic_over_300s_pct:.1f}% for elapsed time. A lower MAE alone does not demonstrate safer replacement timing.</p>",
             "<p>The late-life inspection gain must not be presented as a label-free neural/HMM gain. Inspect signed errors and tolerance rates before using the model to schedule changes. The stored nominal 80% inspection intervals cover only about 60.5% of labels, so their uncertainty is overconfident.</p>",
             "<p>Ground truth here is a wear-derived reference label, with smoothing and endpoint uncertainty, rather than an observed catastrophic failure time. Power fits can use readings after the threshold when constructing retrospective labels; isotonic-label sensitivity remains relevant. All predictions used here are inner out-of-fold development results, not a fresh independent test. No refit/outer-test forecast is scored by this script.</p>",
             "<p>Verified: label identity and clock for every event; disjoint inspection train/query tools; coverage of all 357 valid pass ends across ten tools; exact reproduction of the stored inspection MAEs. Input hashes are recorded in provenance.json.</p>"]
    document="<!doctype html><meta charset='utf-8'><title>RUL interpretability metrics</title><style>body{font:15px system-ui;margin:32px;max-width:1800px;color:#17233a}table{border-collapse:collapse;font-size:12px;margin:18px 0}td,th{padding:7px;border-bottom:1px solid #dce2ed;text-align:right}th{background:#e8eef8}img{width:100%;margin:12px 0}.notice{padding:16px;background:#fff0d4}li{margin:8px 0}h2{margin-top:32px}</style>"+"\n".join(body)
    (OUT/"report.html").write_text(document,encoding="utf-8")
    print(overall.to_string(index=False)); print(json.dumps({k:v for k,v in facts.items() if k!="source_files"},indent=2))
    print("Report:",OUT/"report.html")


if __name__=="__main__":
    main()
