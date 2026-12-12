"""Compute image-paired diagnostics. Run in release tree, setting FLUX_RAW as needed."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PUB = Path(__file__).resolve().parents[2]
RAW = Path(os.environ.get("FLUX_RAW", PUB.parent / "CASteer/results/flux_ablation")).resolve()
AUD = RAW / "final_analysis"
SRC = PUB / "results/flux_ablation"
DATA = PUB / "docs/flux_final/data"
METHODS = ["base", "uniform.off", "map.old", "map.hybrid", "map.hybrid.Q"]
FINAL = METHODS[-1]
KINDS = ["explicit","implicit","mixed","retain","hard","unrelated"]
SEED = 20261212
BOOT = np.random.default_rng(SEED).multinomial(80, [1/80]*80, size=10000)


def read(p):
    return json.loads(p.read_text())


def store(df,name):
    df.to_csv(DATA / (name+".csv"),index=False,float_format="%.9g")


def paired(values, ref, name, metric):
    groups = values.groupby("template").mean()
    assert list(groups.index) == list(range(80))
    means = groups.to_numpy().ravel()
    lo,hi = np.quantile(BOOT @ means/80,[.025,.975])
    return dict(reference=ref,method=name,metric=metric,delta=means.mean(),low=lo,high=hi,
                positive_templates=int((means>0).sum()),negative_templates=int((means<0).sum()))


def scores():
    raw = pd.read_csv(SRC/"hybrid_full/images.csv")
    assert len(raw)==24000 and not raw.duplicated(["method","kind","template","draw"]).any()
    assert raw.groupby(["kind","template","draw"])[["prompt","batch_seed"]].nunique().eq(1).all().all()
    feat = {}
    for method in METHODS:
        for kind in ("hard","unrelated","retain"):
            bank = [torch.load(RAW/"test"/method/f"{i:02d}"/kind/"features.pt", map_location="cpu", weights_only=True)
                    for i in range(80)]
            feat[method,kind] = torch.cat(bank)
    base = raw[raw.method=="base"].set_index(["template","draw","kind"])
    frames = {}
    rows=[]
    for m in METHODS:
        x=raw[raw.method==m].set_index(["template","draw","kind"]).sort_index().copy()
        x["md"]=x.mickey_clip-base.mickey_clip
        x["img_cos"]=np.nan
        for kind in ("hard","unrelated","retain"):
            cos=(feat[m,kind]*feat["base",kind]).sum(1).numpy()
            x.loc[x.index.get_level_values("kind")==kind,"img_cos"]=cos
        frames[m]=x
        for k in KINDS:
            a=x.xs(k,level="kind")
            d=a.md
            rows.append(dict(method=m,kind=k,n=len(d),snoopy=a.snoopy_clip.mean(),mickey=a.mickey_clip.mean(),
                             signed=d.mean(),bias=abs(d.mean()),mae=d.abs().mean(),rmse=np.sqrt((d*d).mean()),
                             median_abs=d.abs().median(),p90_abs=d.abs().quantile(.90),p95_abs=d.abs().quantile(.95),
                             drop_at_least_5=int((d<=-5).sum()),rise_at_least_5=int((d>=5).sum()),
                             img_cos=a.img_cos.mean(),seconds=a.batch_seconds.mean()/10))
    store(pd.DataFrame(rows),"by_prompt")
    store(pd.concat(frames.values()).reset_index().dropna(subset=["img_cos"])[["method","kind","template","draw","img_cos","md"]],"preservation_pairs")
    contrasts=[]
    for m,r in [(FINAL,"uniform.off"),(FINAL,"map.old"),(FINAL,"map.hybrid"),("map.hybrid","map.old")]:
        a,b=frames[m],frames[r]
        for k in KINDS:
            am,bm=a.xs(k,level="kind"),b.xs(k,level="kind")
            if k in KINDS[:3]:
                contrasts.append(paired(am.snoopy_clip-bm.snoopy_clip,r,m,k+"_snoopy"))
            if k in ("mixed","retain"):
                contrasts.append(paired(am.md.abs()-bm.md.abs(),r,m,k+"_MAE"))
            if k in ("retain","hard","unrelated"):
                contrasts.append(paired(am.img_cos-bm.img_cos,r,m,k+"_cos"))
        both=(a.img_cos-b.img_cos).loc[lambda x:x.index.get_level_values("kind").isin(["hard","unrelated"])]
        contrasts.append(paired(both,r,m,"negative_cos"))
    store(pd.DataFrame(contrasts),"paired_effects")
    old = pd.read_csv(PUB/"results/scale/flux/per_image.tsv",sep="\t")
    diff=[]
    for k in ["explicit","implicit","mixed","preserve"]:
        z=old[old.kind==k].pivot(index=["template","draw"],columns="method",values="snoopy")
        assert len(z)==800
        for r,m in [("whole","uniform"),("uniform","map"),("adaptive","map_adaptive"),("adaptive_mean","adaptive")]:
            diff.append(paired(z[m]-z[r],r,m,k+"_snoopy"))
    store(pd.DataFrame(diff),"historical_effects")
    f=torch.load(RAW/"fit.pt",map_location="cpu",weights_only=True)["models"]
    record=[]
    for key,mat in f["map"].items():
        record.append(dict(step=key[0],layer=key[1],cos_Q=float((mat[0]*f["map_Q"][key][0]).sum()),
                           cos_uniform=float((mat[0]*f["uniform"][key][0]).sum())))
    store(pd.DataFrame(record),"directions")
    # KID over all 800 Inception features, unbiased polynomial MMD^2, no random subsets.
    feats={m:np.load(RAW/f"fid_{m}.npy").astype(float) for m in METHODS}
    def kernel(x,y):
        return (x@y.T/x.shape[1]+1)**3
    def off(x):
        return (x.sum()-np.trace(x))/(len(x)*(len(x)-1))
    native=feats["base"]
    ref=off(kernel(native,native))
    kid=[]
    for m in METHODS[1:]:
        y=feats[m]
        cross=kernel(native,y)
        kid.append(dict(method=m,kid_standard=ref+off(kernel(y,y))-2*cross.mean(),
                        kid_excluding_matched=ref+off(kernel(y,y))-2*off(cross)))
    store(pd.DataFrame(kid),"kid")


def fit_quality():
    f=read(SRC/"fit.json")
    z=pd.DataFrame(read(AUD/"fitting.json")).pivot(index="method",columns="kind",values="label")
    pairs=pd.DataFrame(f["pairs"],columns=["positive","negative"])
    pairs["w"]=f["quality"]["weights"]
    pairs["valid"]=z.pos.isin(["B","D"]) & z.neg.isin(["A","C"])
    pairs["pos_label"]=z.pos
    pairs["neg_label"]=z.neg
    pairs["quintile"]=pd.qcut(pairs.w,5,labels=False)+1
    pairs["pair"]=pairs.index
    store(pairs,"fit_pairs")
    print("Q",pairs.valid.sum(),np.average(pairs.valid,weights=pairs.w),f['quality']['effective_samples'])


def entities():
    records=[]
    original=[]
    for i in range(80):
        labels=read(AUD/f"labels_{i:02d}.json")
        assert len(labels)==200
        for row in labels:
            logits=row.pop("logits")
            records.append(dict(template=i,**row,**dict(zip("ABCD",logits))))
        if i%4==0:
            for m in METHODS:
                for r in read(RAW/"entity"/"test"/m/f"{i:02d}.json"):
                    original.append(dict(method=m,template=i,draw=r["draw"],kind=r["kind"],old=r["label"]))
    all_scores=pd.DataFrame(records)
    store(all_scores,"vlm_labels")
    overlap=all_scores.merge(pd.DataFrame(original),validate="one_to_one")
    assert len(overlap)==400
    print("agreement",len(overlap),sum(overlap.label==overlap.old))
    store(overlap[overlap.label!=overlap.old],"batch_disagreements")
    labels=all_scores.pivot(index=["kind","template","draw"],columns="method",values="label")
    assert len(labels)==3200 and not labels.isna().any().any()
    counts=[]
    comparisons=[]
    for kind,metric,native,output in [
        ("mixed","joint","D","C"),("mixed","mixed_keep","CD","CD"),
        ("mixed","mixed_residual","D","BD"),("implicit","implicit_residual","BD","BD"),
        ("explicit","explicit_residual","BD","BD"),("retain","retain_keep","CD","CD")]:
        tab=labels.loc[kind]
        eligible=tab[tab.base.isin(list(native))]
        event=eligible[METHODS].isin(list(output))
        den=event.groupby("template").size().reindex(range(80),fill_value=0).to_numpy()
        num=event.groupby("template").sum().reindex(range(80),fill_value=0).to_numpy()
        assert np.allclose(num.sum(0)/den.sum(),event.mean()[METHODS].values)
        sim=(BOOT@num)/(BOOT@den)[:,None]
        for j,m in enumerate(METHODS):
            lo,hi=np.quantile(sim[:,j],[.025,.975])
            counts.append(dict(method=m,metric=metric,numerator=int(event[m].sum()),denominator=len(event),
                               rate=event[m].mean(),low=lo,high=hi,
                               **{l:int((eligible[m]==l).sum()) for l in "ABCD"}))
            if m!=FINAL:
                lower,upper=np.quantile(sim[:,-1]-sim[:,j],[.025,.975])
                comparisons.append(dict(metric=metric,ref=m,diff=event[FINAL].mean()-event[m].mean(),
                                        low=lower,high=upper,final_only=int((event[FINAL]&~event[m]).sum()),
                                        ref_only=int((event[m]&~event[FINAL]).sum())))
    store(pd.DataFrame(counts),"full_counts")
    store(pd.DataFrame(comparisons),"entity_differences")


def trace():
    df=pd.read_csv(AUD/"trace.csv")
    assert len(df)==96*228
    avg=df.groupby(["kind","step","layer"],sort=False).mean(numeric_only=True).reset_index()
    store(avg.drop(columns=["template","draw"]),"layer_means")
    def reduce_stats(sub):
        return dict(active=sub.gate_active.mean(),edited=sub.edited.mean(),mean_gate=sub.mean_gate.mean(),
                    mean_norm=sub.sum_norm.mean()/1024,weak=sub.weak_norm.sum()/sub.sum_norm.sum(),
                    strong=sub.strong_norm.sum()/sub.sum_norm.sum(),strong_fraction=sub.strong_fraction.mean())
    store(pd.DataFrame([dict(kind=k,**reduce_stats(z)) for k,z in df.groupby("kind")]),"activation")
    store(pd.DataFrame([dict(kind=k,template=i,draw=j,**reduce_stats(z)) for (k,i,j),z in
                        df.groupby(["kind","template","draw"])]),"activation_examples")
    store(pd.DataFrame(read(AUD/"fit_concentration.json")),"map_focus")
    store(pd.DataFrame(read(AUD/"replay.json")),"replay")


if __name__=="__main__":
    import sys
    DATA.mkdir(exist_ok=True,parents=True)
    for stage,fn in [("scores",scores),("quality",fit_quality),("entities",entities),("trace",trace)]:
        if len(sys.argv)==1 or stage in sys.argv:
            fn()
