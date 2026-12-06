"""Prospective test of trajectory protection for the remaining mixed-image failure."""
import json,sys
import pandas as pd
from reproduction.refine.finish import ROOT,waitfile,waitall,launch
from reproduction.refine.metrics import METRICS,UNITS,score_table
def gen(mod,model,split,methods,gpus):
    prefix=[model] if mod=="anchor" else []
    waitall([launch(mod,[*prefix,split,*methods,"--worker",i,"--workers",len(gpus)],gpu,"repair_"+model+split+mod+str(gpu)) for i,gpu in enumerate(gpus)])
def sc(model,split,methods):
    return launch("metrics",[split,*methods,"--model",model,"--suffix","repair_scores"],5,"repair_score_"+model+split)
def main():
    c=["fusion_anchor_light","fusion_anchor","fusion_anchor_strong"];ref=["base","map_adaptive"]
    waitall([sc("sd","pilot",ref+["fusion",*c])])
    d=score_table(pd.read_csv(ROOT/"pilot/repair_scores/scores.tsv",sep="\t"))
    z=(d.loc[c,METRICS]-d.loc["map_adaptive",METRICS])/UNITS
    ranks=pd.DataFrame(dict(worst=z.max(1),mean=z.mean(1))).sort_values(["worst","mean"])
    win=ranks.index[0]
    (ROOT/"repair_selection.json").write_text(json.dumps(dict(winner=win,ranks=ranks.to_dict(),origin="follow-up to mixed Mickey failure on original confirmation; fresh split not seen"),indent=2))
    waitfile(ROOT/"matched_finished.json")
    for model in ("sd","flux"):
        p=sc(model,"confirm",ref+[win])
        gen("anchor",model,"confirm",[win],[4,5,6]);waitall([p])
    p=sc("sd","fresh",ref+["fusion",win])
    gen("trial","sd","fresh",ref+["fusion"],[4,5,6])
    gen("anchor","sd","fresh",[win],[4,5,6]);waitall([p])
    fresh=score_table(pd.read_csv(ROOT/"fresh/repair_scores/scores.tsv",sep="\t"))
    six=bool(((fresh.loc[win,METRICS]-fresh.loc["map_adaptive",METRICS])<0).all())
    if six:
        p=sc("flux","fresh",ref+["fusion",win])
        gen("flux","flux","fresh",ref+["fusion"],[4,5,6])
        gen("anchor","flux","fresh",[win],[4,5,6]);waitall([p])
    (ROOT/"repair_finished.json").write_text(json.dumps(dict(winner=win,fresh_sd_six=six)))
if __name__=="__main__":main()
