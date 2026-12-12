"""Export counterbalanced timings and complementary category-level judgments."""
import pandas as pd
import numpy as np
from reproduction.flux_analysis.summarize import BOOT, AUD, DATA, METHODS, FINAL, read, store


def timing():
    z=pd.DataFrame(read(AUD/"timing.json"))
    assert len(z)==96 and z.uuid.nunique()==1
    assert z.groupby(["method","kind","order"]).size().eq(1).all()
    z["route"]=np.where(z.kind.isin(["explicit","mixed"]),"named","unnamed")
    store(z.drop(columns="uuid"),"timing")
    print(z.groupby(["method","route"]).seconds.mean())
    print(z.groupby("method").seconds.mean())


def dogs():
    rows=[]
    for i in range(80):
        result=read(AUD/f"dogs_{i:02d}.json")
        assert len(result)==100
        for r in result:
            no,yes=r.pop("logits")
            rows.append(dict(template=i,**r,no=no,yes=yes))
    labels=pd.DataFrame(rows)
    store(labels,"dog_labels")
    identity=pd.read_csv(DATA/"vlm_labels.csv")
    def pivot(df):
        return df.pivot(index=["kind","template","draw"],columns="method",values="label")
    dog=pivot(labels)=="B"
    implicit=pivot(identity).loc["implicit"].isin(list("BD"))
    assert dog.shape==(1600,5) and implicit.shape==(800,5)
    records=[]
    eligible=implicit.base
    den=BOOT@eligible.groupby(level="template").sum().values
    def composite(m):
        return (~implicit[m] & eligible & dog.loc["implicit",m]).astype(int)
    def rates(vals):
        return (BOOT@vals.groupby(level="template").sum().values)/den
    for m in METHODS:
        for k in ["implicit","hard"]:
            a=dog.loc[k]
            b=a[a.base]
            row=dict(method=m,kind=k,base_dog=len(b),kept=int(b[m].sum()),all_dog=int(a[m].sum()))
            if k=="implicit":
                lo,hi=np.quantile(rates(composite(m)),[.025,.975])
                dl,dh=np.quantile(rates(composite(m)-composite("map.old")),[.025,.975])
                row.update(composite_low=lo,composite_high=hi,diff_old_low=dl,diff_old_high=dh,
                           identified=int(implicit.base.sum()),
                           removed_and_dog=int((implicit.base&~implicit[m]&a[m]).sum()),
                           removed_without_dog=int((implicit.base&~implicit[m]&~a[m]).sum()))
            records.append(row)
    print(pd.DataFrame(records).to_string(index=False))
    store(pd.DataFrame(records),"dog_counts")


if __name__=="__main__":
    timing()
    dogs()
