import pandas as pd, glob, os
out=[]
for f in sorted(glob.glob('logs/*.csv')):
    d=pd.read_csv(f,usecols=['timestamp'],dtype=str); t=pd.to_datetime(d.timestamp)
    h=t.dt.floor('h').unique(); days=pd.Series(pd.to_datetime(h)).dt.date.value_counts()
    out.append((os.path.basename(f)[:4],round(len(h)/(35*24),2),(days>=22).sum()))
o=sorted(out,key=lambda x:x[1])[:5]; print(o)
