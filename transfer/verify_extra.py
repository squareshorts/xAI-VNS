from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
p=Path(__file__).resolve().parent
cat={r['key']:r for r in json.load(open(p.parent/'assets/catalog.json'))}
for i in range(6):
 f=p/f'split{i}';g=json.load(open(f/'groups.json'));assert len(g)==23
 for a in f.glob('*.ok'):
  for k,h in json.load(open(a)).items():assert hashlib.sha256((f/k).read_bytes()).hexdigest()==h
 for a in f.glob('*_*.json'):
  d=json.load(open(a))
  if 'participants' in d:assert all(g[x] not in d['omitted'] for x in d['participants'])
 for a in f.glob('*_files.csv'):
  z=pd.read_csv(a,dtype={'file':str}).query('budget==2')
  t=pd.read_csv(str(a).replace('_files','_starts'),dtype={'file':str})
  D={k:y.time.values for k,y in t.groupby(['stage','model','file'])}
  for r in z.itertuples():
   u=D.get((r.stage,r.model,r.file),np.array([]));b=np.ones(len(u),bool);e=[]
   for l,h in cat[r.file]['events']:
    b&=(u<l)|(u>h)
    if l>=904:e.append(min(u[(u>=l)&(u<=h)]-l,default=np.inf))
   assert (len(u),b.sum(),len(e),sum(np.isfinite(e)),sum(np.array(e)<=30))==(r.actions,r.nonictal,r.events,r.hits,r.early)
 print('Verified',i)
