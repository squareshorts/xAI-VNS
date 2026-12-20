import pandas as pd,numpy as np
rng=np.random.default_rng(76)
def load(k,s,b):
 d=pd.read_csv(k+'_files.csv').query('stage==@s and budget==@b')
 return d.groupby('person')[['events','early','hours','nonictal']].sum()
for s,b,c in [('Siena',1,.5),('Siena',.25,.25),('Siena',2,2),('CHB23',2,2),('CHB23',4,4),('CHB23',8,8)]:
 a=load('E',s,b);l=load('LL',s,c);assert a.events.equals(l.events)
 n=len(a);w=rng.multinomial(n,np.ones(n)/n,20000);d=a.early-l.early
 leave=100*(d.sum()-d)/(a.events.sum()-a.events)
 print(s,b,c,a.early.sum(),l.early.sum(),a.nonictal.sum(),l.nonictal.sum(),np.nanpercentile(100*(w@d)/(w@a.events),[2.5,97.5]).round(2),round(leave.min(),1),round(leave.max(),1),sum(d>0),sum(d<0))
 if b==1:print(a.join(l.early.rename('LL')))
for s,b,c in [('Siena',1,.5),('Siena',2,2),('CHB23',2,2)]:
 def h(m,t):
  df=pd.read_csv(m+'_events.csv').query("budget==@t and stage==@s").set_index(['file','onset'])
  assert df.index.is_unique
  return df.delay.le(30)
 a=h('E',b);l=h('LL',c);assert set(a.index)==set(l.index)
 print(s,b,c,'both, E only, LL only, neither',(a&l).sum(),(a&~l).sum(),(~a&l).sum(),(~a&~l).sum())
for k in ['C','D','E','LL']:
 a=pd.read_csv(k+'_files.csv').query("stage=='CHB23' and budget==2")
 print(k,a.groupby('fold')[['events','early','nonictal','hours']].sum())
