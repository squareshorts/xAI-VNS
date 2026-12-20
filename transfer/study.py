from acquire import *
import pandas as pd, lightgbm as lgb, itertools,sys,platform
small=['chb01','chb02','chb03','chb05','chb08']
modes=dict(A='original',B='corrected',C='original',D='corrected',E='invariant',LL='length')
budgets=[.25,.5,1,2,4,8,16]
def info(r):
 if r['path']:r.update(json.loads(path(r).with_suffix('.json').read_text()))
 if 'excluded' in r:return
 a=np.load(path(r),mmap_mode='r')
 assert a.shape==((r['duration']-4)//2+1,28)
 r['n']=len(a)-300
 r['flat_test']=int((a[300:,15]==0).sum())
 if np.median(a[:299,15])<=0 or r['flat_test']==r['n']:
  r['excluded']='zero median reference RMS or entirely flat test'
def valid(r):return np.load(path(r),mmap_mode='r')[300:,15]>0
def times(r):return np.arange(r['n'])*2+604
def label(r):
 t=times(r);b=np.zeros(len(t),bool)
 for a,z in r['events']:b|=(t>=a)&(t<=z)
 return b
def values(r,mode):
 a=np.load(path(r))
 if mode=='length':
  # Causal 5-minute trailing mean, excluding the current window.
  z=a[:,14].astype(float);s=np.r_[0.,z.cumsum()]
  ref=(s[300:-1]-s[150:-151])/150
  score=div(z[300:],ref).astype('f4');score[~valid(r)]=-1;return score
 return representation(a,mode)[300:]
def actions(r,v,th):
 b=v>th
 ix=np.flatnonzero(b[1:]&b[:-1])+1
 return 604+2*ix[np.r_[True,np.diff(ix)>2]] if ix.size else ix
def split_scores(rows,pred):
 start=0;d={}
 for r in rows:
  end=start+r['n'];d[r['key']]=pred[start:end];start=end
 assert start==len(pred)
 return d
def train(name,rows,groups,threads,folder):
 # Each of the ten two-group omissions is reused by two inner folds.
 mode=modes[name];g=np.array([groups[r['person']] for r in rows])
 if mode=='length':return {r['key']:values(r,mode) for r in rows},None,{}
 X=np.concatenate([values(r,mode) for r in rows])
 y=np.concatenate([label(r) for r in rows]).astype('i4')
 usable=np.concatenate([valid(r) for r in rows])
 belongs=np.repeat(g,[r['n'] for r in rows]);oof={};inner={j:{} for j in range(5)}
 for omit in [*itertools.combinations(range(5),2),*((j,) for j in range(5)),()]:
  tag=name+'_'+(''.join(map(str,omit)) or 'all')
  p=folder/(tag+'.txt');check=p.with_suffix('.json')
  if p.exists() and check.exists() and json.loads(check.read_text())['sha']==sha(p):
   model=lgb.Booster(model_file=str(p))
  else:
   take=usable & ~np.isin(belongs,omit)
   if len(np.unique(y[take]))!=2:raise ValueError('Missing class in '+tag)
   model=lgb.LGBMClassifier(n_estimators=100,num_leaves=31,learning_rate=.1,class_weight='balanced',random_state=42,n_jobs=threads,deterministic=True,force_col_wise=True,verbosity=-1)
   model=model.fit(X[take],y[take]).booster_
   atomic(p,lambda f:f.write(model.model_to_string().encode()))
   put(check,dict(sha=sha(p),omitted=omit,participants=sorted(k for k,v in groups.items() if v not in omit),positive=int(y[take].sum()),windows=int(take.sum())))
   log('Saved',tag)
  if not omit:return oof,model,inner
  idx=np.isin(belongs,omit)
  pred=model.predict(X[idx],num_threads=threads)
  pred[~usable[idx]]=-1
  d=split_scores([r for r,j in zip(rows,g) if j in omit],pred)
  if len(omit)==1:oof.update(d)
  else:
   for r,j in zip(rows,g):
    if j in omit:inner[omit[0] if j==omit[1] else omit[1]][r['key']]=d[r['key']]
def calibrate(rows,d):
 # Traverse from strict to lenient. Stop at first budget breach, preventing
 # near-continuous positives from appearing to satisfy a start budget.
 v=np.concatenate([d[r['key']] for r in rows])
 v=v[v>=0]
 q=np.unique(np.r_[np.geomspace(1/len(v),.05,64),.075,.10,.15,.20])
 levels=np.unique(np.r_[v.max(),np.quantile(v,1-q,method='higher')])[::-1]
 h=sum(r['duration']-600 for r in rows)/3600
 curve=[];worst=0
 for th in levels:
  n=0
  for r in rows:
   t=actions(r,d[r['key']],th)
   bad=np.ones(len(t),bool)
   for a,b in r['events']:bad&=(t<a)|(t>b)
   n+=bad.sum()
  worst=max(worst,n/h);curve.append((float(th),n/h,worst))
  if worst>max(budgets):break
 return {b:[x for x in curve if x[2]<=b][-1][:2] for b in budgets}
def evaluate(rows,d,levels,stage,name,results,events,starts,fold):
 for r in rows:
  k=r['key'];v=d[k]
  for budget,(th,rate) in levels.items():
   base=dict(stage=stage,model=name,person=r['person'],file=k,budget=budget,threshold=th,calibration_rate=rate,fold=fold)
   t=actions(r,v,th);bad=np.ones(len(t),bool);delays=[]
   for a,b in r['events']:
    bad&=(t<a)|(t>b)
    if a<904:continue
    delay=min(t[(t>=a)&(t<=b)]-a,default=np.nan)
    delays.append(delay);events.append(dict(**base,onset=a,offset=b,delay=delay))
   if budget==2:starts.extend(dict(**base,time=s,nonictal=int(i)) for s,i in zip(t,bad))
   results.append(dict(**base,hours=(r['duration']-600)/3600,events=len(delays),hits=np.isfinite(delays).sum(),early=(np.array(delays)<=30).sum(),nonictal=bad.sum(),actions=len(t),positive=int((v>th).sum()),windows=len(v)))
def study(records,threads,folder):
 for r in records:info(r)
 rows=[r for r in records if 'excluded' not in r]
 people=sorted({r['person'] for r in rows if r['cohort']=='CHB'})
 if len(people)<5 or not set(small)<=set(people):raise ValueError('Incomplete source participants')
 groups={k:i%5 for i,k in enumerate(small+[p for p in people if p not in small])}
 put(folder/'groups.json',groups)
 pd.DataFrame([{**{k:v for k,v in r.items() if k!='events'},'seizures':len(r['events']),'eligible':sum(a>=904 for a,b in r['events'])} for r in records]).to_csv(folder/'inventory.csv',index=False)
 for name,mode in modes.items():
  end=folder/(name+'.done')
  if end.exists() and all(sha(folder/f)==h for f,h in json.loads(end.read_text()).items()):log('Verified',name);continue
  subset=name in 'AB'
  src=[r for r in rows if r['cohort']=='CHB' and (not subset or r['case'] in small)]
  target=[r for r in rows if r['cohort']!='CHB' or (subset and r['person'] not in small)]
  log('Running',name,mode,len(src),'training files')
  oof,model,inner=train(name,src,{p:j for p,j in groups.items() if not subset or p in small},threads,folder)
  res=[];ev=[];act=[]
  for j in range(5):
   test=[r for r in src if groups[r['person']]==j]
   dev=[r for r in src if groups[r['person']]!=j]
   lev=calibrate(dev,inner[j] if inner else oof)
   evaluate(test,oof,lev,'CHB5' if subset else 'CHB23',name,res,ev,act,j)
   if not subset:evaluate([r for r in test if r['person'] not in small],oof,lev,'CHB18',name,res,ev,act,j)
  lev=calibrate(src,oof)
  put(folder/(name+'_thresholds.json'),lev)
  for c in sorted({r['cohort'] for r in target}):
   rr=[r for r in target if r['cohort']==c]
   x=np.concatenate([values(r,mode) for r in rr])
   v=model.predict(x,num_threads=threads) if model is not None else x
   v[~np.concatenate([valid(r) for r in rr])]=-1
   evaluate(rr,split_scores(rr,v),lev,'CHB18' if c=='CHB' else c,name,res,ev,act,'external')
  hashes={}
  for label,data in [('files',res),('events',ev),('starts',act)]:
   p=folder/(name+'_'+label+'.csv')
   atomic(p,lambda f:pd.DataFrame(data).to_csv(f,index=False));hashes[p.name]=sha(p)
  put(end,hashes)
