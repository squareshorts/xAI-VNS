import os,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent.parent)
sys.path.insert(0,str(Path.cwd()))
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import study as st
from study import *
import psutil,zipfile,traceback
threads=min(psutil.cpu_count(logical=False) or 4,12)
modes['F']='invariant'
def fast(rows,d):
 budgets=list(st.budgets)
 v=np.concatenate([d[r['key']] for r in rows])
 ix=np.concatenate([np.r_[False,np.ones(r['n']-1,bool)] for r in rows])
 file=np.repeat(np.arange(len(rows)),[r['n'] for r in rows])
 ict=np.concatenate([label(r) for r in rows])
 pair=np.minimum(v,np.roll(v,1));pair[~ix]=-1
 v=v[v>=0]
 q=np.unique(np.r_[np.geomspace(1/len(v),.05,64),.075,.10,.15,.20])
 levels=np.unique(np.r_[v.max(),np.quantile(v,1-q,method='higher')])[::-1]
 ids=np.flatnonzero(pair>levels[-1]);h=sum(r['duration']-600 for r in rows)/3600
 best={b:(float(levels[0]),0.) for b in budgets}
 for th in levels:
  i=ids[pair[ids]>th]
  if len(i):i=i[np.r_[True,(np.diff(i)>2)|(np.diff(file[i])!=0)]]
  rate=float((~ict[i]).sum()/h)
  for b in list(best):
   if rate>b:continue
   best[b]=(float(th),rate)
  if rate>min(budgets):
   budgets[:]=[b for b in budgets if b>=rate]
   if not budgets:break
 return best
def fused(a,b,s,t):
 return {k:np.maximum(a[k].astype(float)/s,b[k].astype(float)/t) for k in a}
def block(src,target,groups,folder,name):
 keys=[name,'Hybrid','LL'] if name=='E' else [name]
 flag=folder/(name+'.ok')
 if flag.exists() and all(sha(folder/p)==h for p,h in json.loads(flag.read_text()).items()):
  log('Already complete',folder,name);return
 log(folder,name)
 oof,model,inner=train(name,src,groups,threads,folder)
 ll={r['key']:values(r,'length') for r in src+target} if name=='E' else {}
 res=[];ev=[];act=[];thresholds={}
 def score(dev,cal,test,pred,j):
  levels=fast(dev,cal)
  variants=[(name,pred,levels)]
  if name=='E':
   L=fast(dev,ll);s=levels[2][0];t=L[2][0]
   assert s>0 and t>0
   H=fast(dev,fused(cal,ll,s,t))
   variants.extend([('LL',ll,L),('Hybrid',fused(pred,ll,s,t),H)])
  for key,v,lev in variants:
   thresholds[str(j)+'_'+key]=lev
   if j=='full':
    for c in sorted({r['cohort'] for r in test}):
     evaluate([r for r in test if r['cohort']==c],v,lev,'CHB18' if c=='CHB' else c,key,res,ev,act,j)
   else:
    evaluate(test,v,lev,'CHB5' if name=='F' else 'CHB23',key,res,ev,act,j)
    if name!='F':evaluate([r for r in test if r['person'] not in small],v,lev,'CHB18',key,res,ev,act,j)
 for j in range(5):
  test=[r for r in src if groups[r['person']]==j]
  dev=[r for r in src if groups[r['person']]!=j]
  score(dev,inner[j],test,{r['key']:oof[r['key']] for r in test},j)
 if target:
  x=np.concatenate([values(r,modes[name]) for r in target])
  v=model.predict(x,num_threads=threads)
  v[~np.concatenate([valid(r) for r in target])]=-1
  score(src,oof,target,split_scores(target,v),'full')
 out={}
 p=folder/(name+'_levels.json');put(p,thresholds);out[p.name]=sha(p)
 for label,data in [('files',res),('events',ev),('starts',act)]:
  p=folder/(name+'_'+label+'.csv')
  atomic(p,lambda f:pd.DataFrame(data).to_csv(f,index=False));out[p.name]=sha(p)
 put(flag,out)
def execute(records,orig,base,count=5):
 import shutil
 src=[r for r in records if r['cohort']=='CHB']
 ext=[r for r in records if r['cohort']!='CHB']
 people=sorted({r['person'] for r in src})
 initial=json.loads((orig/'groups.json').read_text());assert sorted(initial)==people
 parts=[]
 for i in range(count+1):
  folder=base/('split'+str(i));folder.mkdir(exist_ok=True,parents=True)
  g=initial if i==0 else {str(p):j%5 for j,p in enumerate(np.random.default_rng(20261220+i).permutation(people))}
  put(folder/'groups.json',g)
  if i==0:
   for p in orig.glob('E_*.txt'):
    assert sha(p)==json.loads(p.with_suffix('.json').read_text())['sha']
    for f in [p,p.with_suffix('.json')]:shutil.copyfile(f,folder/f.name)
   block([r for r in src if r['case'] in small],ext+[r for r in src if r['person'] not in small],{k:g[k] for k in small},folder,'F')
   for m in 'ABCD':
    parts.append(pd.read_csv(orig/(m+'_files.csv'),dtype={'file':str}).assign(split=0))
  else:
   for m in 'CD':
    p=base/'split0'/(m+'_all.txt')
    if not p.exists():p=orig/p.name
    for f in [p,p.with_suffix('.json')]:shutil.copyfile(f,folder/f.name)
    block(src,[],g,folder,m)
  if i:
   for f in ['E_all.txt','E_all.json']:shutil.copyfile(orig/f,folder/f)
  block(src,ext if i==0 else [],g,folder,'E')
  for f in folder.glob('*_files.csv'):parts.append(pd.read_csv(f,dtype={'file':str}).assign(split=i))
  if i==0:
   df=pd.concat(parts,ignore_index=True)
   for m in ['E','LL']:
    old=pd.read_csv(orig/(m+'_files.csv'),dtype={'file':str})
    new=df[(df.split==0)&(df.model==m)]
    cols=['stage','file','budget','early','hits','nonictal','actions']
    pd.testing.assert_frame_equal(old[cols].sort_values(cols).reset_index(drop=True),new[cols].sort_values(cols).reset_index(drop=True),check_dtype=False)
  log('Finished split',i,'of',count)
 df=pd.concat(parts,ignore_index=True)
 rates=df.groupby(['split','stage','model','budget'])[['hours','early','hits','nonictal','events']].sum().reset_index()
 rates['early_pct']=100*rates.early/rates.events.replace(0,np.nan)
 rates['nonictal_h']=rates.nonictal/rates.hours
 rates.to_csv(base/'summary.csv',index=False)
 rates.query('budget==2').to_csv(base/'primary.csv',index=False)
 rng=np.random.default_rng(403);rows=[]
 for (i,c),z in df.query('budget==2').groupby(['split','stage']):
  tab={};ppl=sorted(z.person.unique());n=len(ppl)
  w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),20000)])
  for m,h in z.groupby('model'):
   a=h.groupby('person')[['early','events','nonictal','hours']].sum().loc[ppl]
   early,total,bad,hrs=(w@a.values).T
   with np.errstate(invalid='ignore'):tab[m]=np.stack([100*early/total,bad/hrs])
  for left,right in [('F','B'),('F','A'),('E','F'),('E','D'),('D','C'),('E','LL'),('Hybrid','LL'),('Hybrid','E'),('ED','FB')]:
   if not set([left,right])<=tab.keys():
    if left!='ED' or not set('EDFB')<=tab.keys():continue
    delta=tab['E']-tab['D']-tab['F']+tab['B']
   else:delta=tab[left]-tab[right]
   for metric,v in zip(['early_pp','starts_h'],delta):
    if np.isfinite(v[0]):rows.append([i,c,'(E-D)-(F-B)' if left=='ED' else left+'-'+right,metric,v[0],*np.nanpercentile(v[1:],[2.5,97.5])])
 pd.DataFrame(rows,columns='split stage contrast metric estimate low high'.split()).to_csv(base/'paired.csv',index=False)
 out=Path('EEG_extra_results.zip');tmp=out.with_suffix('.partial')
 with zipfile.ZipFile(tmp,'w',8,compresslevel=2) as z:
  for f in base.rglob('*'):
   if f.is_file() and f.suffix in ['.csv','.json','.ok']:z.write(f,f.relative_to(base))
   if f.name=='F_all.txt':z.write(f,f.relative_to(base))
  for f in Path('extension').glob('*.*'):z.write(f)
 with zipfile.ZipFile(tmp) as z:assert z.testzip()==None
 os.replace(tmp,out);log('COMPLETE',out.resolve())
def main():
 orig=Path('work/analysis_b8ae4c36640d')
 if not (orig/'E_all.txt').exists():
  matches=[p for p in Path('work').glob('analysis_*') if (p/'primary.csv').exists()]
  if len(matches)!=1:raise RuntimeError('Require exactly one complete original run in work')
  orig=matches[0]
 rows=json.load(open('assets/catalog.json'))
 log('Offline verification of saved features')
 for r in rows:
  if r['path'] and not done(r):raise RuntimeError('Missing or damaged checkpoint '+r['key'])
  info(r)
 rows=[r for r in rows if 'excluded' not in r]
 assert sum(r['cohort']=='CHB' for r in rows)==682
 base=Path('work/extra_'+sha(Path(__file__))[:10])
 execute(rows,orig,base)
if __name__=='__main__':
 if os.name=='nt':
  import msvcrt,ctypes
  guard=open('work/extra.lock','a+b')
  msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
  ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
 try:main()
 except Exception:
  with open('work/extra_error.log','a') as f:traceback.print_exc(file=f)
  raise
