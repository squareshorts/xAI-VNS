"""Controlled gain check on a real CHB-MIT recording. No synthetic waveforms."""
from acquire import *
def build_gain_cache():
 import pandas as pd,lightgbm as lgb
 # A constant positive gain transforms band powers, activity and RMS exactly.
 # Read real archived EEG via fetch only if not already kept locally.
 r=next(r for r in json.load(open('assets/catalog.json')) if r['key']=='chb01_03')
 file=fetch(r)
 with file.open('rb') as f:
  header=f.read(256);n=int(header[252:]);b=f.read(n*256)
 def fld(off,w):return [b[n*off+i*w:n*off+(i+1)*w].decode().upper().strip() for i in range(n)]
 count=np.array(fld(216,8),int);pos=np.r_[0,count.cumsum()]
 lo,hi,dl,dh=[np.array(fld(i,8),float) for i in (104,112,120,128)]
 data=np.memmap(file,dtype='<i2',offset=int(header[184:192])).reshape(-1,pos[-1])
 def channel(k):
  j=fld(0,16).index(k.replace('T3','T7').replace('T4','T8').replace('T5','P7').replace('T6','P8'))
  return (data[:,pos[j]:pos[j+1]].astype(float).ravel()-dl[j])*((hi[j]-lo[j])/(dh[j]-dl[j]))+lo[j]
 x=np.stack([channel(k) for k in pairs])*1e-6
 del data
 for g in [1,.25,.5,2,4]:
  a=extract(g*x,256)
  atomic(Path('assets')/('gain_'+str(g)+'.npy'),lambda f:np.save(f,a))
def audit(folder,threads):
 import pandas as pd,lightgbm as lgb
 r=next(r for r in json.load(open('assets/catalog.json')) if r['key']=='chb01_03')
 from study import modes,actions
 r['n']=len(np.load(path(r)))-300
 models={m:lgb.Booster(model_file=str(folder/(m+'_all.txt'))) for m in 'ABCDE'}
 assert r['n']==len(np.load(path(r)))-300
 baseline={};out=[]
 for g in [1,.25,.5,2,4]:
  a=np.load(Path('assets')/('gain_'+str(g)+'.npy'))
  for m,model in models.items():
   z=representation(a,modes[m])[300:]
   pred=model.predict(z,num_threads=threads)
   th=json.loads((folder/(m+'_thresholds.json')).read_text())['2'][0]
   t=actions(r,pred,th)
   if g==1:baseline[m]=(z,pred,t)
   b,v,s=baseline[m]
   out.append(dict(file=r['key'],gain=g,model=m,max_relative_power_change=float(np.max(abs(z[:,1:10:2]-b[:,1:10:2]))),max_entropy_change=float(abs(z[:,10]-b[:,10]).max()),max_hjorth_mobility_change=float(abs(z[:,12]-b[:,12]).max()),max_hjorth_complexity_change=float(abs(z[:,13]-b[:,13]).max()),mean_absolute_score_change=float(abs(v-pred).mean()),max_absolute_score_change=float(abs(v-pred).max()),crossing_disagreement=float(((v>th)!=(pred>th)).mean()),starts=len(t),different_starts=len(set(t)^set(s))))
 atomic(folder/'gain_check.csv',lambda f:pd.DataFrame(out).to_csv(f,index=False))
