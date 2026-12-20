import numpy as np
from scipy.signal import welch,resample_poly
from scipy.special import xlogy
pairs='FP1-F7 F7-T3 T3-T5 T5-O1 FP1-F3 F3-C3 C3-P3 P3-O1 FP2-F4 F4-C4 C4-P4 P4-O2 FP2-F8 F8-T4 T4-T6 T6-O2 FZ-CZ CZ-PZ'.split()
def div(a,b):
 return np.divide(a,b,out=np.zeros_like(a),where=b!=0)
def features(x):
 x=x.astype('f4',copy=False)
 f,p=welch(x,256,nperseg=256,axis=-1)
 bands=[np.trapezoid(p[:,:,l:r+1],f[l:r+1],axis=-1) for l,r in [(1,4),(4,8),(8,13),(13,30),(30,50)]]
 tot=sum(bands); cols=[]
 for b in bands:cols.extend([b,b/(tot+1e-9)])
 z=p.sum(-1,keepdims=True);q=p/(z+1e-9)
 ent=-(q*np.log2(q+1e-9)).sum(-1)
 q=div(p,z);newent=-xlogy(q,q).sum(-1)/np.log(2)
 d=np.diff(x);v=x.var(-1);v1=d.var(-1);v2=np.diff(d).var(-1)
 m=np.sqrt(v1/(v+1e-9));mc=np.sqrt(div(v1,v))
 y=x-x.mean(-1,keepdims=True);yy=y*y
 cols.extend([ent,v,m,np.sqrt(v2/(v1+1e-9))/(m+1e-9),abs(d).sum(-1),np.sqrt((x*x).mean(-1)),v,(np.diff(np.sign(x))!=0).sum(-1)/1024,div((yy*y).mean(-1),v*np.sqrt(v)),np.where(v>0,div((yy*yy).mean(-1),v*v)-3,0)])
 cols.extend([div(b,tot) for b in bands]+[newent,mc,div(np.sqrt(div(v2,v1)),mc)])
 flat=(v<=(np.finfo(np.float32).eps*x.mean(-1))**2).any(1)
 for j in [18,19]:cols[j][flat]=0
 a=np.stack([i.mean(1) for i in cols],1).astype('f4')
 if not np.isfinite(a).all():raise ValueError('Nonfinite features')
 return a
def representation(a,mode):
 x=a[:,:20].copy()
 if mode!='original':x[:,[1,3,5,7,9,10,12,13]]=a[:,20:]
 if mode=='invariant':
  r=float(np.median(x[:299,15]))
  if r<=0:raise ValueError('zero RMS reference')
  x[:,[0,2,4,6,8,11,16]]/=r*r
  x[:,[14,15]]/=r
 return x
def extract(x,hz):
 w=np.lib.stride_tricks.sliding_window_view(x,4*hz,axis=1)[:,::2*hz,:].transpose(1,0,2)
 return np.concatenate([features(resample_poly(b,1,2,axis=-1) if hz==512 else b) for b in (w[i:i+64] for i in range(0,len(w),64))])
