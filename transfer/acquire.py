import os,hashlib,json,shutil,time,subprocess,threading,concurrent.futures as cf
from pathlib import Path
from features import *
from urllib.parse import quote
from datetime import datetime
root=Path('work'); raw=root/'raw';cache=root/'features'
lock=threading.Lock()
def log(*args):
 with lock:
  s=datetime.now().strftime('%Y-%m-%d %H:%M:%S')+'  '+' '.join(map(str,args))
  print(s,flush=True)
  with open(root/'progress.log','a',encoding='utf8') as f:f.write(s+'\n')
def atomic(p,func):
 tmp=p.with_name(p.name+'.tmp')
 with tmp.open('wb') as f:func(f);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def put(p,d):atomic(p,lambda f:f.write(json.dumps(d,indent=1).encode()))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fetch(r):
 file=raw/(r['key']+'.edf');part=file.with_suffix('.part')
 if file.exists():
  if sha(file)==r['sha']:return file
  file.replace(file.with_suffix('.bad'))
 for folder in [Path('existing'),Path(os.getenv('EEG_RAW','existing'))]:
  for src in [folder/file.name,folder/Path(r['path']).parent.name/file.name,folder/r['path']]:
   if src.exists() and sha(src)==r['sha']:return src
 for j in range(8):
  base=['https://physionet.org/files/','https://physionet-open.s3.amazonaws.com/'][j%2]
  url=base+quote(r['path'])
  cmd=['curl.exe' if os.name=='nt' else 'curl','-fsSL','--connect-timeout','25','--speed-limit','1024','--speed-time','90','--max-time','1800','-C','-','-o',str(part),url]
  a=subprocess.run(cmd,capture_output=True)
  if part.exists() and (a.returncode in (0,33) or b'416' in a.stderr):
   if sha(part)==r['sha']:part.replace(file);return file
   part.unlink()
  log('Retry',r['key'],j+1,a.stderr.decode(errors='replace')[:170])
  time.sleep(min(30,2**j))
 raise RuntimeError('Download or checksum failed: '+file.name)
class Excluded(Exception):pass
def unpack(file,r):
 with file.open('rb') as f:
  header=f.read(256);n=int(header[252:]);b=f.read(n*256)
 def field(off,w):return [b[n*off+i*w:n*off+(i+1)*w].decode('latin1').strip().upper() for i in range(n)]
 names=[x.replace('EEG','').replace('-REF','').strip() for x in field(0,16)]
 count=np.array(field(216,8),int);pos=np.r_[0,count.cumsum()]
 low,high,dmin,dmax=[np.array(field(j,8),float) for j in (104,112,120,128)]
 seconds=float(header[244:252]);off=int(header[184:192])
 data=np.memmap(file,dtype='<i2',offset=off)
 if r['key']=='chb17b_69':
  if (r['sha']!='31d8cad8b6908b796d9c52875ed94949118c826f6bb027695b64af8104dd7f0c'
      or off!=7424 or pos[-1]!=7168 or len(data)!=3600*7168+128
      or data[1462*7168+2304:].any()):
   raise ValueError('Unexpected EDF layout')
  data=data[:1462*7168]
  log('Retained 1462 valid seconds from chb17b_69')
 data=data.reshape(-1,pos[-1])
 dur=int(seconds*len(data))
 if dur<604:raise Excluded('shorter than reference and test window')
 hz=256 if r['cohort']=='CHB' else 512
 def channel(s):
  if s not in names:raise Excluded('missing '+s)
  j=names.index(s)
  if count[j]!=hz*seconds or field(96,8)[j] not in ['UV','ΜV','µV']:raise Excluded('rate or units '+s)
  return (data[lo:hi,pos[j]:pos[j+1]].astype(float).ravel()-dmin[j])*((high[j]-low[j])/(dmax[j]-dmin[j]))+low[j]
 def get(p):
  if hz==256:return channel(p.replace('T3','T7').replace('T4','T8').replace('T5','P7').replace('T6','P8'))
  l,h=p.split('-');return channel(l)-channel(h)
 # Read bounded blocks. Adjacent blocks share exactly two seconds of input.
 total=(dur-4)//2+1
 chunks=[]
 for start in range(0,total,512):
  size=min(512,total-start)
  part=cache/(r['key']+'.'+str(start)+'.npz')
  if part.exists():
   try:
    with np.load(part) as z:
     a=z['x']
     if a.shape==(size,28) and str(z['sha'])==r['sha']:
      chunks.append(a);continue
   except Exception:pass
  begin=start*2;end=begin+size*2+2
  lo=int(begin//seconds);hi=int(np.ceil(end/seconds))
  delta=int((begin-lo*seconds)*hz)
  x=np.stack([get(p) for p in pairs])[:,delta:delta+(end-begin)*hz]*1e-6
  if start==0 and hz==256:
   first=x[:,:1024][None]
   np.testing.assert_allclose(features(first)[:,20:],features(first*2)[:,20:],rtol=1e-4,atol=1e-6)
  a=extract(x,hz)
  assert len(a)==size
  atomic(part,lambda f:np.savez(f,x=a,sha=r['sha']))
  chunks.append(a)
 a=np.concatenate(chunks)
 if np.median(a[:299,15])<=0:raise Excluded('zero reference RMS')
 return a,dur
def path(r):return cache/(r['key']+'.npy') if r['path'] else Path('assets/cache')/(r['key']+'.npy')
def done(r):
 p=path(r);meta=p.with_suffix('.json')
 if not meta.exists():return False
 try:
  m=json.loads(meta.read_text())
  if m['source']!=r['sha']:return False
  if 'excluded' in m:return True
  return p.exists() and sha(p)==m['hash']
 except Exception:return False
def process(r,file,keep):
 p=path(r);m=dict(source=r['sha'])
 try:
  x,dur=unpack(file,r)
  atomic(p,lambda f:np.save(f,x));m.update(duration=dur,hash=sha(p),windows=len(x))
 except Excluded as e:
  if r['cohort']!='CHB':raise
  m.update(excluded=str(e));log('Excluded',r['key'],e)
 put(p.with_suffix('.json'),m)
 for fragment in cache.glob(r["key"]+".*.npz"):fragment.unlink(missing_ok=True)
 if not keep and file.parent==raw:file.unlink(missing_ok=True)
 return m
def acquire(rows,workers,downloads,keep):
 for d in (raw,cache):d.mkdir(exist_ok=True,parents=True)
 todo=[r for r in rows if r['path'] and not done(r)]
 todo.sort(key=lambda r:(not (raw/(r['key']+'.edf')).exists(),not bool(r['events']),r['key']))
 log(len(todo),'remaining EDF files;',workers,'feature workers;',downloads,'downloads')
 if not todo:return
 t=time.monotonic();errors=[];finished=0;pending={};it=iter(todo)
 with cf.ThreadPoolExecutor(downloads) as dl,cf.ProcessPoolExecutor(workers) as cpu:
  def enqueue():
   r=next(it,None)
   if r:pending[dl.submit(fetch,r)]=(r,False)
  for i in range(workers+downloads):enqueue()
  while pending:
   for task in cf.wait(pending,return_when=cf.FIRST_COMPLETED)[0]:
    r,processing=pending.pop(task)
    try:
     v=task.result()
     if not processing:
      pending[cpu.submit(process,r,v,keep)]=(r,True);continue
     finished+=1
     estimate=(time.monotonic()-t)*(len(todo)-finished)/finished/60
     log(f'{finished}/{len(todo)}',r['key'],f'EDF stage ETA ~{estimate:.0f} min' if finished>=5 else 'timing...')
    except Exception as e:
     log('FAILED',r['key'],repr(e));errors.append(r['key'])
     if len(errors)>=8:raise RuntimeError('Repeated failures. See work/progress.log') from e
    enqueue()
 if errors:raise RuntimeError('Rerun to retry failed files: '+','.join(errors))
