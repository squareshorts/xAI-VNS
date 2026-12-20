import os,sys,time,json,hashlib,traceback,argparse,multiprocessing
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
def main():
 import psutil,platform,importlib.metadata as im
 from acquire import acquire,sha,log,put,root,atomic,done,path
 import shutil
 parser=argparse.ArgumentParser()
 parser.add_argument('--workers',type=int,default=0)
 parser.add_argument('--downloads',type=int,default=4)
 parser.add_argument('--keep',action='store_true')
 args=parser.parse_args()
 root.mkdir(exist_ok=True)
 cores=psutil.cpu_count(logical=False) or max(1,(os.cpu_count() or 2)//2)
 ram=psutil.virtual_memory().available/2**30
 workers=args.workers or max(1,min(10,cores,int((ram-1)/.8)))
 threads=max(1,min(cores,12))
 log('Physical cores',cores,'available RAM GiB',round(ram,1),'training threads',threads)
 if ram<3:log('Low available memory. Close other applications before training.')
 if shutil.disk_usage('.').free<6*2**30:raise RuntimeError('Free at least 6 GiB before continuing.')
 for f,h in json.load(open('assets/checks.json')).items():
  if not Path(f).exists() or sha(Path(f))!=h:raise ValueError('Restore this damaged package file from the ZIP: '+f)
 records=json.load(open('assets/catalog.json'))
 assert len(records)==835 and len({r['key'] for r in records})==835
 assert sum(len(r['events']) for r in records if r['cohort']=='CHB')==198
 if sys.platform=='win32':
  import ctypes
  ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
 from acquire import cache
 cache.mkdir(exist_ok=True,parents=True)
 for r in records:
  src=Path('assets/seed')/(r['key']+'.npy')
  if src.exists() and not done(r):
   for p in [src,src.with_suffix('.json')]:
    atomic(cache/p.name,lambda f:f.write(p.read_bytes()))
 acquire(records,workers,args.downloads,args.keep)
 if not all(done(r) for r in records if r['path']):raise RuntimeError('Incomplete acquisition')
 from study import study
 from report import report
 versions={p:im.version(p) for p in ['numpy','scipy','lightgbm','pandas','scikit-learn','matplotlib','psutil']}
 state=hashlib.sha256(json.dumps(versions,sort_keys=True).encode())
 for p in [*sorted(Path('.').glob('*.py')),Path('assets/checks.json'),*sorted(cache.glob('*.json'))]:state.update(p.read_bytes())
 folder=root/('analysis_'+state.hexdigest()[:12]);folder.mkdir(exist_ok=True)
 put(folder/'versions.json',dict(python=platform.python_version(),packages=versions,cores=cores,threads=threads,run=state.hexdigest()))
 log('Model checkpoints',folder)
 study(records,threads,folder)
 from gain_check import audit
 audit(folder,threads)
 out=Path('EEG_transfer_results.zip')
 report(folder,out)
 log('COMPLETE',out.resolve(),'SHA256',sha(out))
if __name__=='__main__':
 multiprocessing.freeze_support()
 try:main()
 except BaseException:
  Path('work').mkdir(exist_ok=True)
  with open('work/progress.log','a',encoding='utf8') as f:traceback.print_exc(file=f)
  raise
