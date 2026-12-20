from study import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import zipfile
def report(folder,out):
 data=pd.concat([pd.read_csv(folder/(k+'_files.csv'),dtype={'file':str}) for k in modes],ignore_index=True)
 rates=data.groupby(['stage','model','budget'])[['hours','events','hits','early','nonictal','actions','positive','windows']].sum().reset_index()
 rates['early_pct']=100*rates.early/rates.events.replace(0,np.nan)
 rates['ictal_pct']=100*rates.hits/rates.events.replace(0,np.nan)
 rates['nonictal_h']=rates.nonictal/rates.hours
 rates['above_pct']=100*rates.positive/rates.windows
 rates.to_csv(folder/'curves.csv',index=False)
 rates.query('budget==2').to_csv(folder/'primary.csv',index=False)
 rng=np.random.default_rng(20261220);bootstrap=[]
 def interval(key,metric,arr):
  finite=arr[np.isfinite(arr)]
  if not len(finite):return
  lo,hi=np.percentile(finite,[2.5,97.5])
  bootstrap.append([stage,key,metric,arr[0],lo,hi,len(finite)-1])
 for stage,g in data.query('budget==2').groupby('stage'):
  ppl=sorted(g.person.unique());w=np.vstack([np.ones(len(ppl)),rng.multinomial(len(ppl),np.repeat(1/len(ppl),len(ppl)),20000)])
  table={};first=None
  for m,h in g.groupby('model'):
   keys=sorted(h.file)
   if first is None:first=keys
   assert first==keys
   a=h.groupby('person')[['events','hours','hits','early','nonictal']].sum().loc[ppl]
   ev,hrs,hits,early,non=(w@a.values).T
   with np.errstate(divide='ignore',invalid='ignore'):table[m]={'early_pp':100*early/ev,'ictal_pp':100*hits/ev,'nonictal_h':non/hrs}
   for key,v in table[m].items():interval(m,key,v)
  for left,right in [('B','A'),('D','C'),('C','A'),('D','B'),('E','D')]+[(m,'LL') for m in 'ABCDE']:
   if left in table and right in table:
    for key,v in table[left].items():interval(left+'-'+right,key,v-table[right][key])
  if set('ABCD')<=table.keys():
   for key in table['A']:interval('(D-C)-(B-A)',key,table['D'][key]-table['C'][key]-table['B'][key]+table['A'][key])
 pd.DataFrame(bootstrap,columns='stage contrast metric estimate lower upper valid_draws'.split()).to_csv(folder/'intervals.csv',index=False)
 fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
 for ax,stage in zip(axes.flat,['CHB18','Siena','Helsinki','Penn-first']):
  for m,g in rates[rates.stage==stage].groupby('model'):
   line,=ax.plot(g.nonictal_h,g.early_pct,'o-',ms=3,lw=1,label=m)
   b=g[g.budget==2];ax.scatter(b.nonictal_h,b.early_pct,marker='D',s=38,color=line.get_color())
  ax.set(title=stage,xlabel='Observed nonictal starts/h',ylabel='Reached by 30 s (%)',ylim=(-3,103))
  ax.grid(alpha=.2);ax.axvline(2,color='grey',ls=':',lw=1)
 axes[0,0].legend(ncol=3,fontsize=8)
 fig.suptitle('Early coverage and observed workload     |     Diamonds mark source budget 2/h')
 fig.savefig(folder/'coverage.pdf');plt.close(fig)
 tmp=out.with_suffix('.partial')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for f in folder.iterdir():
   if f.suffix in ['.txt','.csv','.json','.pdf','.done']:z.write(f,'analysis/'+f.name)
  for f in [*Path().glob('*.py'),Path('requirements.txt'),Path('README.md'),Path('run.ps1'),Path('assets/catalog.json'),Path('assets/archive.csv'),Path('work/progress.log')]:
   if f.exists():z.write(f,str(f))
 with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
 os.replace(tmp,out)
