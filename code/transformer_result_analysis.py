"""Reproduce the privacy-safe transformer aggregates from locally generated prediction archives.

The paired percentile intervals resample courses (10,000 replicates, RNG seed 42)
and average within-seed metric contrasts. They condition on the three fitted seeds.
The script writes no review-level data.
"""
import zipfile,json,hashlib,itertools,numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score,matthews_corrcoef,recall_score,mean_absolute_error,cohen_kappa_score
from argparse import ArgumentParser
from pathlib import Path

parser = ArgumentParser(description="Recompute aggregate transformer metrics and paired course-cluster bootstrap intervals.")
parser.add_argument("archives", nargs="+", help="Local experiment ZIP(s): original 24 runs plus 36 supplementary runs, or one complete 60-run archive.")
parser.add_argument("--output", type=Path, default=Path("transformer_aggregates"))
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
archives = [zipfile.ZipFile(p) for p in args.archives]
for archive in archives:
 assert archive.testzip() is None, "Invalid archive checksum"
 if "reports/experiment_config.json" in archive.namelist():
  config = json.loads(archive.read("reports/experiment_config.json"))
  ident = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
  status = json.loads(archive.read("reports/completion.json"))
  assert status["run_id"] == ident and status["complete"] == status["expected"] and status["remaining"] == 0
  assert json.loads(archive.read("reports/run_identity.json"))["run_id"] == ident
models=['FacebookAI/roberta-base','distilbert-base-uncased']; tasks=['rating3','rating5']; seeds=[42,52,62]
exp=set(itertools.product([12000],models,tasks,['regex','ner_basic'],seeds))|set(itertools.product([22680],models[:1],tasks,['raw','ner_strict'],seeds))
ref={}; rows=[]; counts={}; check=0; maxerr=0
for z in archives:
 prefix = "jobs/" if "reports/completion.json" in z.namelist() else "transformer_jobs/"
 seen=set()
 for n in z.namelist():
  if not(n.startswith(prefix) and n.endswith('_metrics.json')):continue
  j=json.loads(z.read(n)); m=j['metrics']; key=(m['n_train'],j['model'],j['task'],j['policy'],j['seed']); assert key not in seen and key not in counts; seen.add(key)
  if prefix == 'jobs/': assert j['run_id']==json.loads(z.read('reports/run_identity.json'))['run_id']
  d=pd.read_csv(z.open(n.replace('_metrics.json','_preds.csv'))).sort_values('rid').reset_index(drop=True)
  task=j['task']; k=int(task[-1]); labels=np.arange(k)+(k==5); y=d.true; p=d.pred; c=d.confidence
  assert len(d)==m['n_test']==12000 and d.rid.nunique()==12000 and y.isin(labels).all() and p.isin(labels).all() and c.between(0,1).all()
  if task not in ref:ref[task]=d[['rid','course_id','true']]
  assert d[['rid','course_id','true']].equals(ref[task])
  ece=0
  for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
   ix=(c>=lo)&((c<hi) if hi<1 else (c<=hi))
   if ix.any():ece+=ix.mean()*abs((y[ix]==p[ix]).mean()-c[ix].mean())
  calc=dict(accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,average='macro',labels=labels),balanced_accuracy=balanced_accuracy_score(y,p),mcc=matthews_corrcoef(y,p),ece10=ece)
  calc.update({f'recall_{i}':r for i,r in zip(labels,recall_score(y,p,labels=labels,average=None))})
  if k==5:calc.update(mae=mean_absolute_error(y,p),quadratic_weighted_kappa=cohen_kappa_score(y,p,weights='quadratic',labels=labels))
  for metric,val in calc.items():
   diff=abs(m[metric]-val); assert diff<1e-6,(key,metric,diff); maxerr=max(maxerr,diff);check+=1
  assert m['best_epoch']==max(j['epoch_log'],key=lambda x:x['val_macro_f1'])['epoch']
  assert abs(m['validation_macro_f1']-max(x['val_macro_f1'] for x in j['epoch_log']))<1e-10
  assert len(j['epoch_log'])==3
  rows.append(dict(zip(['n_train','model','task','policy','seed'],key))|calc)
  gi,gr=pd.factorize(d.course_id,sort=True); counts[key]=np.bincount(gi*k*k+(y.to_numpy()-labels[0])*k+p.to_numpy()-labels[0],minlength=len(gr)*k*k).reshape(len(gr),k*k)
assert set(counts)==exp|set(itertools.product([12000],models,tasks,['raw','ner_strict'],seeds))
assert ref['rating3'][['rid','course_id']].equals(ref['rating5'][['rid','course_id']])
assert (ref['rating3'].true==np.select([ref['rating5'].true<=2,ref['rating5'].true==3],[0,1],2)).all()
df=pd.DataFrame(rows); df=df.sort_values(['n_train','model','task','policy','seed']); df.to_csv(args.output/'run_metrics.csv',index=False)
metric_names=['accuracy','macro_f1','balanced_accuracy','mcc','mae','quadratic_weighted_kappa','ece10']
summary=df.groupby(['n_train','model','task','policy'])[metric_names].agg(['mean','std','count']); summary.columns=['_'.join(c) for c in summary.columns]; summary.reset_index().to_csv(args.output/'seed_summary.csv',index=False)
print('Verified: 60 runs,',check,'metrics, max error',maxerr,'courses:',len(gr), 'identical test IDs and labels')
print(df.groupby(['n_train','model','task','policy']).macro_f1.agg(['mean','std']).to_string())
rng=np.random.default_rng(42); bootrows=[]
for n,model,task in sorted(set(k[:3] for k in counts)):
 k=int(task[-1]); nc=len(gr); w=rng.multinomial(nc,np.full(nc,1/nc),size=10000).astype(float)
 def f(c):
  c=c.reshape(-1,k,k);d=np.diagonal(c,axis1=-2,axis2=-1);r=c.sum(-1);col=c.sum(-2);den=r+col
  return np.divide(2*d,den,out=np.zeros_like(d,dtype=float),where=den>0).mean(-1)
 policies=sorted(set(key[3] for key in counts if key[:3]==(n,model,task)) - {'raw'})
 for p in policies:
  a=[counts[n,model,task,'raw',s] for s in seeds]; b=[counts[n,model,task,p,s] for s in seeds]
  boot=np.mean([f(w@v)-f(w@u) for u,v in zip(a,b)],axis=0)
  point=np.mean([f(v.sum(0)[None,:])[0]-f(u.sum(0)[None,:])[0] for u,v in zip(a,b)])
  bootrows.append(dict(n_train=n,model=model,task=task,policy=p,delta=point,lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
out=pd.DataFrame(bootrows);out.to_csv(args.output/'paired_macro_f1.csv',index=False); print(out.to_string(index=False))
