"""New independent CPU experiment: matched-size sampling, metadata-free regex screening.

Uses original Coursera ZIP and reproduces original v2 group-disjoint split.
Does not infer actual privacy protection from regex counts. Results contain no raw reviews.
"""
import json, io, time, zipfile, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score, mean_absolute_error, cohen_kappa_score

SRC=Path('/mnt/data/Coursera_courses.zip')
OUT=Path('/mnt/data/Chrysa_New_CPU_Experiments'); OUT.mkdir(exist_ok=True)
SEEDS=[42,52,62]; N_TRAIN=22680; MAX_TFIDF=30000
PATS=[('EMAIL',re.compile(r'(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}(?!\w)')),
      ('URL',re.compile(r'\b(?:https?://|www\.)[^\s<>]+',re.I)),
      ('PHONE',re.compile(r'(?<!\w)(?:\+?\d[\d.()\- ]{7,}\d)(?!\w)'))]
def log(s): print(f'[{time.strftime("%H:%M:%S")}] {s}', flush=True)
def regex_spans(txt):
    found=[]
    for lab,pat in PATS:
        for m in pat.finditer(txt):
            if lab=='PHONE' and not 10<=sum(c.isdigit() for c in m.group())<=15: continue
            found.append((m.start(),m.end(),lab,0))
    found.sort(key=lambda x:(x[3],-(x[1]-x[0]),x[0]))
    kept=[]
    for s,e,lab,_ in found:
        if s<e and all(e<=p or s>=q for p,q,_ in kept): kept.append((s,e,lab))
    return sorted(kept)
def regex_mask(txt):
    for s,e,lab in reversed(regex_spans(txt)): txt=txt[:s]+' PII_'+lab+' '+txt[e:]
    return txt
def y_task(df,task):
    r=df.rating.to_numpy(dtype=int)
    return r if task=='rating5' else np.where(r<=2,0,np.where(r==3,1,2))
def measure(y,p,task):
    labs=[0,1,2] if task=='rating3' else [1,2,3,4,5]
    out=dict(accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=labs,average='macro',zero_division=0),balanced_accuracy=balanced_accuracy_score(y,p))
    out.update({f'recall_{k}':v for k,v in zip(labs,recall_score(y,p,labels=labs,average=None,zero_division=0))})
    if task=='rating5':out.update(mae=mean_absolute_error(y,p),qwk=cohen_kappa_score(y,p,weights='quadratic',labels=labs))
    return {k:float(v) for k,v in out.items()}
log('Loading original ZIP')
with zipfile.ZipFile(SRC) as z, z.open('Coursera_reviews.csv') as f: df=pd.read_csv(f)
source_count=len(df); exact_dups=int(df.duplicated().sum())
df=df.drop_duplicates().dropna(subset=['reviews','rating','course_id']).copy()
df['review_text']=df['reviews'].astype(str).str.strip(); df=df[df.review_text.ne('')].reset_index(drop=True)
df['rating']=df.rating.astype(int); df['rid']=np.arange(len(df),dtype=np.int64)
normalized=df.review_text.str.replace(r'\s+',' ',regex=True).str.casefold().str.strip()
df['text_group']=pd.util.hash_pandas_object(normalized,index=False).to_numpy().astype('uint64')
df=df[['rid','review_text','rating','course_id','text_group']].copy(); del normalized
log(f'Clean reviews: {len(df):,}; exact duplicates in source: {exact_dups:,}')
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=42).split(df,groups=df.text_group))
trainval_full=df.iloc[a];test_full=df.iloc[b]
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=43).split(trainval_full,groups=trainval_full.text_group))
train_full=trainval_full.iloc[a]
test=test_full.sample(n=min(30000,len(test_full)),random_state=45).drop_duplicates('text_group').reset_index(drop=True)
assert len(test)==26782 and len(df)==519885, 'Frozen study split not reproduced'
with zipfile.ZipFile('/mnt/data/chrysa_journal_results_v2.zip') as z:
    reference=pd.read_csv(io.BytesIO(z.read('transformer_jobs/FacebookAI_roberta-base__rating3__raw__seed42_preds.csv')))
assert set(reference.rid).issubset(set(test.rid)), 'Frozen transformer test identifiers mismatch'
log(f'Reconstructed frozen test split: {len(test):,}, identifiers checked')

log('Independent entire-corpus pattern candidate screening (not PII gold)')
regex_counts={k:0 for k,_ in PATS}; reviews_with_candidate=0;span_count=0
for i,txt in enumerate(df.review_text):
    spans=regex_spans(txt)
    if spans:reviews_with_candidate+=1;span_count+=len(spans)
    for k in regex_counts:regex_counts[k]+=sum(lab==k for _,_,lab in spans)
    if (i+1)%175000==0:log(f'Screening {i+1:,}/{len(df):,}')
candidates=dict(clean_reviews=len(df),reviews_with_regex_candidate=reviews_with_candidate,
 review_candidate_fraction=reviews_with_candidate/len(df),candidate_span_count=span_count,
 candidate_spans_by_type=regex_counts,
 caution='A regex match is not independently verified PII; precision and recall unknown.')
(OUT/'PII_candidate_screening.json').write_text(json.dumps(candidates,indent=2)); log(json.dumps(candidates))

results=[];all_preds=[]
for seed in SEEDS:
    balanced=pd.concat([g.sample(n=min(5000,len(g)),random_state=seed) for _,g in train_full.groupby('rating',sort=True)],ignore_index=True).sample(frac=1,random_state=seed).reset_index(drop=True)
    natural=train_full.sample(n=N_TRAIN,random_state=seed+5).reset_index(drop=True)
    assert len(natural)==len(balanced)==N_TRAIN
    assert set(test.text_group).isdisjoint(set(natural.text_group))
    for arm,train in [('class_aware',balanced),('natural_prevalence',natural)]:
        for policy in ['raw','regex']:
            t0=time.time()
            if policy=='raw': train_text=train.review_text.tolist();test_text=test.review_text.tolist()
            else:
                train_text=[regex_mask(t) for t in train.review_text]
                test_text=[regex_mask(t) for t in test.review_text]
            tfidf=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=MAX_TFIDF,sublinear_tf=True,dtype=np.float32)
            xtr=tfidf.fit_transform(train_text);xte=tfidf.transform(test_text)
            for task in ['rating3','rating5']:
                clf=LinearSVC(C=1.,class_weight='balanced',max_iter=5000,dual=False,random_state=42)
                clf.fit(xtr,y_task(train,task));pred=clf.predict(xte)
                metrics=measure(y_task(test,task),pred,task)
                results.append(dict(seed=seed,arm=arm,policy=policy,task=task,n_train=N_TRAIN,n_test=len(test),
                  train_star1=(train.rating==1).sum(),train_star2=(train.rating==2).sum(),train_star3=(train.rating==3).sum(),
                  train_star4=(train.rating==4).sum(),train_star5=(train.rating==5).sum(),**metrics))
                all_preds.append(pd.DataFrame(dict(seed=seed,arm=arm,policy=policy,task=task,
                    rid=test.rid.to_numpy(),course_id=test.course_id.to_numpy(),gold=y_task(test,task),prediction=pred)))
                log(f'{seed} {arm:19s} {policy:5s} {task}: F1={metrics["macro_f1"]:.5f} acc={metrics["accuracy"]:.5f} elapsed={time.time()-t0:.1f}s')
            pd.DataFrame(results).to_csv(OUT/'Matched_Size_Prevalence_All_Metrics.csv',index=False)
            del xtr,xte,tfidf,train_text,test_text

preds=pd.concat(all_preds,ignore_index=True)
preds.to_csv(OUT/'PRIVATE_Matched_Size_Predictions.csv',index=False)
paired=[]
for (seed,task,policy),g in preds.groupby(['seed','task','policy'],sort=True):
    a=g[g.arm=='class_aware'].set_index('rid');b=g[g.arm=='natural_prevalence'].set_index('rid').loc[a.index]
    assert (a.gold==b.gold).all() and (a.course_id==b.course_id).all()
    labs=[0,1,2] if task=='rating3' else [1,2,3,4,5]
    y=a.gold.to_numpy();p0=a.prediction.to_numpy();p1=b.prediction.to_numpy()
    delta=float(f1_score(y,p1,average='macro',labels=labs,zero_division=0)-f1_score(y,p0,average='macro',labels=labs,zero_division=0))
    cidx=pd.Series(np.arange(len(a))).groupby(a.course_id.to_numpy()).apply(np.array).tolist()
    rng=np.random.default_rng(seed+991+(0 if task=='rating3' else 10000)+(0 if policy=='raw' else 20000))
    draws=[]
    for _ in range(400):
        indices=np.concatenate([cidx[j] for j in rng.integers(0,len(cidx),len(cidx))]);yy=y[indices]
        draws.append(float(f1_score(yy,p1[indices],average='macro',labels=labs,zero_division=0)-f1_score(yy,p0[indices],average='macro',labels=labs,zero_division=0)))
    lo,hi=np.quantile(draws,[.025,.975])
    paired.append(dict(seed=seed,task=task,policy=policy,contrast='natural minus class-aware',delta_macro_f1=delta,
                       course_cluster_ci_low=lo,course_cluster_ci_high=hi,n_courses=len(cidx),bootstrap_reps=400))
pd.DataFrame(paired).to_csv(OUT/'Matched_Size_Paired_Course_Bootstrap.csv',index=False)
summary=pd.DataFrame(results).groupby(['task','policy','arm']).agg(mean_macro_f1=('macro_f1','mean'),sd_macro_f1=('macro_f1','std'),mean_acc=('accuracy','mean'),mean_bal_acc=('balanced_accuracy','mean'),mean_mae=('mae','mean') if 'mae' in pd.DataFrame(results).columns else ('macro_f1','mean')).reset_index()
summary.to_csv(OUT/'Matched_Size_Seed_Summary.csv',index=False)
log('Completed all studies in '+str(OUT))
