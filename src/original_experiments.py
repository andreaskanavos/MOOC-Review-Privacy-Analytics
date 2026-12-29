# All experiment choices are explicit and recorded in the manifest.
BASE_SEED = 42
REPLICATION_SEEDS = [42, 52, 62]
TRAIN_PER_STAR = 5000                   # <= 25k class-aware examples per replicate
NATURAL_TRAIN_N = 30000
VAL_N = 10000
TEST_N = 30000
MAX_TFIDF = 30000
BOOTSTRAP_REPS = 1000

RUN_CLASSICAL = True
RUN_NATURAL_ABLATION = True
RUN_DOSE_RESPONSE = True
RUN_CROSS_POLICY_SHIFT = True
RUN_TYPO_STRESS = True
RUN_LENGTH_AND_COURSE_SUBGROUPS = True
RUN_COURSE_TRANSFER = True
RUN_SYNTHETIC_PRIVACY = True
RUN_PII_OBFUSCATION_STRESS = True
RUN_PRESIDIO = True   # independent privacy-only benchmark; installed as needed
RUN_TEXTBLOB = True

RUN_TRANSFORMERS = True
TRANSFORMER_MODELS = ['distilbert-base-uncased', 'FacebookAI/roberta-base']
TRANSFORMER_TASKS = ['rating3', 'rating5']
TRANSFORMER_POLICIES = ['raw', 'ner_strict']
TRANSFORMER_SEEDS = [42, 52, 62]
TRANSFORMER_TRAIN_N = 12000
TRANSFORMER_VAL_N = 2500
TRANSFORMER_TEST_N = 12000
TRANSFORMER_EPOCHS = 3
TRANSFORMER_MAX_TOKENS = 128
TRANSFORMER_BATCH = 16
TRANSFORMER_ACCUM = 2
GPU_JOBS_PER_SESSION = 24      # Automatically execute every planned transformer job in one run.

USE_GOOGLE_DRIVE = True        # Mount once in Colab; checkpoints survive runtime loss.
AUTO_DOWNLOAD_ZIP = True
EXPORT_PRIVATE_ANNOTATION_CANDIDATES = False   # NEVER included in results ZIP.
SMOKE_TEST_MODE = False        # For engineering tests only. Never cite these as paper results.

if SMOKE_TEST_MODE:
    REPLICATION_SEEDS=[42]
    TRAIN_PER_STAR=40; NATURAL_TRAIN_N=150; VAL_N=150; TEST_N=200
    BOOTSTRAP_REPS=30; TRANSFORMER_SEEDS=[42]
    TRANSFORMER_TRAIN_N=200; TRANSFORMER_VAL_N=100; TRANSFORMER_TEST_N=100
    GPU_JOBS_PER_SESSION=1

print('Replication seeds:', REPLICATION_SEEDS)
print('Transformer jobs planned:', len(TRANSFORMER_MODELS)*len(TRANSFORMER_TASKS)*len(TRANSFORMER_POLICIES)*len(TRANSFORMER_SEEDS))

# Colab setup: %pip -q install "spacy>=3.7,<4" "scikit-learn>=1.3,<2" "pandas>=2,<3" "pyarrow>=14" "tqdm>=4.65" "matplotlib>=3.7,<4" "scipy>=1.11,<2" "textblob>=0.18,<1" "transformers>=4.45,<5" "sentencepiece>=0.1" "safetensors>=0.4"
import spacy
try: spacy.load('en_core_web_sm')
except OSError:
    from spacy.cli import download
    download('en_core_web_sm')

import os, re, json, math, random, hashlib, zipfile, shutil, gc, platform, sys, time
from collections import defaultdict
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, f1_score, recall_score, confusion_matrix, balanced_accuracy_score,
   cohen_kappa_score, mean_absolute_error, matthews_corrcoef, precision_score)

random.seed(BASE_SEED); np.random.seed(BASE_SEED)
IN_COLAB = Path('/content').exists()
ROOT = Path('/content') if IN_COLAB else Path.cwd()
if USE_GOOGLE_DRIVE and IN_COLAB:
    try:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=False)
        ROOT = Path('/content/drive/MyDrive')
    except Exception as exc:
        print('Drive mount unavailable; temporary Colab storage will be used:', repr(exc))
        ROOT = Path('/content')
config_stamp = dict(version='v2_2026_11',smoke=SMOKE_TEST_MODE,base_seed=BASE_SEED,
    seeds=REPLICATION_SEEDS,train_per_star=TRAIN_PER_STAR,natural_n=NATURAL_TRAIN_N,
    val_n=VAL_N,test_n=TEST_N,tfidf=MAX_TFIDF,tf_models=TRANSFORMER_MODELS,
    tf_tasks=TRANSFORMER_TASKS,tf_policies=TRANSFORMER_POLICIES,tf_seeds=TRANSFORMER_SEEDS,
    tf_train=TRANSFORMER_TRAIN_N,tf_val=TRANSFORMER_VAL_N,tf_test=TRANSFORMER_TEST_N,
    tf_epochs=TRANSFORMER_EPOCHS,tf_maxlen=TRANSFORMER_MAX_TOKENS)
RUN_TAG = hashlib.sha256(json.dumps(config_stamp,sort_keys=True).encode()).hexdigest()[:12]
RUN = ROOT / 'Chrysa_Journal_v2' / ('smoke_' if SMOKE_TEST_MODE else 'study_') / RUN_TAG
REPORT = RUN / 'reports'
PRIVATE = RUN / 'PRIVATE_do_not_share'
CACHE = PRIVATE / 'cache'
JOBS = REPORT / 'transformer_jobs'
for d in [REPORT,PRIVATE,CACHE,JOBS]:d.mkdir(parents=True,exist_ok=True)
(REPORT/'experiment_config.json').write_text(json.dumps(config_stamp,indent=2))
print('Experiment:',RUN)
print('Shareable reports:',REPORT)
print('PRIVATE raw-text/cache directory:',PRIVATE)

def locate_zip():
    candidates=[Path('/content/Coursera_courses.zip'),Path('Coursera_courses.zip'),
                Path('/mnt/data/Coursera_courses.zip'),ROOT/'Coursera_courses.zip']
    for p in candidates:
        if p.exists():return p
    if IN_COLAB:
        from google.colab import files
        print('Upload Coursera_courses.zip')
        files.upload()
        for p in [Path('/content/Coursera_courses.zip'),Path('Coursera_courses.zip')]:
            if p.exists():return p
    raise FileNotFoundError('Supply the original Coursera_courses.zip')
ZIP_PATH=locate_zip()
with zipfile.ZipFile(ZIP_PATH) as archive:
    rev_name=next(f for f in archive.namelist() if f.endswith('Coursera_reviews.csv'))
    course_name=next(f for f in archive.namelist() if f.endswith('Coursera_courses.csv'))
    with archive.open(rev_name) as f: original=pd.read_csv(f)
    with archive.open(course_name) as f: courses=pd.read_csv(f)
assert {'reviews','rating','course_id','reviewers','date_reviews'}.issubset(original.columns)
assert not courses.course_id.duplicated().any()
source_n=len(original); duplicate_n=int(original.duplicated().sum())
source_distribution=original.rating.value_counts().sort_index()
clean=original.drop_duplicates().dropna(subset=['reviews','rating','course_id']).copy()
clean['review_text']=clean['reviews'].astype(str).str.strip()
clean=clean[clean.review_text.ne('')].reset_index(drop=True)
clean['rating']=clean.rating.astype(int)
assert clean.rating.between(1,5).all()
clean['rid']=np.arange(len(clean),dtype='int64')
normalized=clean.review_text.str.replace(r'\s+',' ',regex=True).str.casefold().str.strip()
clean['text_group']=pd.util.hash_pandas_object(normalized,index=False).to_numpy().astype('uint64')
clean=clean[['rid','review_text','rating','course_id','text_group']].copy()
del normalized,original;gc.collect()
if SMOKE_TEST_MODE:
    clean=pd.concat([g.sample(n=min(250,len(g)),random_state=BASE_SEED) for _,g in clean.groupby('rating')],ignore_index=True)
assert len(clean)>0
text_tokens=clean.review_text.str.findall(r'\b\w+\b').str.len()
audit={'original_reviews':source_n,'exact_duplicate_rows':duplicate_n,
       'exact_duplicate_fraction':duplicate_n/source_n,'deduplicated_eligible_reviews':int(len(clean)),
       'unique_normalized_review_texts':int(clean.text_group.nunique()),
       'courses_in_metadata':int(len(courses)),'courses_with_reviews':int(clean.course_id.nunique()),
       'before_dedup_rating_counts':{str(x):int(y) for x,y in source_distribution.items()},
       'after_dedup_rating_counts':{str(x):int(y) for x,y in clean.rating.value_counts().sort_index().items()},
       'review_length_tokens_median':float(text_tokens.median()),
       'review_length_tokens_p95':float(text_tokens.quantile(.95))}
(REPORT/'dataset_audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
fig,axs=plt.subplots(1,2,figsize=(11,4))
source_distribution.plot(kind='bar',ax=axs[0],title='Full source records')
clean.rating.value_counts().sort_index().plot(kind='bar',ax=axs[1],title='De-duplicated review records')
for ax in axs:ax.set(xlabel='Star rating',ylabel='Count')
plt.tight_layout();plt.savefig(REPORT/'rating_imbalance.png',dpi=160);plt.show()

# One fixed main split; replicated training samples change, never the test population.
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=BASE_SEED).split(clean,groups=clean.text_group))
trainval_full=clean.iloc[a]; test_full=clean.iloc[b]
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=BASE_SEED+1).split(trainval_full,groups=trainval_full.text_group))
train_full=trainval_full.iloc[a];val_full=trainval_full.iloc[b]
assert set(train_full.text_group).isdisjoint(set(val_full.text_group))
assert set(train_full.text_group).isdisjoint(set(test_full.text_group))
assert set(val_full.text_group).isdisjoint(set(test_full.text_group))

def random_sample(df,n,seed):
    return df.sample(n=min(n,len(df)),random_state=seed).reset_index(drop=True)
def balanced_sample(df,per_star,seed):
    return pd.concat([g.sample(n=min(per_star,len(g)),random_state=seed)
       for _,g in df.groupby('rating',sort=True)],ignore_index=True).sample(frac=1,random_state=seed).reset_index(drop=True)

train_by_seed={s:balanced_sample(train_full,TRAIN_PER_STAR,s) for s in REPLICATION_SEEDS}
train_natural=random_sample(train_full,NATURAL_TRAIN_N,BASE_SEED+5)
validation=random_sample(val_full,VAL_N,BASE_SEED+2)
test=random_sample(test_full,TEST_N,BASE_SEED+3).drop_duplicates('text_group').reset_index(drop=True)
for s in REPLICATION_SEEDS:assert train_by_seed[s].rid.is_unique
assert test.rid.is_unique
parts={'train_natural':train_natural,'validation':validation,'test':test}
parts.update({f'train_{s}':d for s,d in train_by_seed.items()})
cohorts=[dict(split=k,n_rows=len(d),n_courses=d.course_id.nunique(),
  class_1=int((d.rating==1).sum()),class_2=int((d.rating==2).sum()),
  class_3=int((d.rating==3).sum()),class_4=int((d.rating==4).sum()),class_5=int((d.rating==5).sum()))
  for k,d in parts.items()]
pd.DataFrame(cohorts).to_csv(REPORT/'cohort_counts.csv',index=False)
print(pd.DataFrame(cohorts).to_string(index=False))

nlp=spacy.load('en_core_web_sm',disable=['parser','tagger','lemmatizer','attribute_ruler'])
POLICIES=['raw','regex','ner_basic','ner_strict']
ENTITY_SETS={'raw':set(),'regex':set(),
 'ner_basic':{'PERSON','GPE','LOC'},
 'ner_strict':{'PERSON','GPE','LOC','ORG','DATE','FAC','NORP','MONEY','PERCENT'}}
PATS=[('EMAIL',re.compile(r'(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}(?!\w)')),
 ('URL',re.compile(r'\b(?:https?://|www\.)[^\s<>]+',re.I)),
 ('PHONE',re.compile(r'(?<!\w)(?:\+?\d[\d.()\- ]{7,}\d)(?!\w)'))]

def spans_for(text,doc,policy):
    if policy=='raw':return []
    found=[]
    for lab,pat in PATS:
        for match in pat.finditer(text):
            if lab=='PHONE' and not 10<=sum(c.isdigit() for c in match.group())<=15:continue
            found.append((match.start(),match.end(),lab,0))
    for ent in doc.ents:
        if ent.label_ in ENTITY_SETS[policy]:found.append((ent.start_char,ent.end_char,ent.label_,1))
    found.sort(key=lambda a:(a[3],-(a[1]-a[0]),a[0]))
    kept=[]
    for s,e,label,_ in found:
        if s<e and all(e<=p or s>=q for p,q,_ in kept):kept.append((s,e,label))
    return sorted(kept)

def mask_spans(text,spans):
    for s,e,label in reversed(spans):text=text[:s]+' PII_'+label+' '+text[e:]
    return text

_probe='Email jane.doe@example.com or phone +1 212 555 0198; see https://example.org/help'
assert 'jane.doe@example.com' not in mask_spans(_probe,spans_for(_probe,nlp(_probe),'regex'))
assert '+1 212 555 0198' not in mask_spans(_probe,spans_for(_probe,nlp(_probe),'regex'))
print('Span-safe replacement and regex checks: OK')

mask_cache=CACHE/'masked_review_cohort.parquet'
if mask_cache.exists():
    pool=pd.read_parquet(mask_cache)
    print('Loaded PRIVATE masked cohort cache:',len(pool))
else:
    pool=pd.concat(list(parts.values()),ignore_index=True).drop_duplicates('rid').reset_index(drop=True)
    output={p:[] for p in POLICIES}
    span_cache=[]
    originals=pool.review_text.astype(str).tolist()
    for txt,doc in tqdm(zip(originals,nlp.pipe(originals,batch_size=128,n_process=1)),total=len(originals),desc='Masking shared cohort'):
        for p in POLICIES:
            spans=spans_for(txt,doc,p)
            output[p].append(mask_spans(txt,spans))
            if p=='ner_strict':span_cache.append(json.dumps(spans,separators=(',',':')))
    for p in POLICIES:pool['text_'+p]=output[p]
    pool['strict_spans_json']=span_cache
    pool.to_parquet(mask_cache,index=False)
    print('Wrote PRIVATE masked review cache:',len(pool))
assert set(pd.concat(list(parts.values())).rid).issubset(set(pool.rid))
idx=pool.set_index('rid',verify_integrity=True)
masked_parts={name:idx.loc[df.rid.to_numpy()].reset_index() for name,df in parts.items()}
counts=[]
for name,df in masked_parts.items():
    for p in POLICIES[1:]:
        changes=df['text_'+p].ne(df.text_raw)
        counts.append(dict(cohort=name,policy=p,n=len(df),changed_fraction=changes.mean(),
         mean_mask_tokens=df['text_'+p].str.count('PII_').mean()))
pd.DataFrame(counts).to_csv(REPORT/'redaction_activity_not_privacy_accuracy.csv',index=False)
print(pd.DataFrame(counts).round(3).to_string(index=False))
# Avoid retaining multiple references to raw original data where unnecessary.

TASKS=['rating3','rating5']

def target(df,task):
    r=df.rating.to_numpy(dtype=int)
    return r if task=='rating5' else np.where(r<=2,0,np.where(r==3,1,2)).astype(int)
def labels_for(task):return [1,2,3,4,5] if task=='rating5' else [0,1,2]
def score(y,pred,task):
    labs=labels_for(task)
    ans=dict(accuracy=float(accuracy_score(y,pred)),
       macro_f1=float(f1_score(y,pred,labels=labs,average='macro',zero_division=0)),
       balanced_accuracy=float(balanced_accuracy_score(y,pred)),
       mcc=float(matthews_corrcoef(y,pred)))
    ans.update({f'recall_{v}':float(r) for v,r in zip(labs,recall_score(y,pred,labels=labs,average=None,zero_division=0))})
    if task=='rating5':
        ans.update(mae=float(mean_absolute_error(y,pred)),
         quadratic_weighted_kappa=float(cohen_kappa_score(y,pred,labels=labs,weights='quadratic')))
    return ans

def make_model(name):
    if name=='MultinomialNB': model=MultinomialNB(alpha=.5)
    elif name=='LinearSVM':model=LinearSVC(C=1.,class_weight='balanced',max_iter=5000,dual=False,random_state=BASE_SEED)
    elif name=='LogisticRegression':model=LogisticRegression(C=1.,class_weight='balanced',max_iter=1500,random_state=BASE_SEED)
    elif name=='Majority': return DummyClassifier(strategy='most_frequent')
    else:raise KeyError(name)
    return Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=2,
                 max_features=MAX_TFIDF,sublinear_tf=True,dtype=np.float32)),('clf',model)])

def evaluate_fit(train,test,task,policy,model_name):
    model=make_model(model_name)
    xtrain=train['text_'+policy].tolist()
    xtest=test['text_'+policy].tolist()
    model.fit(xtrain,target(train,task))
    prediction=model.predict(xtest)
    return model,prediction,score(target(test,task),prediction,task)

classical_metrics_path=REPORT/'classical_metrics.csv'
classical_predictions_path=REPORT/'classical_predictions.csv'
if RUN_CLASSICAL:
    if classical_metrics_path.exists() and classical_predictions_path.exists():
        classic=pd.read_csv(classical_metrics_path)
        classical_preds=pd.read_csv(classical_predictions_path)
        print('Reused completed classical metrics and prediction cache')
    else:
        records=[];predict_rows=[]
        for seed in REPLICATION_SEEDS:
            train=masked_parts[f'train_{seed}']; tt=masked_parts['test']
            for task,policy,model_name in tqdm(list(product(TASKS,POLICIES,['MultinomialNB','LinearSVM','LogisticRegression'])),desc=f'Classical seed {seed}'):
                _,pred,met=evaluate_fit(train,tt,task,policy,model_name)
                records.append(dict(seed=seed,task=task,policy=policy,model=model_name,
                   n_train=len(train),n_test=len(tt),**met))
                predict_rows.append(pd.DataFrame(dict(rid=tt.rid,course_id=tt.course_id,
                   true=target(tt,task),pred=pred,seed=seed,task=task,policy=policy,model=model_name)))
        # Explicit majority-class floor, evaluated on unchanged held-out distribution.
        for task in TASKS:
            yy=target(masked_parts['test'],task)
            constant=np.full(len(yy),pd.Series(target(masked_parts['train_natural'],task)).mode().iloc[0])
            records.append(dict(seed=BASE_SEED,task=task,policy='raw',model='Majority',
               n_train=len(masked_parts['train_natural']),n_test=len(yy),**score(yy,constant,task)))
        classic=pd.DataFrame(records);classical_preds=pd.concat(predict_rows,ignore_index=True)
        classic.to_csv(classical_metrics_path,index=False)
        classical_preds.to_csv(classical_predictions_path,index=False)
    print(classic.groupby(['task','model','policy'],as_index=False).macro_f1.agg(['mean','std']).round(4).to_string(index=False))
else:
    print('Classical experiments disabled.')

if RUN_NATURAL_ABLATION:
    f=REPORT/'training_prevalence_ablation.csv'
    if f.exists():ablation=pd.read_csv(f)
    else:
        rows=[]
        for task,policy in tqdm(list(product(TASKS,['raw','ner_strict'])),desc='Prevalence ablation'):
            for cohort in ['train_natural',f'train_{BASE_SEED}']:
                _,pred,met=evaluate_fit(masked_parts[cohort],masked_parts['test'],task,policy,'LinearSVM')
                rows.append(dict(task=task,policy=policy,cohort=cohort,
                    n_train=len(masked_parts[cohort]),**met))
        ablation=pd.DataFrame(rows);ablation.to_csv(f,index=False)
    print(ablation[['task','policy','cohort','n_train','macro_f1','balanced_accuracy']].round(4).to_string(index=False))

def paired_boot_delta(y,a,b,task,group=None,reps=BOOTSTRAP_REPS,seed=BASE_SEED):
    rng=np.random.default_rng(seed)
    n=len(y);labs=labels_for(task)
    observed=f1_score(y,b,labels=labs,average='macro',zero_division=0)-f1_score(y,a,labels=labs,average='macro',zero_division=0)
    if group is None:
        samples=(rng.integers(0,n,n) for _ in range(reps))
    else:
        groups,inv=np.unique(group,return_inverse=True)
        members=[np.flatnonzero(inv==j) for j in range(len(groups))]
        def group_draw():
            draws=rng.integers(0,len(members),len(members))
            return np.concatenate([members[j] for j in draws])
        samples=(group_draw() for _ in range(reps))
    vals=[]
    for ii in samples:
        vals.append(f1_score(y[ii],b[ii],labels=labs,average='macro',zero_division=0)-
            f1_score(y[ii],a[ii],labels=labs,average='macro',zero_division=0))
    low,high=np.quantile(vals,[.025,.975])
    return dict(delta_macro_f1=observed,ci95_low=low,ci95_high=high,
                n=len(y),bootstrap_repetitions=reps)

bootstrap_file=REPORT/'paired_ci_classical.csv'
if RUN_CLASSICAL:
    if bootstrap_file.exists():boot=pd.read_csv(bootstrap_file)
    else:
        boot_rows=[]
        for task in TASKS:
            for seed in REPLICATION_SEEDS:
                p=classical_preds.query('task==@task and seed==@seed and model=="LinearSVM"')
                raw=p[p.policy=='raw'].set_index('rid').sort_index()
                for pol in ['regex','ner_basic','ner_strict']:
                    other=p[p.policy==pol].set_index('rid').loc[raw.index]
                    assert np.array_equal(raw.true.to_numpy(),other.true.to_numpy())
                    y=raw.true.to_numpy();a=raw.pred.to_numpy();b=other.pred.to_numpy()
                    for method,group in [('row',None),('course',raw.course_id.to_numpy())]:
                        met=paired_boot_delta(y,a,b,task,group=group,seed=seed+len(pol))
                        boot_rows.append(dict(task=task,seed=seed,model='LinearSVM',policy=pol,
                            resampling_unit=method,**met))
        boot=pd.DataFrame(boot_rows);boot.to_csv(bootstrap_file,index=False)
    print(boot[boot.resampling_unit=='course'].round(4).to_string(index=False))

if RUN_CLASSICAL:
    fig,axs=plt.subplots(1,2,figsize=(11,4.0),sharey=True)
    for ax,task in zip(axs,TASKS):
        view=classic[(classic.task==task)&(classic.model!='Majority')].groupby(['policy','model']).macro_f1.mean().unstack()
        view=view.reindex(POLICIES)
        view.plot(kind='bar',ax=ax,rot=25,title=task,ylim=(0,1))
        ax.set_ylabel('Macro-F1');ax.set_xlabel('Policy')
    plt.tight_layout();plt.savefig(REPORT/'classical_policy_comparison.png',dpi=160);plt.show()

def dose_text(row,rate,seed=BASE_SEED):
    if rate==0:return row.review_text
    spans=json.loads(row.strict_spans_json)
    if rate==1:return row.text_ner_strict
    selected=[]
    for s,e,lab in spans:
        value=f'{seed}:{int(row.rid)}:{s}:{e}:{lab}'
        v=int(hashlib.sha256(value.encode()).hexdigest()[:12],16)/float(16**12)
        if v < rate:selected.append((s,e,lab))
    return mask_spans(row.review_text,selected)

if RUN_DOSE_RESPONSE:
    f=REPORT/'anonymization_dose_response.csv'
    if f.exists():dose=pd.read_csv(f)
    else:
        train=masked_parts[f'train_{BASE_SEED}'];tt=masked_parts['test']
        rows=[]
        for rate in [0,.25,.50,.75,1.]:
            xtr=[dose_text(r,rate) for r in train.itertuples(index=False)]
            xte=[dose_text(r,rate) for r in tt.itertuples(index=False)]
            changed=np.mean([a!=b for a,b in zip(tt.review_text,xte)])
            for task in TASKS:
                model=make_model('LinearSVM');model.fit(xtr,target(train,task))
                met=score(target(tt,task),model.predict(xte),task)
                rows.append(dict(dose=rate,task=task,changed_fraction=changed,n_train=len(train),n_test=len(tt),**met))
        dose=pd.DataFrame(rows);dose.to_csv(f,index=False)
    print(dose[['dose','task','changed_fraction','macro_f1','balanced_accuracy']].round(4).to_string(index=False))
    fig,ax=plt.subplots(figsize=(7,4))
    for task,group in dose.groupby('task'):ax.plot(group.dose,group.macro_f1,marker='o',label=task)
    ax.set(xlabel='Fraction of strict-policy detections masked',ylabel='Macro-F1')
    ax.legend();plt.tight_layout();plt.savefig(REPORT/'privacy_strength_utility_curve.png',dpi=160);plt.show()

if RUN_CROSS_POLICY_SHIFT:
    f=REPORT/'cross_policy_shift.csv'
    if f.exists():shift=pd.read_csv(f)
    else:
        rows=[];train=masked_parts[f'train_{BASE_SEED}'];testm=masked_parts['test']
        for task,training_policy in product(TASKS,['raw','ner_strict']):
            model=make_model('LinearSVM');model.fit(train['text_'+training_policy],target(train,task))
            for evaluation_policy in POLICIES:
                pred=model.predict(testm['text_'+evaluation_policy])
                rows.append(dict(task=task,train_policy=training_policy,test_policy=evaluation_policy,
                    n_train=len(train),n_test=len(testm),**score(target(testm,task),pred,task)))
        shift=pd.DataFrame(rows);shift.to_csv(f,index=False)
    print(shift[['task','train_policy','test_policy','macro_f1','balanced_accuracy']].round(4).to_string(index=False))

def typo_delete(txt,rng):
    eligible=list(re.finditer(r'\b[A-Za-z]{5,}\b',txt))
    if not eligible:return txt
    m=eligible[int(rng.integers(len(eligible)))]
    pos=int(rng.integers(m.start()+1,m.end()-1))
    return txt[:pos]+txt[pos+1:]

if RUN_TYPO_STRESS:
    f=REPORT/'typo_stress.csv'
    if f.exists():typo=pd.read_csv(f)
    else:
        rng=np.random.default_rng(BASE_SEED+909)
        tr=masked_parts[f'train_{BASE_SEED}'];tt=random_sample(masked_parts['test'],min(4000,len(masked_parts['test'])),BASE_SEED+90)
        corrupt=[typo_delete(t,rng) for t in tt.review_text]
        strict_corrupt=[mask_spans(t,spans_for(t,d,'ner_strict'))
            for t,d in tqdm(zip(corrupt,nlp.pipe(corrupt,batch_size=128)),total=len(corrupt),desc='Corrupted-text masking')]
        rows=[]
        for task,policy in product(TASKS,['raw','ner_strict']):
            model=make_model('LinearSVM');model.fit(tr['text_'+policy],target(tr,task))
            for condition,x in [('clean',tt['text_'+policy].tolist()),
                                ('typo',corrupt if policy=='raw' else strict_corrupt)]:
                pp=model.predict(x)
                rows.append(dict(task=task,policy=policy,condition=condition,n_test=len(tt),
                  **score(target(tt,task),pp,task)))
        typo=pd.DataFrame(rows);typo.to_csv(f,index=False)
    print(typo[['task','policy','condition','macro_f1','balanced_accuracy']].round(4).to_string(index=False))

if RUN_LENGTH_AND_COURSE_SUBGROUPS and RUN_CLASSICAL:
    f=REPORT/'subgroup_diagnostics.csv';g=REPORT/'course_group_diagnostics.csv'
    if f.exists() and g.exists() and g.stat().st_size>10:
        sub=pd.read_csv(f);course_diag=pd.read_csv(g)
    else:
        seed=BASE_SEED;task='rating3'
        pv=classical_preds.query('seed==@seed and task==@task and model=="LinearSVM"')
        raw=pv[pv.policy=='raw'].set_index('rid');strict=pv[pv.policy=='ner_strict'].set_index('rid').loc[raw.index]
        frame=masked_parts['test'].set_index('rid').loc[raw.index].copy()
        frame['tokens']=frame.review_text.str.count(r'\b\w+\b')
        frame['length_group']=pd.qcut(frame.tokens.rank(method='first'),4,labels=['Q1','Q2','Q3','Q4'])
        frame['masked_changed']=frame.text_raw.ne(frame.text_ner_strict)
        rr=[];cc=[]
        for variable in ['length_group','masked_changed']:
            for level,index in frame.groupby(variable,observed=True).groups.items():
                yy=raw.loc[index].true.to_numpy()
                for label,preds in [('raw',raw),('ner_strict',strict)]:
                    rr.append(dict(subgroup=variable,level=str(level),policy=label,n=len(index),
                      **score(yy,preds.loc[index].pred.to_numpy(),task)))
        for course,index in frame.groupby('course_id').groups.items():
            if len(index)<100:continue
            yy=raw.loc[index].true.to_numpy()
            for label,preds in [('raw',raw),('ner_strict',strict)]:
                cc.append(dict(course_id=course,policy=label,n=len(index),
                  **score(yy,preds.loc[index].pred.to_numpy(),task)))
        sub=pd.DataFrame(rr);course_diag=pd.DataFrame(cc) if cc else pd.DataFrame(columns=['course_id','policy','n','accuracy','macro_f1','balanced_accuracy','mcc'])
        sub.to_csv(f,index=False);course_diag.to_csv(g,index=False)
    print(sub[['subgroup','level','policy','n','macro_f1']].round(3).to_string(index=False))

if RUN_COURSE_TRANSFER:
    f=REPORT/'unseen_course_results.csv';summary_file=REPORT/'unseen_course_split_summary.csv'
    if f.exists() and summary_file.exists():
        transfer=pd.read_csv(f);course_summary=pd.read_csv(summary_file)
    else:
        rows=[];descriptions=[]
        for seed in REPLICATION_SEEDS:
            a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed+200).split(clean,groups=clean.course_id))
            ct=clean.iloc[a];ce=clean.iloc[b]
            overlap=set(ct.text_group)
            ce=ce[~ce.text_group.isin(overlap)].drop_duplicates('text_group')
            if len(ce)<100:raise RuntimeError('Unseen-course partition is unexpectedly small')
            train_c=balanced_sample(ct,min(3000,TRAIN_PER_STAR),seed+202)
            test_c=random_sample(ce,min(15000,TEST_N),seed+203)
            assert set(train_c.course_id).isdisjoint(test_c.course_id)
            assert set(train_c.text_group).isdisjoint(test_c.text_group)
            descriptions.append(dict(seed=seed,train_courses=int(ct.course_id.nunique()),
                test_courses=int(ce.course_id.nunique()),n_train=len(train_c),n_test=len(test_c)))
            def get_mask(frame):
                tt=frame.review_text.tolist()
                return [mask_spans(t,spans_for(t,doc,'ner_strict')) for t,doc in tqdm(
                    zip(tt,nlp.pipe(tt,batch_size=128)),total=len(tt),desc='Course-transfer spaCy')]
            xtr_strict=get_mask(train_c);xte_strict=get_mask(test_c)
            for task,policy in product(TASKS,['raw','ner_strict']):
                xtr=train_c.review_text if policy=='raw' else xtr_strict
                xte=test_c.review_text if policy=='raw' else xte_strict
                model=make_model('LinearSVM');model.fit(xtr,target(train_c,task))
                met=score(target(test_c,task),model.predict(xte),task)
                rows.append(dict(seed=seed,task=task,policy=policy,
                    n_test=len(test_c),heldout_courses=ce.course_id.nunique(),**met))
        transfer=pd.DataFrame(rows);course_summary=pd.DataFrame(descriptions)
        transfer.to_csv(f,index=False);course_summary.to_csv(summary_file,index=False)
    print(course_summary.to_string(index=False))
    print(transfer[['seed','task','policy','macro_f1','balanced_accuracy']].round(4).to_string(index=False))

# Complete synthetic gold corpus: privacy entities plus controlled non-sensitive hard negatives.
NAMES=['Amelia Brooks','Daniel Ortiz','Priya Sharma','Oliver Martin','Aisha Rahman',
       'Noah Williams','Sofia Ivanova','Lucas Chen','Eva Ferreira','Fatima Ali']
LOCATIONS=['Boston','Dublin','Berlin','Athens','Chicago','Toronto','Lisbon','Sydney']
EMAILS=['student.%d@example.net'%i for i in range(25)]
PHONES=['+1 202 555 %04d'%i for i in range(25)]
URLS=['https://example.org/lesson/%d'%i for i in range(25)]
NEGATIVES=[
    'The Python course is excellent and very practical.',
    'Oxford University has a helpful curriculum on software testing.',
    'I rated the course 5 out of 5 after finishing all quizzes.',
    'The lectures explain SQL, Java and linear algebra.',
    'The module on New York history was fascinating.',
    'I finished the class in March and really liked the teacher.',
    'The certificate shows December 2020 and the course title.',
    'The programming videos are easy to follow and very useful.'
]

def synthetic_privacy_corpus(n=400,seed=BASE_SEED):
    rng=np.random.default_rng(seed)
    data=[]
    for i in range(n):
        # One-sixth clean; remaining cases contain one known PII span each.
        kind=['NONE','PERSON','EMAIL','PHONE','URL','LOCATION'][i%6]
        prefix=['Contact my classmate ', 'The student named ', 'Please reach '][i%3]
        if kind=='PERSON':
            val=NAMES[i%len(NAMES)]; text='My classmate '+val+' recommended the lectures.'
        elif kind=='EMAIL':
            val=EMAILS[i%len(EMAILS)];text='My contact email is '+val+' for course feedback.'
        elif kind=='PHONE':
            val=PHONES[i%len(PHONES)];text='Contact me at '+val+' regarding the assignment.'
        elif kind=='URL':
            val=URLS[i%len(URLS)];text='My course profile is '+val+' and I liked the quiz.'
        elif kind=='LOCATION':
            val=LOCATIONS[i%len(LOCATIONS)];text='I live in '+val+' and study programming online.'
        else:
            val=None;text=NEGATIVES[(i//6)%len(NEGATIVES)]
        start=text.index(val) if val is not None else None
        data.append(dict(case=i,text=text,kind=kind,start=start,
             end=start+len(val) if val is not None else None))
    return pd.DataFrame(data)

def span_quality(predictions,gold_spans):
    # One-to-one matching. Gold must cover ALL sensitive spans on inspected texts.
    used=set();matched=0;covered_chars=0
    for s,e,_ in gold_spans:
        for j,(a,b,lab) in enumerate(predictions):
            if j not in used and a<=s and b>=e:
                used.add(j);matched+=1;covered_chars+=e-s;break
    p=matched/len(predictions) if predictions else (1.0 if not gold_spans else 0.0)
    r=matched/len(gold_spans) if gold_spans else 1.0
    return matched,len(predictions),len(gold_spans),p,r

if RUN_SYNTHETIC_PRIVACY:
    f=REPORT/'synthetic_privacy_performance.csv';g=REPORT/'synthetic_privacy_per_type.csv'
    if f.exists() and g.exists():priv=pd.read_csv(f);bytype=pd.read_csv(g)
    else:
        syn=synthetic_privacy_corpus()
        rowstats=[]
        for row,doc in tqdm(zip(syn.itertuples(index=False),nlp.pipe(syn.text,batch_size=128)),total=len(syn),desc='Synthetic PII gold'):
            gold=[] if row.kind=='NONE' else [(int(row.start),int(row.end),row.kind)]
            for policy in POLICIES[1:]:
                preds=spans_for(row.text,doc,policy)
                tp,n_pred,n_gold,p,r=span_quality(preds,gold)
                rowstats.append(dict(policy=policy,kind=row.kind,case=row.case,tp=tp,n_pred=n_pred,n_gold=n_gold,
                    redacted_chars=sum(e-s for s,e,_ in preds),precision_case=p,recall_case=r))
        rf=pd.DataFrame(rowstats)
        def agg_group(t):
            tp=t.tp.sum();npred=t.n_pred.sum();ngold=t.n_gold.sum()
            prec=tp/npred if npred else float('nan');rec=tp/ngold if ngold else float('nan')
            return dict(n_cases=t.case.nunique(),gold_spans=ngold,predicted_spans=npred,
                true_positives=tp,span_precision=prec,span_recall=rec,
                span_f1=2*prec*rec/(prec+rec) if prec+rec else 0.)
        priv=pd.DataFrame([dict(policy=p,**agg_group(t)) for p,t in rf.groupby('policy')])
        bytype=pd.DataFrame([dict(policy=p,kind=k,**agg_group(t)) for (p,k),t in rf.groupby(['policy','kind'])])
        priv.to_csv(f,index=False);bytype.to_csv(g,index=False)
    print('SYNTHETIC ONLY — cannot be interpreted as empirical recall on real Coursera PII:')
    print(priv.round(4).to_string(index=False))

if RUN_PII_OBFUSCATION_STRESS:
    f=REPORT/'privacy_adversarial_robustness.csv'
    if f.exists():privacy_stress=pd.read_csv(f)
    else:
        templates=[]
        for i in range(50):
            addr=f'learner{i}@example.net'
            variations={'plain':addr,'bracketed':addr.replace('@',' [at] ').replace('.',' [dot] '),
                'spaced':addr.replace('@',' @ ')}
            for condition,token in variations.items():
                text=f'My email for the course is {token}.'
                st=text.index(token)
                templates.append(dict(kind='EMAIL',condition=condition,text=text,start=st,end=st+len(token)))
            name=NAMES[i%len(NAMES)]
            for condition,token in [('titlecase',name),('lowercase',name.lower())]:
                text=f'I worked with {token} on the class project.'
                st=text.index(token)
                templates.append(dict(kind='PERSON',condition=condition,text=text,start=st,end=st+len(token)))
            number=f'+1 202 555 {i:04d}'
            for condition,token in [('plain',number),('punctuation',number.replace(' ','-'))]:
                text=f'Text me at {token} to discuss the course.'
                st=text.index(token)
                templates.append(dict(kind='PHONE',condition=condition,text=text,start=st,end=st+len(token)))
        cases=pd.DataFrame(templates)
        outcomes=[]
        for row,doc in tqdm(zip(cases.itertuples(index=False),nlp.pipe(cases.text,batch_size=128)),
                            total=len(cases),desc='Synthetic PII obfuscation'):
            for policy in POLICIES[1:]:
                preds=spans_for(row.text,doc,policy)
                tp,npred,ngold,p,r=span_quality(preds,[(int(row.start),int(row.end),row.kind)])
                outcomes.append(dict(kind=row.kind,condition=row.condition,policy=policy,
                    found=int(tp>0),n_pred=npred))
        privacy_stress=pd.DataFrame(outcomes).groupby(['kind','condition','policy'],as_index=False).agg(
            n=('found','size'),full_span_recall=('found','mean'),mean_predicted_spans=('n_pred','mean'))
        privacy_stress.to_csv(f,index=False)
    print(privacy_stress.round(3).to_string(index=False))

presidio_engine=None
if RUN_PRESIDIO:
    try:
        from presidio_analyzer import AnalyzerEngine
    except ImportError:
        import subprocess
        try:
            subprocess.check_call([sys.executable,'-m','pip','-q','install','presidio-analyzer>=2.2,<3'])
            from presidio_analyzer import AnalyzerEngine
        except Exception as exc:
            print('Presidio package installation failed; comparator remains incomplete:',repr(exc))
    if 'AnalyzerEngine' in globals():
        try:presidio_engine=AnalyzerEngine()
        except Exception as exc:print('Presidio initialization failed:',repr(exc))
    if presidio_engine is not None:
        f=REPORT/'presidio_synthetic_privacy_results.csv'
        if f.exists():presidio_syn=pd.read_csv(f)
        else:
            syn=synthetic_privacy_corpus()
            tp=npred=ngold=0
            for row in tqdm(syn.itertuples(index=False),total=len(syn),desc='Presidio synthetic privacy'):
                known=[] if row.kind=='NONE' else [(int(row.start),int(row.end),row.kind)]
                pred=[(int(item.start),int(item.end),str(item.entity_type))
                    for item in presidio_engine.analyze(text=row.text,language='en')]
                a,b,c,_,_=span_quality(pred,known)
                tp+=a;npred+=b;ngold+=c
            prec=tp/npred if npred else float('nan');rec=tp/ngold if ngold else float('nan')
            presidio_syn=pd.DataFrame([dict(policy='presidio',n_cases=len(syn),gold_spans=ngold,
                predicted_spans=npred,true_positives=tp,span_precision=prec,span_recall=rec,
                span_f1=2*prec*rec/(prec+rec) if prec+rec else 0.)])
            presidio_syn.to_csv(f,index=False)
        print(presidio_syn.round(4).to_string(index=False))

if RUN_TEXTBLOB:
    f=REPORT/'textblob_polarity_drift.csv'
    if f.exists():polarity=pd.read_csv(f)
    else:
        from textblob import TextBlob
        sub=random_sample(masked_parts['test'],min(6000,len(masked_parts['test'])),BASE_SEED+99)
        raw=np.asarray([TextBlob(t).sentiment.polarity for t in sub.text_raw])
        rows=[]
        def cat(x):return np.where(x<-.05,-1,np.where(x>.05,1,0))
        for p in POLICIES[1:]:
            x=np.asarray([TextBlob(t).sentiment.polarity for t in sub['text_'+p]])
            rows.append(dict(policy=p,n=len(sub),mean_abs_drift=np.abs(raw-x).mean(),
                sentiment_category_flip_fraction=np.mean(cat(x)!=cat(raw)),mean_signed_drift=(x-raw).mean()))
        polarity=pd.DataFrame(rows);polarity.to_csv(f,index=False)
    print(polarity.round(5).to_string(index=False))

if EXPORT_PRIVATE_ANNOTATION_CANDIDATES:
    cand=masked_parts['test'].copy()
    a=random_sample(cand,min(250,len(cand)),BASE_SEED+201)
    b=cand[cand.text_ner_strict.ne(cand.text_raw)]
    b=random_sample(b,min(250,len(b)),BASE_SEED+202)
    sample=pd.concat([a,b]).drop_duplicates('rid')
    sample[['rid','review_text']].to_csv(PRIVATE/'PRIVATE_annotation_candidates.csv',index=False)
    sample[['rid']].to_csv(PRIVATE/'privacy_reviewed_ids_TEMPLATE.csv',index=False)
    pd.DataFrame(columns=['rid','start','end','label']).to_csv(PRIVATE/'privacy_gold_TEMPLATE.csv',index=False)
    print('PRIVATE annotation templates written outside the shareable ZIP:',PRIVATE)
else:
    print('Private annotation candidate export OFF. Set EXPORT_PRIVATE_ANNOTATION_CANDIDATES=True when annotators are ready.')

def find_gold(filename):
    for path in [Path('/content')/filename,Path(filename),PRIVATE/filename]:
        if path.exists():return path
    return None

gold_path=find_gold('privacy_gold.csv');reviewed_path=find_gold('privacy_reviewed_ids.csv')
if gold_path and reviewed_path:
    gold=pd.read_csv(gold_path); reviewed=pd.read_csv(reviewed_path)
    assert {'rid','start','end','label'}.issubset(gold.columns)
    assert 'rid' in reviewed.columns
    assert reviewed.rid.is_unique and reviewed.rid.notna().all()
    assert set(gold.rid).issubset(set(reviewed.rid))
    allcases=masked_parts['test'].set_index('rid')
    assert set(reviewed.rid).issubset(set(allcases.index))
    records=[]
    for rid in reviewed.rid:
        text=str(allcases.loc[rid,'review_text'])
        anns=gold[gold.rid==rid]
        gs=[]
        for ann in anns.itertuples(index=False):
            s,e=int(ann.start),int(ann.end)
            if not 0<=s<e<=len(text):raise ValueError('Invalid annotation offsets for rid %s'%rid)
            gs.append((s,e,str(ann.label)))
        doc=nlp(text)
        for policy in POLICIES[1:]:
            ps=spans_for(text,doc,policy)
            tp,npred,ngold,p,r=span_quality(ps,gs)
            records.append(dict(policy=policy,rid=rid,tp=tp,n_pred=npred,n_gold=ngold))
    rf=pd.DataFrame(records);rows=[]
    for policy,t in rf.groupby('policy'):
        tp=t.tp.sum();npred=t.n_pred.sum();ngold=t.n_gold.sum()
        prec=tp/npred if npred else np.nan;rec=tp/ngold if ngold else np.nan
        rows.append(dict(policy=policy,n_reviewed=t.rid.nunique(),gold_spans=ngold,
             proposed_spans=npred,matched_gold_spans=tp,span_precision=prec,span_recall=rec,
             span_f1=2*prec*rec/(prec+rec) if (prec+rec)>0 else np.nan))
    if presidio_engine is not None:
        prs=[]
        for rid in tqdm(reviewed.rid,desc='Presidio human gold'):
            text=str(allcases.loc[rid,'review_text'])
            annotations=gold[gold.rid==rid]
            gs=[(int(a.start),int(a.end),str(a.label)) for a in annotations.itertuples(index=False)]
            ps=[(int(z.start),int(z.end),str(z.entity_type))
                for z in presidio_engine.analyze(text=text,language='en')]
            tp,npred,ngold,_,_=span_quality(ps,gs)
            prs.append((tp,npred,ngold))
        ta,pa,ga=np.asarray(prs).sum(axis=0)
        prec=ta/pa if pa else np.nan;rec=ta/ga if ga else np.nan
        rows.append(dict(policy='presidio',n_reviewed=len(reviewed),gold_spans=ga,
          proposed_spans=pa,matched_gold_spans=ta,span_precision=prec,span_recall=rec,
          span_f1=2*prec*rec/(prec+rec) if (prec+rec)>0 else np.nan))
    human=pd.DataFrame(rows);human.to_csv(REPORT/'human_adjudicated_privacy_results.csv',index=False)
    print('Adjudicated real-review privacy evaluation:');print(human.round(4).to_string(index=False))
else:
    print('No completed *human* privacy gold + reviewed-ID register. Real-review precision/recall NOT computed.')

import torch
print('PyTorch:',torch.__version__)
HAS_GPU=torch.cuda.is_available()
print('CUDA available:',HAS_GPU,'GPU:',torch.cuda.get_device_name(0) if HAS_GPU else '(none)')
if RUN_TRANSFORMERS and not HAS_GPU:
    print('Enable a Colab T4/L4/A100 GPU. Transformer jobs cannot run on this CPU runtime.')
if RUN_TRANSFORMERS and HAS_GPU:
    from transformers import AutoTokenizer,AutoModelForSequenceClassification,DataCollatorWithPadding,get_linear_schedule_with_warmup
    from torch.utils.data import Dataset,DataLoader

if RUN_TRANSFORMERS and HAS_GPU:
    class RatingDataset(Dataset):
        def __init__(self,frame,task,policy,tokenizer):
            self.x=frame['text_'+policy].tolist()
            self.y=target(frame,task)- (1 if task=='rating5' else 0)
            self.tokenizer=tokenizer
        def __len__(self):return len(self.x)
        def __getitem__(self,i):
            entry=self.tokenizer(self.x[i],max_length=TRANSFORMER_MAX_TOKENS,truncation=True)
            entry['labels']=int(self.y[i]);return entry

    def strat_cap(frame,task,n,seed):
        if len(frame)<=n:return frame.reset_index(drop=True)
        # Fixed per-rating stratification is confined to training and validation.
        from sklearn.model_selection import train_test_split
        _,ix=train_test_split(np.arange(len(frame)),test_size=n,stratify=target(frame,task),random_state=seed)
        return frame.iloc[ix].reset_index(drop=True)

    def predict_network(model,loader,device,task):
        model.eval();y=[];pred=[];confidence=[]
        with torch.inference_mode():
            for batch in loader:
                truth=batch.pop('labels').numpy()
                logits=model(**{k:v.to(device) for k,v in batch.items()}).logits
                prob=logits.float().softmax(-1)
                conf,pr=prob.max(-1)
                pr=pr.cpu().numpy()
                if task=='rating5':truth=truth+1;pr=pr+1
                y.extend(truth);pred.extend(pr);confidence.extend(conf.cpu().numpy())
        return np.asarray(y),np.asarray(pred),np.asarray(confidence)

    def expected_calibration_error(y,pred,conf,n_bins=10):
        valid=np.isfinite(conf);y=y[valid];pred=pred[valid];conf=conf[valid]
        err=0.
        for lo,hi in zip(np.linspace(0,1,n_bins+1)[:-1],np.linspace(0,1,n_bins+1)[1:]):
            ix=(conf>=lo)&(conf<hi if hi<1 else conf<=hi)
            if ix.any():err+=ix.mean()*abs(np.mean(y[ix]==pred[ix])-np.mean(conf[ix]))
        return float(err)

    def set_repro_seed(seed):
        random.seed(seed);np.random.seed(seed)
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

    def train_transformer_job(model_id,task,policy,seed):
        set_repro_seed(seed)
        training=strat_cap(masked_parts[f'train_{BASE_SEED}'],task,TRANSFORMER_TRAIN_N,BASE_SEED+500)
        valid=strat_cap(masked_parts['validation'],task,TRANSFORMER_VAL_N,BASE_SEED+501)
        test_set=random_sample(masked_parts['test'],TRANSFORMER_TEST_N,BASE_SEED+502)
        tokenizer=AutoTokenizer.from_pretrained(model_id)
        collate=DataCollatorWithPadding(tokenizer,padding='longest',return_tensors='pt')
        def loader(df,shuffle):
            gen=torch.Generator();gen.manual_seed(seed)
            return DataLoader(RatingDataset(df,task,policy,tokenizer),batch_size=TRANSFORMER_BATCH,
                shuffle=shuffle,collate_fn=collate,num_workers=0,generator=gen)
        tr=loader(training,True);vl=loader(valid,False);te=loader(test_set,False)
        dev=torch.device('cuda')
        model=AutoModelForSequenceClassification.from_pretrained(model_id,
                    num_labels=5 if task=='rating5' else 3).to(dev)
        optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
        updates_per_epoch=math.ceil(len(tr)/TRANSFORMER_ACCUM)
        total_updates=updates_per_epoch*TRANSFORMER_EPOCHS
        scheduler=get_linear_schedule_with_warmup(optimizer,
                    num_warmup_steps=max(1,int(.1*total_updates)),num_training_steps=total_updates)
        scaler=torch.amp.GradScaler('cuda')
        best=-np.inf;best_epoch=None;best_weights=None;loss_log=[]
        for ep in range(1,TRANSFORMER_EPOCHS+1):
            model.train();optimizer.zero_grad(set_to_none=True)
            losses=[]
            for i,batch in enumerate(tqdm(tr,desc=f'{model_id} {task} {policy} seed {seed} / ep {ep}',leave=False)):
                labels=batch.pop('labels').to(dev)
                with torch.autocast('cuda',dtype=torch.float16):
                    logits=model(**{k:v.to(dev) for k,v in batch.items()}).logits
                    loss=torch.nn.functional.cross_entropy(logits,labels)
                scaler.scale(loss/TRANSFORMER_ACCUM).backward()
                losses.append(float(loss.detach().cpu()))
                if (i+1)%TRANSFORMER_ACCUM==0 or i+1==len(tr):
                    scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    scaler.step(optimizer);scaler.update();scheduler.step();optimizer.zero_grad(set_to_none=True)
            yv,pv,cv=predict_network(model,vl,dev,task)
            valf=f1_score(yv,pv,labels=labels_for(task),average='macro',zero_division=0)
            loss_log.append(dict(epoch=ep,train_loss=np.mean(losses),val_macro_f1=valf))
            print(' epoch',ep,'loss',round(np.mean(losses),4),'validation macroF1',round(valf,4))
            if valf>best:
                best=valf;best_epoch=ep
                best_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(best_weights)
        yt,pt,conf=predict_network(model,te,dev,task)
        met=score(yt,pt,task)
        met.update(ece10=expected_calibration_error(yt,pt,conf),n_train=len(training),
                   n_val=len(valid),n_test=len(test_set),validation_macro_f1=float(best),best_epoch=int(best_epoch))
        out=pd.DataFrame(dict(rid=test_set.rid,course_id=test_set.course_id,
                 true=yt,pred=pt,confidence=conf))
        del model,optimizer,scheduler,scaler,best_weights,tr,vl,te,tokenizer,collate
        gc.collect();torch.cuda.empty_cache()
        return out,met,loss_log

    def job_id(model,task,policy,seed):
        return re.sub('[^a-zA-Z0-9_-]','_',f'{model}__{task}__{policy}__seed{seed}')

    completed=0;pending=[]
    job_matrix=list(product(TRANSFORMER_MODELS,TRANSFORMER_TASKS,TRANSFORMER_POLICIES,TRANSFORMER_SEEDS))
    for model,task,policy,seed in job_matrix:
        name=job_id(model,task,policy,seed)
        csvp=JOBS/f'{name}_preds.csv';jsonp=JOBS/f'{name}_metrics.json'
        if csvp.exists() and jsonp.exists():
            continue
        if completed>=GPU_JOBS_PER_SESSION:
            pending.append(name);continue
        print(f'GPU job {completed+1}/{GPU_JOBS_PER_SESSION}: {name}')
        try:
            pp,met,logs=train_transformer_job(model,task,policy,seed)
            meta=dict(model=model,task=task,policy=policy,seed=seed,metrics=met,epoch_log=logs)
            # Write both files atomically to avoid half-written resumable jobs.
            tmp=csvp.with_suffix('.tmp');pp.to_csv(tmp,index=False);tmp.replace(csvp)
            tmp=jsonp.with_suffix('.tmp');tmp.write_text(json.dumps(meta,indent=2));tmp.replace(jsonp)
            completed+=1
        except Exception as exc:
            print('Job failed; no completed-job marker written:',name,repr(exc))
            raise
    done=sum((JOBS/f'{job_id(m,t,p,s)}_metrics.json').exists() and
            (JOBS/f'{job_id(m,t,p,s)}_preds.csv').exists() for m,t,p,s in job_matrix)
    print(f'Completed transformer jobs: {done}/{len(job_matrix)}; remaining: {len(job_matrix)-done}')
    if done<len(job_matrix): print('Rerun this GPU cell (or reconnect to Drive in a later Colab session) to complete the pending jobs.')
else:
    print('GPU jobs not run: RUN_TRANSFORMERS=False or CUDA unavailable.')

job_metas=[]
for jf in sorted(JOBS.glob('*_metrics.json')):
    item=json.loads(jf.read_text())
    job_metas.append(dict(model=item['model'],task=item['task'],policy=item['policy'],
        seed=item['seed'],**item['metrics']))
if job_metas:
    transf=pd.DataFrame(job_metas).sort_values(['model','task','policy','seed'])
    transf.to_csv(REPORT/'transformer_metrics.csv',index=False)
    print(transf[['model','task','policy','seed','best_epoch','macro_f1','balanced_accuracy','ece10']].round(4).to_string(index=False))
    paired=[]
    for model,task,seed in product(TRANSFORMER_MODELS,TRANSFORMER_TASKS,TRANSFORMER_SEEDS):
        def pfile(pol):
            name=re.sub('[^a-zA-Z0-9_-]','_',f'{model}__{task}__{pol}__seed{seed}')
            return JOBS/f'{name}_preds.csv'
        if not pfile('raw').exists() or not pfile('ner_strict').exists():continue
        a=pd.read_csv(pfile('raw')).set_index('rid').sort_index()
        b=pd.read_csv(pfile('ner_strict')).set_index('rid').loc[a.index]
        assert np.array_equal(a.true,b.true)
        for method,group in [('row',None),('course',a.course_id.to_numpy())]:
            met=paired_boot_delta(a.true.to_numpy(),a.pred.to_numpy(),b.pred.to_numpy(),task,
                         group=group,seed=seed+1000)
            paired.append(dict(model=model,task=task,seed=seed,policy='ner_strict',
                      resampling_unit=method,**met))
    if paired:
        tpaired=pd.DataFrame(paired);tpaired.to_csv(REPORT/'transformer_paired_ci.csv',index=False)
        print('Transformer paired differences:');print(tpaired.round(4).to_string(index=False))
else:
    print('No completed transformer jobs yet. Results are not invented.')

# Completeness is explicit. Running CPU cells cannot magically complete GPU or human evaluation.
expected_jobs=[re.sub('[^a-zA-Z0-9_-]','_',f'{m}__{t}__{p}__seed{s}')
  for m,t,p,s in product(TRANSFORMER_MODELS,TRANSFORMER_TASKS,TRANSFORMER_POLICIES,TRANSFORMER_SEEDS)]
finished_jobs=[j for j in expected_jobs if (JOBS/f'{j}_metrics.json').exists() and (JOBS/f'{j}_preds.csv').exists()]
required_cpu=['dataset_audit.json','cohort_counts.csv','redaction_activity_not_privacy_accuracy.csv',
 'classical_metrics.csv','paired_ci_classical.csv','training_prevalence_ablation.csv',
 'anonymization_dose_response.csv','cross_policy_shift.csv','typo_stress.csv',
 'subgroup_diagnostics.csv','course_group_diagnostics.csv','unseen_course_results.csv',
 'synthetic_privacy_performance.csv','textblob_polarity_drift.csv']
if RUN_PII_OBFUSCATION_STRESS:required_cpu.append('privacy_adversarial_robustness.csv')
if RUN_PRESIDIO:required_cpu.append('presidio_synthetic_privacy_results.csv')
missing_cpu=[f for f in required_cpu if not (REPORT/f).exists()]
human_available=(REPORT/'human_adjudicated_privacy_results.csv').exists()
status={'study_version':'v2_2026_11','smoke_test_only':SMOKE_TEST_MODE,
 'dataset_zip_sha256':hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest(),
 'cpu_required_total':len(required_cpu),'cpu_missing':missing_cpu,
 'transformer_job_expected':len(expected_jobs),'transformer_job_completed':len(finished_jobs),
 'transformer_job_pending':[j for j in expected_jobs if j not in finished_jobs],
 'human_real_pii_evaluation_complete':human_available,
 'scientific_submission_ready':not SMOKE_TEST_MODE and not missing_cpu and
    len(finished_jobs)==len(expected_jobs) and human_available,
 'important':'Synthetic PII is NOT real-review PII evaluation. Reporting depends on gold-standard annotation.'}
(REPORT/'completion_manifest.json').write_text(json.dumps(status,indent=2))
version_data=dict(python=sys.version,platform=platform.platform(),
  pandas=pd.__version__,numpy=np.__version__,sklearn=__import__('sklearn').__version__,
  spacy=spacy.__version__,torch=torch.__version__)
try:version_data['transformers']=__import__('transformers').__version__
except ImportError:version_data['transformers']='not installed'
(REPORT/'software_versions.json').write_text(json.dumps(version_data,indent=2))

# ZIP filename is stable, but the contents are tied to a hash-qualified experiment directory.
zip_dst=ROOT/'chrysa_journal_results_v2.zip'
with zipfile.ZipFile(zip_dst,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for file in sorted(REPORT.rglob('*')):
        if file.is_file():z.write(file,arcname=str(file.relative_to(REPORT)))
print('Results ZIP:',zip_dst)
print('CPU missing:',len(missing_cpu),'| Transformer:',len(finished_jobs),'/',len(expected_jobs),
      '| Real-human privacy gold:',human_available)
print('Scientific paper evidence complete:',status['scientific_submission_ready'])
if AUTO_DOWNLOAD_ZIP and IN_COLAB:
    from google.colab import files
    files.download(str(zip_dst))
