"""Metadata uniqueness sensitivity: cohort-level, not person re-identification.
Uses only local source data; exports aggregate statistics and no personal identifiers.
"""
import json,zipfile,time
from pathlib import Path
import numpy as np
import pandas as pd
SRC=Path('/mnt/data/Coursera_courses.zip');OUT=Path('/mnt/data/Chrysa_New_CPU_Experiments')
with zipfile.ZipFile(SRC) as z,z.open('Coursera_reviews.csv') as f: df=pd.read_csv(f)
df=df.drop_duplicates().dropna(subset=['reviews','rating','course_id'])
df=df[df.reviews.astype(str).str.strip().ne('')].copy()
assert len(df)==519885
full_len=len(df)
parsed=pd.to_datetime(df.date_reviews,format='%b %d, %Y',errors='coerce')
assert parsed.notna().all()
df['review_day']=parsed.dt.strftime('%Y-%m-%d')
df['review_month']=parsed.dt.strftime('%Y-%m')
df['review_year']=parsed.dt.strftime('%Y')
name_counts=df.reviewers.value_counts(dropna=False)
agg=dict(n_eligible_records=full_len,nonblank_reviewer_display_fraction=float(df.reviewers.notna().mean() & df.reviewers.astype(str).str.strip().ne('').mean()) if False else float((df.reviewers.notna() & df.reviewers.astype(str).str.strip().ne('')).mean()),
 distinct_reviewer_strings=int(df.reviewers.nunique()),
 fraction_records_with_reviewer_string_appearing_once=float(df.reviewers.map(name_counts).eq(1).mean()),
 frac_parsable_review_dates=float(parsed.notna().mean()),
 remark='Reviewers are display strings, not independently verified people; group uniqueness is not actual re-identification risk.')
rows=[]
scenarios=[('reviewer + course + day', ['reviewers','course_id','review_day']),
           ('course + day', ['course_id','review_day']),
           ('course + month', ['course_id','review_month']),
           ('course + year', ['course_id','review_year']),
           ('course + day + star', ['course_id','review_day','rating']),
           ('course + month + star', ['course_id','review_month','rating']),
           ('course + year + star', ['course_id','review_year','rating']),
           ('course only', ['course_id'])]
for label,cols in scenarios:
    sizes=df.groupby(cols,dropna=False).size().rename('group_size')
    # The weighting is by RECORD rather than number of distinct groups.
    singleton_frac=float(sizes[sizes.eq(1)].sum()/len(df))
    klt5_frac=float(sizes[sizes.lt(5)].sum()/len(df))
    rows.append(dict(scenario=label,n_records=len(df),n_distinct_metadata_groups=len(sizes),
     singleton_record_fraction=singleton_frac,records_in_groups_size_lt5_fraction=klt5_frac,
     median_group_size_unweighted=float(sizes.median()),mean_group_size_record_weighted=float((sizes*sizes).sum()/len(df)),
     caution='Does not include unique review text; not a proof of anonymity or a direct reidentification attack.'))
(OUT/'Metadata_Exposure_Summary.json').write_text(json.dumps(agg,indent=2))
pd.DataFrame(rows).to_csv(OUT/'Metadata_Uniqueness_Sensitivity.csv',index=False)
print(json.dumps(agg,indent=2));print(pd.DataFrame(rows).to_string(index=False))
