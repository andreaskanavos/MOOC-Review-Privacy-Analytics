"""Prepare an independently reviewable real Coursera review-text PII annotation batch.

Privacy warning: the resulting private ZIP contains unmasked source review text.
Never distribute publicly. Reviewers annotate from blinded excerpts, selection
strata are saved privately separately, and no automatic detector output is shown.
"""
import re,zipfile,io,json
from pathlib import Path
import pandas as pd
import numpy as np
P=Path('/mnt/data');SRC=P/'Coursera_courses.zip';OUT=P/'Chrysa_Private_PII_Annotation_Packet'
OUT.mkdir(exist_ok=True)
with zipfile.ZipFile(SRC) as z,z.open('Coursera_reviews.csv') as f:
    df=pd.read_csv(f)
df=df.drop_duplicates().dropna(subset=['reviews','rating','course_id']).copy()
df['review_text']=df['reviews'].astype(str).str.strip()
df=df[df.review_text.ne('')].reset_index(drop=True)
df['rid']=np.arange(len(df),dtype='int64')
assert len(df)==519885
pats=[('EMAIL',re.compile(r'(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}(?!\w)')),
      ('URL',re.compile(r'\b(?:https?://|www\.)[^\s<>]+',re.I)),
      ('PHONE',re.compile(r'(?<!\w)(?:\+?\d[\d.()\- ]{7,}\d)(?!\w)'))]
def has_candidate(text):
    for lab,pat in pats:
        for match in pat.finditer(text):
            if lab=='PHONE' and not 10<=sum(c.isdigit() for c in match.group())<=15:continue
            return True
    return False
cand=df.review_text.map(has_candidate)
random_part=df.sample(n=500,random_state=20261114)
enriched_pool=df.loc[cand & ~df.rid.isin(random_part.rid)]
enriched=enriched_pool.sample(n=300,random_state=20261115)
s=pd.concat([random_part.assign(sample_source='probability_sample'),enriched.assign(sample_source='regex_enriched')],ignore_index=True).sample(frac=1,random_state=20261116).reset_index(drop=True)
assert len(s)==800 and s.rid.is_unique
s[['rid','review_text']].to_csv(OUT/'BLIND_800_reviews_for_each_annotator_PRIVATE.csv',index=False)
s[['rid','sample_source']].to_csv(OUT/'PRIVATE_sampling_strata_key.csv',index=False)
s[['rid']].to_csv(OUT/'reviewed_ids_TEMPLATE_not_yet_verified.csv',index=False)
pd.DataFrame(columns=['rid','start','end','label']).to_csv(OUT/'annotator_A_spans_TEMPLATE.csv',index=False)
pd.DataFrame(columns=['rid','start','end','label']).to_csv(OUT/'annotator_B_spans_TEMPLATE.csv',index=False)
notes='''# Chrysa — Private PII Annotation Study (800 reviews)

**PRIVATE — contains original review text. Do not publish or share publicly.**

## Sampling design

- **500 probability-sampled deduplicated reviews** from the entire eligible review corpus.
- **300 disjoint reviews enriched for email/URL/phone regex candidates**, drawn from the remaining rows.
- Reviews are shuffled and blinded so annotators should **not** be given the sampling-strata key.
- This is a deliberate two-stratum design, not a representative random sample of 800. Report precision/recall separately for strata or with appropriate inclusion-probability weights. Population prevalence must be assessed from the probability sample only.
- Source identifiers `rid` reflect the frozen deduplicated source ordering; text offsets count Python Unicode characters from the exact `review_text` field.

## Independent review

1. Give the `BLIND_800_reviews_for_each_annotator_PRIVATE.csv` file to **two independent human annotators**. They must not see predictions from any detector or each other's annotations.
2. Each annotator must inspect all 800 reviews including those with no sensitive spans. If a review has no sensitive data, that `rid` should have **no row in the span template**.
3. For each sensitive mention, add one row in the separate `annotator_A_spans_TEMPLATE.csv` / `annotator_B_spans_TEMPLATE.csv`: `rid,start,end,label`. Count `start` zero-based inclusive and `end` zero-based exclusive. The corresponding substring `review_text[start:end]` should be exactly the sensitive mention.
4. Recommend labels: PERSON, EMAIL, PHONE, ADDRESS, IDENTIFIER, USERNAME, LOCATION, ORGANIZATION (when identifiable/sensitive in context), and OTHER. Agree on the inclusion rules before annotating. **Do not automatically mark every university, course name, or public instructor as sensitive personal data.**
5. Compare annotator agreements, reconcile discrepancies by adjudication, and retain both the individual and final gold files for research audit. Report per-type support; do not make precise estimates for entity types with very small gold counts.
6. After all reviews are inspected, complete a copy of the `reviewed_ids_TEMPLATE_not_yet_verified.csv` roster. Its presence in this package does NOT establish that anyone has reviewed the data.
7. Do not upload this package to GitHub, public repositories, or an unapproved third-party service. Avoid publishing raw sensitive excerpts.

## Scientific limits

- Synthetic and regex-identified matches are not substitute gold annotations.
- Compare redaction methods on *exact* span boundaries and span coverage, and separately record over-redaction. The existing notebook's scoring may reward overly broad overlap, so add strict matching.
- The **reviewer display names and review dates** in the original source are outside these text-only annotations and require a separate record-level privacy analysis.
'''
(OUT/'README_PRIVATE_Annotation_Protocol.md').write_text(notes)
manifest=dict(eligible_reviews=len(df),blind_reviews=len(s),random_n=len(random_part),regex_enriched_n=len(enriched),regex_candidates_in_population=int(cand.sum()),reviewed_by_humans=False)
(OUT/'PRIVATE_sampling_manifest.json').write_text(json.dumps(manifest,indent=2))
zip_path=P/'Chrysa_Private_PII_Annotation_Packet.zip'
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as zipf:
    for file in sorted(OUT.iterdir()):zipf.write(file,arcname=file.name)
print(zip_path, zip_path.stat().st_size,manifest)
