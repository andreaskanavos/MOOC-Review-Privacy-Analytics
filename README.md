# Beyond Text Masking in Privacy-Preserving MOOC Review Analytics

Chrysanthi Vasileiou and Andreas Kanavos — Department of Informatics, Ionian University, Greece.

Reproducibility material for the study of de-identification and predictive utility on Coursera review text. The original experiment code and revision notebooks are separated deliberately. Revision notebooks have not yet produced new empirical results.

## Run in Google Colab

Download the original Coursera dataset archive (`Coursera_courses.zip`) from its public source and place it in the root of your Google Drive (MyDrive). The revision notebooks check its SHA-256 and reproduce the original deterministic split. Do not upload review data or result archives to this repository.

| Notebook | Runtime | Purpose |
| --- | --- | --- |
| [00 Original experiments](https://colab.research.google.com/github/andreaskanavos/MOOC-Review-Privacy-Analytics/blob/main/notebooks/00_Original_Experiments.ipynb) | GPU | Archived original experiment pipeline; not needed to repeat the manuscript results. |
| [01 Revision transformers](https://colab.research.google.com/github/andreaskanavos/MOOC-Review-Privacy-Analytics/blob/main/notebooks/01_Revision_Transformers_GPU.ipynb) | GPU | 24 missing jobs: 2 architectures × 2 tasks × Basic NER/Regex × 3 seeds. If masking counts drift, select all_policies (48 jobs); larger_training runs 12 additional RoBERTa jobs with 22,680 training reviews. |
| [02 Revision CPU diagnostics](https://colab.research.google.com/github/andreaskanavos/MOOC-Review-Privacy-Analytics/blob/main/notebooks/02_Revision_CPU_Diagnostics.ipynb) | CPU | Full-test TextBlob, entity types, reviewer-string overlap, majority baselines, equivalence-class sizes and classical paired course-cluster inference (requires original results ZIP for inference). |
| [03 Revision synthetic privacy](https://colab.research.google.com/github/andreaskanavos/MOOC-Review-Privacy-Analytics/blob/main/notebooks/03_Revision_Synthetic_Privacy.ipynb) | CPU | Original and harder synthetic cases, containment/exact-boundary/token-overlap metrics. No real review data required. |

The default GPU experiment is resumable at completed-job granularity via Drive; rerun the notebook after a runtime disconnect. It compares test cohort hashes and masking counts with archived runs; matching counts alone do not prove identical individual spans. Original and revision environments are recorded separately. New Colab notebooks have been syntax checked; GPU training and Colab dependency installation still require execution.

## Repository structure

- `notebooks/`: executable Colab workflows.
- `src/`: original Python code and independent follow-up methods (some scripts require local path configuration).
- `benchmarks/`: constructed synthetic benchmark only; generated from templates, no real review data.

The code reconstructs split membership locally from the dataset rather than exposing review identifiers. The source archive checksum is checked by the revision notebooks. Private review text, reviewer identifiers, annotation packets, model predictions linked to individual records and original result archives are excluded. Aggregate results are not part of this initial code release. The synthetic benchmark is not an estimate of real-world PII detection performance. Independent annotations and external benchmark evaluation are separate pending revision work.

## Citation

Chrysanthi Vasileiou and Andreas Kanavos. *Beyond Text Masking in Privacy-Preserving MOOC Review Analytics*. Manuscript under revision.
