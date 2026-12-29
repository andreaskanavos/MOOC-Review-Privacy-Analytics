# Beyond Text Masking in Privacy-Preserving MOOC Review Analytics

Chrysanthi Vasileiou and Andreas Kanavos  
Department of Informatics, Ionian University, Corfu, Greece

**Journal:** [Future Internet](https://www.mdpi.com/journal/futureinternet) (MDPI)  
**Special Issue:** [AI and Machine Learning in Intelligent Systems](https://www.mdpi.com/journal/futureinternet/special_issues/S7UZ558I10)

## Overview

This repository provides the experimental source code and supporting reproducibility materials for the investigation of text de-identification in MOOC review analytics. The experimental framework examines the effects of regular-expression masking and named entity recognition on predictive utility, sentiment stability, robustness, and residual privacy risks using Coursera reviews.

## Repository Structure

| Directory | Description |
| --- | --- |
| `code/` | Experimental notebooks and Python implementations |
| `benchmarks/` | Constructed synthetic benchmark for sensitive-information detection |

## Experimental Workflows

| File | Description |
| --- | --- |
| `00_Experiment_Pipeline.ipynb` | Text preprocessing, de-identification policies, classical and transformer-based rating prediction, sentiment analysis, robustness, and privacy evaluation. |
| `01_Transformer_Classification.ipynb` | DistilBERT and RoBERTa rating prediction across four de-identification policies, three training seeds and two training-cohort sizes. |
| `02_Statistical_and_Metadata_Analysis.ipynb` | Full-cohort sentiment stability, entity and placeholder analysis, common-cohort comparisons, seed variability, paired statistical inference with Holm correction, ordinal metrics, robustness, cross-course sensitivity and metadata equivalence-class sizes. |
| `03_Synthetic_Privacy_Evaluation.ipynb` | Sensitive-information detection under standard and challenging synthetic conditions, including span-boundary and token-level evaluation. |
| `04_External_Privacy_Evaluation.ipynb` | External evaluation on the official Text Anonymization Benchmark (TAB) test split using token-level and exact-mention scores. |
| `metadata_risk.py` | Metadata uniqueness and linkability analysis. |
| `training_distribution_analysis.py` | Matched-size class-aware and natural-prevalence training comparisons. |
| `annotation_sampling.py` | Sampling procedures for independent sensitive-information annotation. |

## Data and Reproducibility

The experimental workflows use [Course Reviews on Coursera](https://www.kaggle.com/datasets/imuhammad/course-reviews-on-coursera). The notebooks specify the preprocessing procedures, deterministic partitions, random seeds, model configurations, dependencies and evaluation metrics. File checksums and cohort checks verify the experimental inputs. The constructed synthetic benchmark is included in `benchmarks/`. The external workflow retrieves the official [Text Anonymization Benchmark (TAB)](https://github.com/NorskRegnesentral/text-anonymization-benchmark) and its evaluation implementation.

### Execution

1. Run `code/00_Experiment_Pipeline.ipynb` using the Coursera source data to reproduce the original experimental archive.
2. Run `code/01_Transformer_Classification.ipynb` in a GPU-enabled Jupyter environment with the extracted Coursera dataset. Set `MOOC_DATA_DIR` and `MOOC_OUTPUT_DIR` to configure the input and output directories. The notebook supports resuming completed configurations.
3. Run `code/02_Statistical_and_Metadata_Analysis.ipynb` from the repository root with the original `Coursera_courses.zip` and `chrysa_journal_results_v2.zip` in a local `data/` directory. The environment variables `MOOC_DATA_DIR` and `MOOC_OUTPUT_DIR` allow alternative input and output locations.
4. Run `code/03_Synthetic_Privacy_Evaluation.ipynb` and `code/04_External_Privacy_Evaluation.ipynb` for the synthetic and external privacy evaluations.

The notebooks contain the dependency installation and configuration cells. Use the same software versions and input data when reproducing comparisons.

Individual review records, reviewer identifiers, private annotations, and review-level model predictions are excluded to protect personal information.

## Citation

Chrysanthi Vasileiou and Andreas Kanavos. *Beyond Text Masking in Privacy-Preserving MOOC Review Analytics*. Research manuscript.
