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
| `benchmarks/` | Constructed standard and challenging synthetic benchmarks for sensitive-information detection |
| `code/` | Experimental notebooks and Python implementations |
| `results/` | Aggregate predictive-utility and privacy-evaluation results, with experimental provenance |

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
| `transformer_result_analysis.py` | Independent metric recomputation, seed-level aggregation and paired course-cluster bootstrap intervals from locally generated prediction archives. |

## Data and Reproducibility

The experimental workflows use [Course Reviews on Coursera](https://www.kaggle.com/datasets/imuhammad/course-reviews-on-coursera). The notebooks specify the preprocessing procedures, deterministic partitions, random seeds, model configurations, dependencies and evaluation metrics. File checksums and cohort checks verify the experimental inputs. The standard and challenging constructed synthetic benchmarks are included in `benchmarks/`. The external workflow retrieves the official [Text Anonymization Benchmark (TAB)](https://github.com/NorskRegnesentral/text-anonymization-benchmark) and its evaluation implementation.

### Execution

1. Run `code/00_Experiment_Pipeline.ipynb` with `Coursera_courses.zip` in the local `data/` directory to reproduce the original experimental archive. Set `MOOC_DATA_DIR` and `MOOC_OUTPUT_DIR` to use alternative locations.
2. Run `code/01_Transformer_Classification.ipynb` in a GPU-enabled Jupyter environment with the extracted Coursera dataset. Set `MOOC_DATA_DIR` and `MOOC_OUTPUT_DIR` to configure the input and output directories. The notebook supports resuming completed configurations and evaluates all four policies by default.
3. Run `code/02_Statistical_and_Metadata_Analysis.ipynb` from the repository root with the original `Coursera_courses.zip` and `chrysa_journal_results_v2.zip` in a local `data/` directory. The environment variables `MOOC_DATA_DIR` and `MOOC_OUTPUT_DIR` allow alternative input and output locations.
4. Run `code/03_Synthetic_Privacy_Evaluation.ipynb` and `code/04_External_Privacy_Evaluation.ipynb` for the synthetic and external privacy evaluations.

The notebooks contain the dependency installation and configuration cells. Use the same software versions and input data when reproducing comparisons. To reproduce the aggregate transformer tables from the locally generated 60-run archive, execute:

```bash
python code/transformer_result_analysis.py /path/to/MOOC_Transformer_Results_PRIVATE.zip --output transformer_aggregates
```

The script also accepts the original 24-run archive and the 36-run supplementary archive as two positional arguments. It validates the run matrix and matching test observations, recomputes evaluation metrics, reports sample standard deviations across seeds, and computes paired macro-F1 intervals using 10,000 course-cluster bootstrap replicates.

## Experimental Results

| Directory | Contents |
| --- | --- |
| [`results/transformers/`](results/transformers/) | Metrics for all 60 training runs, seed summaries, paired macro-F1 confidence intervals, cohort distributions and configuration provenance. |
| [`results/classical/`](results/classical/) | Common-cohort results, majority baselines, seed variability, paired statistical comparisons and sensitivity analyses. |
| [`results/privacy/`](results/privacy/) | Synthetic and TAB evaluation, entity-type and generic-term masking activity, sentiment stability and metadata equivalence-class sizes. |

Transformer results comprise 48 configurations across two architectures, two prediction tasks, four policies and three seeds at the 12,000-review training size, plus 12 RoBERTa configurations at the 22,680-review training size. Original and supplementary runs used different software environments; the respective configurations are recorded in [`provenance.json`](results/transformers/provenance.json). Course-cluster intervals are conditional on the fitted seeds and are reported without multiplicity adjustment.

Individual review records, reviewer identifiers, private annotations, review-level model predictions and trained model checkpoints are excluded. Results are provided solely at aggregate level; models and partitions can be reconstructed locally using the experimental workflows.

## Citation

Chrysanthi Vasileiou and Andreas Kanavos. *Beyond Text Masking in Privacy-Preserving MOOC Review Analytics*. Research manuscript.
