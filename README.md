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
| `notebooks/` | Experimental pipelines and evaluation workflows |
| `src/` | Python implementations and supplementary analytical procedures |
| `benchmarks/` | Constructed synthetic benchmark for sensitive-information detection |

## Experimental Workflows

| Notebook | Description |
| --- | --- |
| `00_Experiment_Pipeline.ipynb` | Text preprocessing, de-identification policies, classical and transformer-based rating prediction, sentiment analysis, robustness, and privacy evaluation. |
| `01_Transformer_Classification.ipynb` | Comparative transformer-based rating prediction using DistilBERT and RoBERTa across text de-identification policies and training configurations. |
| `02_Statistical_and_Metadata_Analysis.ipynb` | Sentiment stability, entity-level masking analysis, classification baselines, statistical comparisons, and metadata linkability. |
| `03_Synthetic_Privacy_Evaluation.ipynb` | Sensitive-information detection under standard and challenging synthetic conditions, including span-boundary and token-level evaluation. |

## Data and Reproducibility

The experimental workflows use the publicly available Coursera dataset. The notebooks define the preprocessing procedures, deterministic data partitions, random seeds, model configurations, and evaluation metrics. The constructed synthetic benchmark is included in the repository.

Individual review records, reviewer identifiers, private annotations, and review-level model predictions are excluded to protect personal information.

## Citation

Chrysanthi Vasileiou and Andreas Kanavos. *Beyond Text Masking in Privacy-Preserving MOOC Review Analytics*. **Future Internet**, Special Issue: *AI and Machine Learning in Intelligent Systems*.
