# Multi-Label Harmful Language Detection Using Transformers and BiLSTM

## 1. Project Overview

This project investigates the detection and classification of harmful language in social media text using deep learning and transformer-based architectures.

The system uses a multi-label classification approach to identify three categories of harmful language in individual posts. It evaluates pretrained transformer models, a recurrent neural network baseline, and a hybrid ensemble combining transformer and BiLSTM predictions.

The primary objective is to compare these architectures and investigate whether combining contextual representations from transformers with sequential linguistic features from a BiLSTM improves classification performance.

**Institution:** Effat University, College of Engineering  
**Course:** CS4085 – Deep Learning  
**Supervisor:** Dr. Naila Marir

## 2. Research Objectives

The project focuses on the following objectives:

- Evaluate transformer-based models for multi-label harmful-language classification.
- Compare RoBERTa and HateBERT performance.
- Investigate the contribution of ensemble learning through probability averaging.
- Implement a BiLSTM baseline using pretrained FastText embeddings.
- Evaluate a hybrid architecture combining transformer and BiLSTM predictions.
- Examine the effect of class imbalance on minority-label detection.
- Assess model performance using per-label metrics and exact-match accuracy.

## 3. Models and Experiments

The project includes three implementation stages.

| Experiment | Description | Repository |
|---|---|---|
| M0 | Initial baseline implementation | [M0/M1 Repository](https://github.com/13-1550/projNLP) |
| M1 | Intermediate implementation | [M0/M1 Repository](https://github.com/13-1550/Cyber-bullying-detection-bigData) |
| M2 | Final transformer and BiLSTM implementation | Current repository |

### Models evaluated in M2

**1. BiLSTM + FastText**

A bidirectional LSTM model using pretrained 300-dimensional FastText embeddings. It was evaluated on Human Degradation (HD) and Vulgar/Offensive Language (VO).

**2. RoBERTa Ensemble**

An ensemble of three independently trained RoBERTa models. Predictions were averaged across random seeds.

**3. HateBERT Ensemble**

An ensemble of five independently trained HateBERT models. Predictions were averaged to improve prediction stability.

**4. RoBERTa + HateBERT**

A soft-voting ensemble combining the averaged predictions of RoBERTa and HateBERT using equal weights.

**5. Final Hybrid Ensemble**

Combines transformer and BiLSTM predictions for HD and VO. Calls to Violence (CV) predictions are obtained exclusively from the transformer ensemble.

## 4. Dataset

### Gab Hate Corpus (GHC)

The project uses the Gab Hate Corpus as its primary dataset.

- **Dataset:** [Gab Hate Corpus (GHC)](https://osf.io/edua3/)
- **Total cleaned samples:** 21,952
- **Task:** Multi-label classification
- **Number of labels:** 3

### Classification Labels

| Label | Description | Positive Samples | Percentage |
|---|---|---:|---:|
| HD | Human Degradation | 1,854 | 8.45% |
| CV | Calls to Violence | 131 | 0.60% |
| VO | Vulgar/Offensive Language | 1,376 | 6.27% |

Each post can be assigned multiple labels independently.

### Data Splitting

The dataset was divided using iterative multi-label stratification.

| Partition | Samples | Percentage |
|---|---:|---:|
| Training | 17,560 | 80% |
| Validation | 2,196 | 10% |
| Testing | 2,196 | 10% |
| **Total** | **21,952** | **100%** |

A fixed random state of 42 was used to support reproducibility.

### Preprocessing

The preprocessing pipeline included:

- Removing missing and empty text entries.
- Normalizing whitespace and trimming trailing spaces.
- Identifying duplicate posts.
- Removing records with conflicting labels.
- Retaining one occurrence of each remaining exact duplicate.
- Converting target labels into numerical binary values.

HateXplain was used as a supplementary external evaluation resource rather than being merged with GHC, because its annotation categories do not directly correspond to the three GHC labels.

## 5. Repository Structure

```text
CS4085_FP_CB_TransformersxBiLSTM_FW/
│
├── README.md
├── requirements.txt
│
├── Notebook/
│   └── CyberBullying_detection_CS4085 (6).ipynb
│
├── src/
│   └── [Python source files]
│
├── results/
│   ├── hatexplain_full_ensemble_comparison.csv
│   ├── hatexplain_full_ensemble_results.csv
|   ├── hx_full_ensemble_predictions.npy
|   └── hx_full_ensemble_probs.npy
│
├── figures/
│   ├── confusion_matrices/
│   └── performance_comparison/
│
└── configs/
    └── [Model configuration files]
```

The M0 and M1 implementations are maintained separately and can be accessed through the repository link in Section 3.

## 6. Installation and Requirements

### Prerequisites

- Python 3.10 or a compatible version.
- Git.
- pip.
- A compatible environment for running the selected deep learning frameworks.

### Clone the Repository

```bash
git clone [YOUR_M2_REPOSITORY_URL](https://github.com/13-1550/CS4085_FP_CB_TransformersxBiLSTM_FW
cd CS4085_FP_CB_TransformersxBiLSTM_FW
```

### Create a Virtual Environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## 7. Running the Project

1. Clone the repository.
2. Install the required dependencies.
3. Download the Gab Hate Corpus from the dataset source.
4. Place the dataset in the location expected by the notebook or update the dataset path in the configuration.
5. Open the M2 notebook in Jupyter Notebook, JupyterLab, or Google Colab.
6. Follow the notebook cells in their intended execution order.
7. Review the generated evaluation metrics and figures.

**Main implementation:** `notebooks/M2_Final_Model.ipynb`

The exact notebook filename and dataset path should be updated to match the files in this repository.

Pretrained transformer checkpoints are loaded using their respective model identifiers:

- RoBERTa: `roberta-base`
- HateBERT: `GroNLP/hateBERT`

## 8. Results and Evaluation

Models were evaluated using per-label precision, recall, and F1-score, together with exact-match accuracy.

### Model Comparison

| Model | CV F1 | HD F1 | VO F1 | Exact-Match Accuracy |
|---|---:|---:|---:|---:|
| BiLSTM + FastText* | — | 0.474 | 0.532 | 0.847 |
| RoBERTa (3 seeds) | 0.217 | 0.547 | 0.574 | 0.851 |
| HateBERT (5 seeds) | 0.214 | 0.584 | 0.580 | 0.870 |
| RoBERTa + HateBERT | 0.250 | 0.567 | 0.592 | 0.870 |
| Final Hybrid Ensemble | **0.250** | 0.571 | **0.593** | **0.881** |

*The BiLSTM baseline was evaluated on HD and VO only. Its exact-match accuracy is therefore not directly comparable to the three-label models.*

### Key Findings

- The final hybrid ensemble achieved the highest reported exact-match accuracy of 0.881.
- The final hybrid ensemble achieved the highest F1-score for CV and VO among the evaluated configurations.
- HateBERT achieved the highest HD F1-score of 0.584 in the model comparison.
- Combining transformer predictions with BiLSTM predictions improved some metrics but did not consistently improve every label.
- CV remained the most challenging category because of its severe class imbalance.

### External Evaluation

The system was additionally evaluated using HateXplain and 12 manually constructed synthetic examples.

The HateXplain evaluation was exploratory because its annotation categories differ from GHC. It was therefore used to examine prediction patterns rather than calculate directly comparable classification metrics.

The external evaluation did not establish a consistent improvement from adding the BiLSTM component.

## 9. Reproducibility

The following experimental settings were used:

| Parameter | Configuration |
|---|---|
| Dataset | Gab Hate Corpus |
| Random state | 42 |
| Data split | 80% / 10% / 10% |
| Classification | Multi-label |
| Transformer maximum sequence length | 96 tokens |
| BiLSTM vocabulary size | 35,500 |
| BiLSTM maximum sequence length | 72 tokens |
| FastText embedding dimension | 300 |
| Transformer batch size | 32 |
| Transformer learning rate | 2 × 10⁻⁵ |
| Transformer epochs | 3 |
| BiLSTM learning rate | 0.0005 |

### Ensemble Configuration

- RoBERTa predictions were averaged across three random-seed runs.
- HateBERT predictions were averaged across five random-seed runs.
- RoBERTa and HateBERT predictions were combined using equal-weight probability averaging.
- The final hybrid configuration combined transformer and BiLSTM predictions for HD and VO.
- CV predictions were obtained from the transformer ensemble only.
- Classification thresholds and ensemble weights were selected using validation data.

The held-out test partition was reserved for final evaluation and was not used for threshold optimization.

## 10. Limitations

The project has several limitations:

1. **Class imbalance:** Calls to Violence has only 131 positive samples, making it difficult for the models to learn reliable patterns for this category.

2. **Limited contextual understanding:** The system evaluates individual posts rather than complete conversations. It cannot reliably establish repetition, power imbalance, or relationships between participants.

3. **Implicit language:** Sarcasm, coded expressions, indirect aggression, and quoted abusive language remain challenging to classify.

4. **Dataset generalization:** The experiments primarily rely on GHC. Generalization to other platforms, languages, and dialects has not been established.

5. **External evaluation constraints:** HateXplain uses a different annotation taxonomy. Its evaluation provides exploratory insights rather than directly comparable classification performance.

6. **Classification errors:** The system may produce false positives for criticism, counterspeech, or discussions that quote offensive language, as well as false negatives for implicit abuse.

7. **Deployment requirements:** Further evaluation is needed for inference latency, memory usage, model size, probability calibration, and computational requirements.

The system should therefore be considered a decision-support tool rather than an autonomous content moderation solution. Human review should remain part of consequential moderation decisions.

## 11. Team Contributions

**Howaina Kamal Ahmed**

Contributed to programming and implementation of the system, including testing, debugging, and technical documentation.

**Hamzah Majed Hamzah**

Contributed to background research, documentation, and debugging.

Both team members participated in reviewing the project outcomes and preparing the manuscript under the supervision of Dr. Naila Marir.

## 12. References

- Kennedy, B. et al. (2022). *Gab Hate Corpus*. [Dataset](https://osf.io/edua3/)
- Liu, Y. et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach*.
- Caselli, T. et al. (2021). *HateBERT: Retraining BERT for Abusive Language Detection in English*.
- Joulin, A. et al. (2017). *Bag of Tricks for Efficient Text Classification*. FastText.
- Mathew, B. et al. (2021). *HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection*.

## 13. AI Usage Statement

Generative AI tools were used to assist with organizing and drafting portions of the project documentation and improving language and structure. All experimental results, implementation details, and references should be independently verified by the student authors.

## 14. License

This repository is intended for academic and educational purposes.

Dataset and pretrained model usage remains subject to their respective licenses and terms of use.
