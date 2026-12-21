# Multi-Label Harmful Language Detection Using Transformers and BiLSTM
 
## 1. Project Overview
 
This project detects harmful language in social media posts with deep learning. It is a multi-label task on the Gab Hate Corpus (GHC): a post can be Human Degradation (HD), Calls to Violence (CV) and/or Vulgar/Offensive (VO) at the same time.
 
We compare a single fine-tuned transformer, a safety-oriented pretrained transformer, and a hybrid ensemble that averages three transformer families and blends the result with a FastText BiLSTM.
 
**Institution:** Effat University, College of Engineering  
**Course:** CS4085 – Deep Learning  
**Supervisor:** Dr. Naila Marir  
**Authors:** Howaina Kamal Ahmed, Hamzah Majed Hamzah
 
## 2. Research Objectives
 
- Evaluate transformer models for multi-label harmful-language classification.
- Compare RoBERTa, HateBERT and Twitter-RoBERTa-hate.
- Measure what ensembling (probability averaging over seeds and model families) adds.
- Implement a BiLSTM using pretrained FastText embeddings and test whether blending it with the transformers helps.
- Examine how class imbalance affects the rare labels, especially CV.
- Report per-label F1, macro F1 (primary metric) and exact-match accuracy, with bootstrap confidence intervals.
 
## 3. Models (M0, M1, M2)
 
| Model | Description | Details |
|---|---|---|
| **M0 – Baseline** | RoBERTa-base | 3 seeds, probabilities averaged |
| **M1 – Reference** | Twitter-RoBERTa-hate (`cardiffnlp/twitter-roberta-base-hate-latest`) | 3 seeds, 2-way head replaced by a 3-way head |
| **M2 – Ours (final hybrid)** | Mean of RoBERTa (×3), HateBERT (×5) and Twitter-RoBERTa-hate (×3), blended with a FastText BiLSTM (×5 runs) for HD and VO | blend weight w = 0.75 on the transformers; CV uses transformers only |
 
Other configurations evaluated: HateBERT ×5 alone, every pair of the three transformer families, all three transformers without the BiLSTM, and the BiLSTM alone (HD and VO only).
 
Earlier project stages (not part of the final results) are kept in separate repositories:
[earlier stage 1](https://github.com/13-1550/projNLP), [earlier stage 2](https://github.com/13-1550/Cyber-bullying-detection-bigData).
 
## 4. Dataset
 
**Gab Hate Corpus (GHC):** <https://osf.io/edua3/> (not included in this repository; download it yourself).
 
- Cleaned samples: **21,952** (from 22,036 raw posts)
- Task: multi-label classification, 3 labels
 
| Label | Description | Positive samples | Percentage |
|---|---|---:|---:|
| HD | Human Degradation | 1,854 | 8.45% |
| CV | Calls to Violence | 131 | 0.60% |
| VO | Vulgar/Offensive Language | 1,376 | 6.27% |
 
### Data splitting
 
Iterative multi-label stratification, random state 42.
 
| Partition | Samples | HD / CV / VO positives |
|---|---:|---|
| Training | 17,560 | – |
| Validation | 2,196 | – |
| Testing | 2,196 | 185 / 13 / 138 |
 
### Preprocessing
 
- Remove missing and empty texts; normalize whitespace.
- Remove posts whose duplicates carry conflicting labels; keep one copy of each remaining exact duplicate.
- Convert labels to binary vectors in the order (HD, CV, VO).
 
**HateXplain** is used only as a supplementary, exploratory external evaluation. Its categories (hate / offensive / normal) do not match the GHC labels, so it is not merged with GHC.
 
## 5. Repository Structure
 
```text
CS4085_FP_CB_TransformersxBiLSTM_FW/
├── README.md
├── requirements.txt
├── Notebook/    final notebook (M0, M1, M2, evaluation)
├── src/         code for M0, M1 and M2
├── config/      config.yaml with all settings used
├── results/     result tables (CSV) and small prediction files
└── figures/     figures used in the report and poster
```
 
No datasets and no model weights (`.pt`, `.keras`, about 418 MB each) are stored here.
 
## 6. Installation
 
Python 3.10+ and a GPU are recommended (experiments were run on a Google Colab T4).
 
```bash
git clone https://github.com/13-1550/CS4085_FP_CB_TransformersxBiLSTM_FW
cd CS4085_FP_CB_TransformersxBiLSTM_FW
python -m venv venv
# Windows: venv\Scripts\activate      macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```
 
## 7. Running the Project
 
1. Download GHC and place it where the notebook expects it (or edit the path variable at the top of the notebook).
2. Download the FastText English vectors `wiki.en.bin` from <https://fasttext.cc/docs/en/pretrained-vectors.html> (needed only for the BiLSTM).
3. Open the notebook in `Notebook/` in Google Colab or Jupyter and run the cells in order: data preparation, then BiLSTM, RoBERTa, HateBERT and Twitter-RoBERTa-hate, then ensemble selection and evaluation, then the HateXplain and synthetic-post checks.
4. Settings used for the reported results are in `config/config.yaml`.
 
Training the full set (11 transformer runs and 5 BiLSTM runs) takes several hours on a T4. Colab restarts wipe `/content`, so save checkpoints to Drive.
 
Pretrained models are loaded by identifier: `roberta-base`, `GroNLP/hateBERT`, `cardiffnlp/twitter-roberta-base-hate-latest`.
 
## 8. Results
 
Test set (2,196 posts). Thresholds are chosen per label on the validation set only. Macro F1 is the primary metric.
 
| Model | HD F1 | CV F1 | VO F1 | Macro F1 | Exact match |
|---|---:|---:|---:|---:|---:|
| Always "not harmful" (baseline) | 0 | 0 | 0 | 0 | 0.8802 |
| BiLSTM + FastText* | 0.50 | – | 0.57 | – | 0.872* |
| M0: RoBERTa ×3 | 0.570 | 0.217 | 0.568 | 0.452 | 0.862 |
| HateBERT ×5 | 0.575 | 0.250 | 0.577 | 0.467 | 0.870 |
| M1: Twitter-RoBERTa-hate ×3 | 0.599 | 0.200 | 0.617 | 0.472 | 0.882 |
| RoBERTa + HateBERT | 0.588 | 0.240 | 0.578 | 0.469 | 0.864 |
| RoBERTa + Twitter-RoBERTa-hate | 0.601 | 0.235 | 0.564 | 0.467 | 0.872 |
| HateBERT + Twitter-RoBERTa-hate | 0.569 | 0.240 | 0.595 | 0.468 | 0.854 |
| Three transformers | 0.578 | 0.214 | 0.580 | 0.458 | 0.858 |
| **M2: Final hybrid (three transformers + BiLSTM)** | 0.600 | 0.214 | 0.610 | **0.475** | 0.873 |
 
\*The BiLSTM predicts HD and VO only, so its exact match is compared with 0.883, the always-"not harmful" value on those two labels.
 
### Key findings
 
- The final hybrid has the highest macro F1 (0.475), but Twitter-RoBERTa-hate alone reaches 0.472 and the pairwise combinations 0.467–0.469. These differences lie within the bootstrap 95% confidence intervals, so we do not claim a significant improvement.
- Removing the BiLSTM from the hybrid lowers macro F1 from 0.475 to 0.458.
- Exact-match accuracy (0.873) is below the always-"not harmful" baseline (0.8802), because harmful posts are rare. Macro F1 is therefore the metric to read.
- CV is unreliable: the test set has only 13 positive posts.
- HD and VO reach F1 of about 0.60.
 
### External evaluation (exploratory)
 
The system was also run on the HateXplain test split (1,924 posts) and on 12 synthetic posts generated with ChatGPT. HateXplain's categories differ from GHC, so we report the share of posts flagged per HateXplain class instead of accuracy. Note that the Twitter-RoBERTa-hate checkpoint was previously fine-tuned on a mixture of datasets that includes HateXplain, so this evaluation is not independent for that model. See `results/` for the tables.
 
## 9. Reproducibility
 
| Parameter | Configuration |
|---|---|
| Dataset | Gab Hate Corpus, 21,952 cleaned posts |
| Random state (split, bootstrap) | 42 |
| Split | 17,560 / 2,196 / 2,196 |
| Transformer batch size | 32 |
| RoBERTa and Twitter-RoBERTa-hate | lr 2e-5, 5 epochs, max length 96 |
| HateBERT | lr 1e-5, 4 epochs, max length 128 |
| Transformer optimizer | AdamW (weight decay 0.01, 10% warm-up, gradient clipping 1.0, fp16) |
| Loss | weighted binary cross-entropy, weight sqrt(neg/pos), capped |
| Checkpoint choice | mean validation average precision over all 3 labels |
| BiLSTM | FastText 300d (frozen), vocabulary 35,500, max length 72, 96 units, Adam lr 3e-4, batch 64, up to 30 epochs, early stopping on validation PR-AUC (patience 6), 5 runs averaged (seeds 11–14 plus the first run) |
| Blend weight (transformers) | 0.75, chosen on validation macro F1 |
| Hybrid thresholds (HD, CV, VO) | 0.459, 0.219, 0.615 |
| Confidence intervals | 1,000 bootstrap resamples |
 
The test set was used only for final evaluation, never for choosing thresholds or the blend weight. All settings are in `config/config.yaml`.
 
## 10. Limitations
 
1. **Class imbalance:** CV has only 131 positive samples (13 in the test set), so its scores are unreliable.
2. **Single posts only:** the system does not see conversations, so it cannot establish repetition or power imbalance.
3. **Implicit language:** sarcasm, coded expressions, indirect aggression and quoted abusive language remain hard.
4. **Generalization:** experiments rely mainly on GHC; other platforms, languages and dialects were not tested.
5. **External evaluation:** HateXplain uses a different taxonomy, the BiLSTM there is a single saved run, and one model saw HateXplain during earlier fine-tuning.
6. **Errors:** false positives for criticism, counterspeech or quoted offensive language, and false negatives for implicit abuse.
7. **Cost not fully measured:** inference latency, memory use, model size and calibration were not evaluated. The full hybrid needs 16 trained runs.
 
The system is a decision-support tool, not an autonomous moderation system. Human review should remain part of consequential decisions.
 
## 11. Team Contributions
 
**Howaina Kamal Ahmed** – programming and implementation of the system, testing, debugging and technical documentation.
 
**Hamzah Majed Hamzah** – background research, documentation and debugging.
 
Both members reviewed the results and prepared the manuscript under the supervision of Dr. Naila Marir.
 
## 12. References
 
- Kennedy, B. et al. (2022). *Introducing the Gab Hate Corpus: defining and applying hate-based rhetoric to social media posts at scale.* Language Resources and Evaluation. Dataset: <https://osf.io/edua3/>
- Liu, Y. et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.*
- Caselli, T. et al. (2021). *HateBERT: Retraining BERT for Abusive Language Detection in English.*
- Antypas, D. and Camacho-Collados, J. (2023). *Robust Hate Speech Detection in Social Media: A Cross-Dataset Empirical Evaluation.* WOAH. <https://aclanthology.org/2023.woah-1.25>
- Joulin, A. et al. (2017). *Bag of Tricks for Efficient Text Classification.* (FastText)
- Mathew, B. et al. (2021). *HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection.* AAAI.
 
## 13. AI Usage Statement
 
Generative AI tools (Claude, ChatGPT, Gemini) were used to help organize and draft documentation, improve language, help write and debug experiment code, and generate the 12 synthetic test posts. The student authors verified the experimental results and are responsible for all content.
 
## 14. License
 
This repository is for academic and educational purposes. Datasets and pretrained models remain subject to their own licenses and terms of use.
 
