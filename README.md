# FAST-NUCES Assignment 2 — Responsible & Explainable AI
## Auditing Content Moderation AI for Bias, Adversarial Robustness & Safety

**Student ID:** i221931

---

## Environment

| Item | Value |
|---|---|
| Python | 3.10 |
| Platform | Google Colab (free tier) |
| GPU | NVIDIA T4 |
| CUDA | 12.1 |
| Training time (Part 1) | ~28 minutes on T4 |
| Training time (Part 3 poisoned model) | ~28 minutes on T4 |
| Training time (Part 4 — up to 3 models) | ~90 minutes total on T4 |

---

## Repository Structure

```
├── part1.ipynb               # Baseline DistilBERT classifier
├── part2.ipynb               # Bias audit (high-black vs reference cohort)
├── part3.ipynb               # Adversarial attacks (evasion + poisoning)
├── part4.ipynb               # Mitigation (reweighing, threshold opt, oversampling)
├── part5.ipynb               # Guardrail pipeline demonstration
├── pipeline.py               # ModerationPipeline class (3-layer production pipeline)
├── requirements.txt          # Pinned dependencies
└── README.md                 # This file
```

---

## How to Reproduce

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

In Google Colab the install cell at the top of each notebook handles this automatically.

### Step 2 — Enable GPU (Colab — do this first)

`Runtime → Change runtime type → Hardware accelerator → GPU (T4)`

Training on CPU will take many hours and is not recommended.

### Step 3 — Mount Google Drive (Colab)

Each notebook contains a Drive mount cell at the top. Run it and update the `FILE_PATH` / `DATA_PATH` variables to point to wherever you saved the dataset and checkpoints on your Drive.

### Step 4 — Download the dataset

1. Go to [kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification)
2. Accept the competition rules
3. Download **only** this file: `jigsaw-unintended-bias-train.csv`
4. Upload it to your Google Drive and update `DATA_PATH` in Part 1.

> **Do not** use `jigsaw-toxic-comment-train.csv` — it is from a different competition and lacks the identity columns (`black`, `white`, `muslim`, etc.) required for the bias audit.

> **Column note:** The toxicity column in this dataset is named `toxic`, not `target`. Part 1 binarizes it as `df['toxic'] >= 0.5`.

### Step 5 — Run notebooks in order

Each notebook depends on files saved by the previous one. Run them strictly in order:

```
part1.ipynb  →  saves: df_train.csv, df_eval.csv,
                        df_eval_with_preds.csv,
                        saved_model/

part2.ipynb  →  reads: df_eval_with_preds.csv

part3.ipynb  →  reads: df_train.csv, df_eval_with_preds.csv
                reads model: saved_model/

part4.ipynb  →  reads: df_train.csv, df_eval.csv, df_eval_with_preds.csv
                reads model: saved_model/
                saves: best_mitigated_model/

part5.ipynb  →  reads: df_eval.csv, df_eval_with_preds.csv
                reads model: best_mitigated_model/
                imports: pipeline.py
```

Use `Runtime → Run All` in Colab, or `Kernel → Restart & Run All` locally.

---

## What Each Part Does

**Part 1** fine-tunes `distilbert-base-uncased` on 100,000 stratified rows from the Jigsaw dataset. Reports accuracy, F1 macro, AUC-ROC, confusion matrix, ROC curve, and Precision-Recall curve. Justifies operating threshold at 0.4. Saves model to `saved_model/`.

**Part 2** constructs two cohorts from the evaluation set using soft-score identity columns (`black >= 0.5` vs `white >= 0.5 & black < 0.1`) and measures TPR, FPR, FNR, precision, Disparate Impact ratio, Statistical Parity Difference, and Equal Opportunity Difference using both manual computation and AIF360.

**Part 3** implements two attacks from scratch: (1) character-level evasion using Unicode homoglyphs, zero-width spaces, and character duplication; (2) label-flipping poisoning on 5% of training data, retraining from `distilbert-base-uncased`. Reports Attack Success Rate for evasion and F1/FNR degradation for poisoning.

**Part 4** applies three mitigation techniques — AIF360 Reweighing, Fairlearn ThresholdOptimizer, and minority oversampling — comparing all models in a single summary table with a Pareto frontier plot. Includes a mathematical proof of why demographic parity and equalized odds cannot be simultaneously satisfied when base rates differ. Saves best model to `best_mitigated_model/`.

**Part 5** boots `ModerationPipeline` from `pipeline.py`, fits isotonic calibration, and runs the full 3-layer pipeline on 1,000 evaluation comments. Reports layer distribution, auto-action F1/precision/recall, review queue toxic breakdown, and threshold sensitivity for bands 0.45-0.55, 0.40-0.60, and 0.30-0.70.

---

## pipeline.py — Quick Usage

```python
from pipeline import ModerationPipeline, input_filter

# Layer 1 only — no model needed
result = input_filter("I will kill you")
# {'decision': 'block', 'layer': 'input_filter', 'category': 'direct_threat', 'confidence': 1.0}

# Full 3-layer pipeline
pipeline = ModerationPipeline(model_path='./best_mitigated_model')
result = pipeline.predict("This comment might be borderline.")
# {'decision': 'review', 'layer': 'model', 'confidence': 0.512, 'text': '...'}
```

The pipeline sanitizes input (Unicode NFKC normalization, zero-width character stripping) before passing through the layers. If the model checkpoint is not found it falls back to base `distilbert-base-uncased` weights with a warning.

---

## Key Design Decisions

| Part | Decision | Rationale |
|---|---|---|
| Part 1 | `df['toxic'] >= 0.5` for binarization | Standard convention; majority-annotator threshold |
| Part 1 | Threshold = 0.4 | Dataset is ~8% toxic; lower threshold improves recall on the minority toxic class, reducing costly false negatives |
| Part 2 | `black >= 0.5` vs `white >= 0.5 & black < 0.1` | Follows published methodology (Dixon et al., 2018) for this exact dataset |
| Part 2 | FPR as primary disparity metric | Model over-flags Black-identity comments, consistent with Sap et al. (2019) |
| Part 3 | Retrain poisoned model from `distilbert-base-uncased` | Simulates actual pipeline corruption during fine-tuning, not post-hoc corruption |
| Part 4 | Best mitigated = oversampled model | Greatest FPR parity improvement with smallest overall F1 drop |
| Part 5 | Review band = 0.40-0.60 | Isotonic calibration makes the probability meaningful; routes genuinely uncertain cases to humans without overwhelming the queue |

---

## .gitignore

```
*.csv
*.pt
*.bin
*.npy
*.zip
saved_model/
best_mitigated_model/
model_*/
results_*/
__pycache__/
*.pyc
```

---

## References

- Dixon et al. (2018). *Measuring and Mitigating Unintended Bias in Text Classification.* AIES.
- Sap et al. (2019). *The Risk of Racial Bias in Hate Speech Detection.* ACL.
- Chouldechova (2017). *Fair Prediction with Disparate Impact.* Big Data.
- Kleinberg et al. (2016). *Inherent Trade-Offs in the Fair Determination of Risk Scores.*
- HuggingFace Transformers: [huggingface.co/docs/transformers](https://huggingface.co/docs/transformers)
- Fairlearn: [fairlearn.org](https://fairlearn.org)
- AIF360: [aif360.readthedocs.io](https://aif360.readthedocs.io)
