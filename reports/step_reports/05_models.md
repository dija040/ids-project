# Step 5: IDS models and tuning

## Goal
Train a baseline and two other model families on three training sets (original, + SMOTE, + GAN), tuning
hyperparameters on the validation split. The test split is not used.

## Method (`src/models.py`, `notebooks/05_models.ipynb`)
| Model | Family | Hyperparameter grid |
|---|---|---|
| Logistic Regression (baseline) | linear | C ∈ {0.1, 1, 10}; inputs: signed log + standardisation |
| Random Forest | bagging of trees (100 trees) | min_samples_leaf ∈ {1, 5} |
| LightGBM | gradient boosting (300 trees) | num_leaves ∈ {31, 127} × learning_rate ∈ {0.05, 0.1} |

- **Training sets:** a sample of the training split (≤ 300,000 Benign, ≤ 60,000 per attack family, all
  597 Web flows); `smote` and `gan` add 10,000 synthetic Web flows from step 4. No class weights.
- **Tuning:** every setting is trained on the original set and scored on the **whole** validation split;
  the best macro-F1 wins. The winning setting is then trained on the SMOTE and GAN sets.
- **Scores:** macro-F1 (7 families), Web precision/recall/F1, detection rate (attacks flagged as any
  attack) and false alarm rate (Benign flows flagged as an attack).

## Justification
- **Three families** (linear, bagging, boosting), as required. Logistic Regression is the baseline: it
  measures how much non-linear models add. The MLP planned in v1 of the proposal was dropped to keep the
  project simple; the GAN already covers deep learning.
- **Same setting for the three training sets:** only the data changes, so any difference comes from
  the synthetic flows.
- **No class weights:** they would rebalance Web on their own and blur the effect of the synthetic data.
- **10,000 synthetic flows:** Web goes from 597 to ~10,600 flows, the same order as the other attack
  families in the training sample.
- **Training sample:** feasible on Colab's CPU. Validation and test keep their natural proportions, so
  precision and false alarms stay realistic.
- **LightGBM safeguards** (`reg_lambda = 1`, `min_child_weight = 1`, XGBoost's defaults): found in the
  local test. With LightGBM's defaults, a class with a few dozen flows creates leaves with an almost-zero
  hessian, the boosting steps explode, and the model fails even on its training data (macro-F1 0.21).
  With the safeguards: 0.81.

## Results (full run on Colab, 25 features)
Training sets: 300,000 Benign + 60,000 per attack family + 597 real Web (+ 10,000 synthetic).
Validation: the whole split, 1,780,889 flows (88.8% Benign, 128 Web).

### Tuning (original training set)
| Model | Settings tried → validation macro-F1 | Best | Fit time |
|---|---|---|---|
| Logistic Regression | C = 0.1 / 1 / 10 → 0.710 / 0.707 / 0.685 | **C = 0.1** | ~2 min |
| Random Forest | min_samples_leaf = 1 / 5 → 0.785 / 0.797 | **min_samples_leaf = 5** | ~4 min |
| LightGBM | (31, 0.1) / (127, 0.1) / (31, 0.05) / (127, 0.05) → 0.782 / 0.780 / 0.784 / 0.782 | **31 leaves, lr 0.05** | ~3 min |

The baseline is clearly behind the trees (0.71 vs 0.78–0.80): attack patterns are not linear. The trees'
settings matter little (±0.01).

### Main table: validation results
| Model | Training set | macro-F1 | Web precision | Web recall | Web F1 |
|---|---|---|---|---|---|
| Logistic Regression | original | 0.710 | 0.627 | 0.289 | 0.396 |
| | + SMOTE | 0.654 | 0.012 | 0.648 | 0.023 |
| | + GAN | 0.659 | 0.016 | 0.641 | 0.032 |
| Random Forest | original | 0.797 | 0.287 | 0.719 | 0.410 |
| | + SMOTE | 0.790 | 0.237 | 0.750 | 0.360 |
| | + GAN | 0.791 | 0.246 | 0.750 | 0.370 |
| LightGBM | original | 0.784 | 0.184 | **0.922** | 0.307 |
| | + SMOTE | 0.795 | 0.240 | 0.914 | 0.381 |
| | **+ GAN** | **0.834** | **0.559** | 0.781 | **0.652** |

**Best model on validation: LightGBM trained with GAN flows** (macro-F1 0.834). It is the model step 6
evaluates on test.

### Reading
1. **Web precision is the real problem, not recall.** On the full validation split, the tree models find
   72–92% of Web attacks, but most of their Web alerts are false: precision 0.18–0.29. This is the
   base-rate effect: with 1.58 M Benign flows for 128 Web flows, mislabelling only 0.03% of Benign as Web
   already produces ~470 false Web alerts, 4 times more than the real ones. Step 4's preview, on a
   balanced sample, showed precision around 0.85 and hid this.
2. **The GAN changes LightGBM's trade-off.** With GAN flows, LightGBM's Web precision triples
   (0.18 → 0.56) while recall drops from 0.92 to 0.78: Web F1 doubles (0.31 → 0.65). The synthetic flows
   reshape the region the model calls "Web" and exclude many Benign flows that looked like the 597 real
   Web flows. SMOTE does the same, much more weakly (0.24), because its flows sit on top of the real ones.
3. **Random Forest barely changes:** +3 points of recall, −4 points of precision, with either method.
4. **Synthetic flows break the linear baseline:** Web recall doubles but precision collapses to 1–2%.
   A single linear boundary cannot hold 10,000 extra Web flows without also covering large parts of
   Benign traffic.
5. **Caution:** one training run per setting, and 128 Web flows in validation, so a few flows move these
   numbers by several points. The test split (step 6) is the independent check.

### Local test on data slices (indicative only; 15 features, no SSH or Infiltration in the slices)
| Model | Web recall: original → SMOTE → GAN | Web precision | False alarm rate |
|---|---|---|---|
| Logistic Regression | 0.16 → 0.48 → 0.48 | 0.58 → 0.21 → 0.21 | 1.7% → 2.5% → 2.4% |
| Random Forest | 0.74 → 0.77 → 0.78 | 0.96 → 0.98 → 0.97 | ~0.1% |
| LightGBM | 0.80 → 0.79 → 0.79 | 0.96 → 0.96 → 0.94 | ~0.1% |

First reading: augmentation helps the weakest models. Random Forest gains about 4 points of Web recall at
no precision cost. The linear baseline gains recall but loses precision, because its single linear boundary
cannot isolate Web flows. LightGBM is already the best model on the real flows alone, and synthetic flows
add nothing to it. GAN and SMOTE give similar results.

## Tools
scikit-learn, LightGBM, joblib.
