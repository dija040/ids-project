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

## Results
_Fill in from the Colab run (sections 2, 3, 4)._
- Best settings: LogReg ___ · RandomForest ___ · LightGBM ___
- Validation (macro-F1 / Web recall / Web precision / false alarm rate):

| Model | original | + SMOTE | + GAN |
|---|---|---|---|
| Logistic Regression | ___ | ___ | ___ |
| Random Forest | ___ | ___ | ___ |
| LightGBM | ___ | ___ | ___ |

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
