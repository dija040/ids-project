# Project proposal: GAN-Augmented Network Intrusion Detection on CSE-CIC-IDS2018

**Module:** AI1, Practical mini-project · **Topic:** 1, Network Intrusion Detection System (NIDS)
**Author:** Khadija Maraoui · **Date:** 08/12/2026 · **Status:** v2 (updated after data preparation)

## 1. Problem and motivation
Flow-based NIDS learned from labelled traffic detect frequent attacks (DoS, DDoS) well but often
miss **rare attack families**. Those families have very few training examples. Missing them is
costly: web exploitation (SQL injection, XSS) often precedes a data breach.
**Research question:** does augmenting the rarest attack family with synthetic flows from a
**Vanilla GAN** improve its detection, compared with (a) no rebalancing and (b) SMOTE?

## 2. Threat model
- **Asset:** an organisation's internal network (the AWS testbed of CIC-IDS2018: ~400 hosts).
- **Attacker:** external or already-inside, able to run brute force (FTP/SSH/Web), DoS/DDoS,
  web exploitation (XSS, SQL injection), botnet C&C and internal infiltration.
- **Defender's view:** a passive sensor that sees **flow statistics only** (CICFlowMeter features).
  It does not see payloads or IP reputation. The IDS raises alerts for a SOC analyst.
- **Out of scope:** encrypted payload inspection, an attacker who actively evades the model
  (discussed only as a robustness limitation), and real-time deployment.

## 3. Dataset
CSE-CIC-IDS2018 (public, CSE & CIC, 2018), "Processed Traffic Data for ML Algorithms": 10 capture
days, **16.2 M labelled flows**, 78 numerical flow features, 1 benign class and 14 attack labels.
Host identifiers (IPs, Flow ID) are removed.

**Known limitations found during the EDA** (and handled in preprocessing): 7 of 10 files truncated
at Excel's row limit; a 12-hour clock without AM/PM; NaN/inf values; 26% exact duplicate flows;
feature vectors carrying contradictory labels (mostly Benign ↔ Infiltration); a mislabelled
LOIC-UDP attack; and `Dst Port`, a shortcut feature that identifies some attacks by their target
port alone.

After cleaning, deduplication and the split, the data has 1.93 M train / 1.78 M validation /
1.78 M test flows. **Web attacks are the only severely rare family: 597 training flows**, against
1 M Benign (ratio 1 : 1,675).

## 4. ML formulation
- **Main task:** multi-class classification of flows into 7 classes (Benign, DoS, DDoS,
  BruteForce, Web, Bot, Infiltration), plus a derived binary view (benign vs. attack) for
  alert-level metrics. The 15 fine labels are kept for per-attack analysis.
- **Split:** time-aware. Within each (day, class), the earliest flows go to train, then
  validation, then test (70/15/15). Duplicates are removed **before** the split, so that no flow
  appears in two splits. The test set is held out and never used for tuning.
- **Leakage rules:** scaling, feature selection, SMOTE and GAN training are fitted on the
  training split only.
- **Features:** redundant features removed (|Spearman ρ| ≥ 0.95), the rest ranked by mutual
  information and Random Forest importance; the number kept is chosen on validation. `Dst Port`
  is excluded from the main models and tested separately as a shortcut.

## 5. Imbalance strategy (the core of the project)
Three training-set variants, each evaluated on the same untouched test set:
1. **Original** (no rebalancing; class weights only where relevant)
2. **SMOTE** oversampling of the Web family
3. **Vanilla GAN** (PyTorch): one generator/discriminator pair trained on the 597 Web training
   flows. The quality of the synthetic data is checked (distribution comparison,
   train-on-synthetic/test-on-real) before it is added to the training set.

Version 1 planned one GAN per minority class. After deduplication, the other attack families have
tens of thousands of training flows, so only Web needs augmentation.

## 6. Models
| Role | Model | Family |
|---|---|---|
| Baseline | Logistic Regression | linear |
| Model 2 | Random Forest | bagging ensemble of trees |
| Model 3 | LightGBM | gradient boosting |

Hyperparameters are tuned on the validation split with small grids (original training set); the best
setting of each model is then trained on the SMOTE and GAN training sets, so only the data changes.
Each augmented set adds 10,000 synthetic Web flows.

## 7. Evaluation
- Precision, Recall, F1 (macro and per class), **PR-AUC**, ROC-AUC, confusion matrix.
- **Detection rate at a fixed false-alarm rate** (e.g. 1%): the operating point a SOC can afford.
- **Error analysis:** false positives (benign flows raised as alerts) and false negatives
  (missed attacks, per family).
- **Security-specific analysis:** per-attack-family recall (original vs. SMOTE vs. GAN),
  false-positive cost analysis, and robustness to the `Dst Port` shortcut.
- **Operational constraints:** prediction latency (time per flow and flows per second) and model
  size for each model, compared with realistic traffic rates.
- **Explainability:** SHAP / feature importance on the best model, with a security reading
  (which flow characteristics reveal each attack, and which may be dataset artefacts).

## 8. Tools and planning
Python, pandas, PyArrow, scikit-learn, LightGBM, PyTorch (GAN), SHAP. Runs on Google
Colab (CPU is sufficient) with Git/GitHub for version control.
Steps: acquisition and EDA → preprocessing and split → feature selection → GAN → models →
evaluation and analysis → report and defense.

## 9. Risks
GAN instability or mode collapse on tabular data with only 597 samples (mitigation: few,
non-redundant features, loss monitoring, quality checks, SMOTE as a reference). Dataset size versus
Colab RAM (mitigation: Parquet and streamed processing, documented sampling). Overly optimistic
scores because of dataset artefacts (mitigation: deduplication, shortcut test, critical analysis).
