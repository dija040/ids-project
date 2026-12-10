# GAN-Augmented Network Intrusion Detection on CSE-CIC-IDS2018

**Practical mini-project, Artificial Intelligence 1, 4th year Cybersecurity, EPI Digital School**  
**Topic 1: Network Intrusion Detection System (NIDS)**  
**Author:** Khadija Maraoui · **Supervisors:** Yosra Hadj Hassen, Mouna Ben Hadj Mbarek · **December 2026**  
**Code:** https://github.com/dija040/ids-project  


---

## 1. Introduction

### 1.1 Security context
A network intrusion detection system (NIDS) watches the traffic of an organisation and raises alerts on
malicious activity. Machine-learning NIDS trained on labelled flows detect high-volume attacks such as
DoS and DDoS very well. They often miss **rare attack families**, which have very few training
examples. These rare attacks are frequently the costly ones: SQL injection and cross-site scripting
(XSS) are typical first steps of a data breach.

A NIDS also has an operational constraint that accuracy hides. Benign traffic outnumbers attacks by
orders of magnitude, so even a small false-alarm rate produces more alerts than a security operations
centre (SOC) can handle.

### 1.2 Problem statement and objectives
**Research question:** *does augmenting the rarest attack family with synthetic flows from a Vanilla GAN
improve its detection, compared with no rebalancing and with SMOTE?*

Objectives:
1. Build a clean, leakage-free, time-aware version of CSE-CIC-IDS2018.
2. Train a baseline and two other model families on three training sets: original, + SMOTE, + GAN.
3. Evaluate them once on a held-out test split with security-oriented metrics: per-family results,
   detection rate at a fixed false-alarm rate, cost of false alarms.
4. Analyse robustness (a port-change evasion), explainability (SHAP) and latency.

### 1.3 Threat model
- **Asset:** the internal network of an organisation (the CIC-IDS2018 testbed: about 400 hosts).
- **Attacker:** external or already inside. Capabilities: brute force (FTP, SSH, Web), DoS and DDoS,
  web exploitation (XSS, SQL injection), botnet command-and-control, and internal infiltration.
- **Defender:** a passive sensor that sees **flow statistics only** (CICFlowMeter features). It does
  not see payloads, IP addresses or ports. Alerts go to a SOC analyst.
- **Out of scope:** payload inspection and an adaptive attacker who optimises against the model. A
  simple evasion (changing the destination port) is still tested in §6.4.

---

## 2. Related work

- **The dataset.** Sharafaldin et al. [1] describe how CIC-IDS2017 was generated: a testbed with
  scripted benign users and scheduled attacks, turned into flows by CICFlowMeter. CSE-CIC-IDS2018 uses
  the same method on a larger AWS network. Leevy and Khoshgoftaar [2] survey ML models trained on
  CSE-CIC-IDS2018. They note that most studies report near-perfect scores but rarely discuss data
  cleaning, duplicates or class imbalance.
- **Dataset flaws.** Engelen et al. [3] and Liu et al. [4] show labelling and feature-extraction
  errors in CIC-IDS2017 and CSE-CIC-IDS2018: mislabelled flows, attacks labelled outside their
  windows, artefacts of the flow tool. Our EDA finds several such problems independently (§3.3).
- **ML pitfalls in security.** Sommer and Paxson [5] explain why ML-based intrusion detection is
  harder than other ML tasks: the cost of errors, the diversity of benign traffic, the lack of good
  data. Arp et al. [6] list common pitfalls: data snooping, spurious correlations, inappropriate
  baselines and base-rate fallacy. Our design follows their recommendations: time-aware split,
  deduplication, test set used once, metrics at a fixed false-alarm rate, and a shortcut test.
- **Imbalance.** SMOTE [7] creates minority samples by interpolating between neighbours. Generative
  adversarial networks [8] learn a generator of new samples. Tabular variants such as CTGAN [9] add
  conditioning and mode-specific normalisation; we deliberately use the **vanilla** GAN of [8], as
  required by the project, and handle the tabular difficulties with preprocessing (§4.4).
- **Models and explanations.** LightGBM [10] is a fast gradient-boosting library. SHAP [11]
  attributes each prediction to the input features.

---

## 3. Dataset

### 3.1 Source, size, features, labels
CSE-CIC-IDS2018 (Communications Security Establishment and Canadian Institute for Cybersecurity, 2018),
"Processed Traffic Data for ML Algorithms", downloaded from the public AWS bucket.
- **10 capture days, 16,232,943 flows**, 83.1% Benign.
- **78 numerical flow features** computed by CICFlowMeter: durations, packet counts and lengths,
  inter-arrival times (IAT), TCP flags and window sizes, rates.
- **1 benign class and 14 attack labels**, grouped into **6 attack families**: DoS, DDoS, BruteForce,
  Web, Bot, Infiltration.
- Identifier columns (`Flow ID`, IPs, source port) exist in one file only. They were removed for schema
  consistency, privacy and to avoid shortcut learning.

### 3.2 Class distribution
The raw data is extremely imbalanced. The rarest label, SQL injection, has **87 flows**, against 13.5 M
Benign flows (≈ 155,000 : 1). [Figure: `00_class_distribution.png`]

### 3.3 Known limitations and biases (found in our EDA)
| Problem | Evidence | Treatment |
|---|---|---|
| Excel truncation | 7 of 10 files have exactly 1,048,575 flows (Excel's row limit) | Documented; part of those days is missing |
| 12-hour clock without AM/PM | Every afternoon attack appears exactly 12 h early; no traffic at 06–07 h on any day | Hours 01–07 → +12 h (label-free rule) |
| NaN / inf values | 95,760 flows (0.59%) with zero duration, almost all Benign | Removed |
| **26.1% exact duplicates** | FTP brute force: 193,354 flows, about 54 distinct; SlowHTTPTest: about 55 distinct | Removed before the split |
| **Contradictory labels** | 22,348 feature vectors labelled both Benign and Infiltration | Removed |
| Mislabelled attack | 797 "LOIC-HTTP" flows use UDP, inside the documented LOIC-UDP window | Relabelled LOIC-UDP |
| Shortcut feature | `Dst Port` almost identifies some attacks (SSH → 22, Web → 80) | Excluded, tested in §6.4 |
| Host-level labels | Infiltration labels describe a compromised host: its ordinary DNS/HTTPS traffic is labelled attack | Ceiling on Infiltration recall; discussed |

[Figure: `01_flows_per_hour.png`, evidence of the 12-hour clock]

**Main bias.** The data comes from one simulated network in 2018, with a few attacker machines. Benign
traffic is generated by scripts. Results measure what is learnable *in this testbed*. §6.5 and §7.2
show that part of what the model learns is specific to the testbed.

---

## 4. Methodology

The whole pipeline runs on Google Colab (CPU only), with Parquet files on Google Drive and streamed
processing for the 16 M flows. Every step is a notebook backed by tested code in `src/`.

### 4.1 Preprocessing
1. **Clean:** fix the clock, drop invalid timestamps, NaN/inf rows and impossible times, normalise
   labels, drop the 8 constant features.
2. **Deduplicate before splitting:** remove exact duplicates (keeping the first in time) and the
   feature vectors with contradictory labels. 16.1 M → 11.87 M flows.
3. **Effect on the classes:** BruteForce-FTP keeps 39 of 193,354 flows and SlowHTTPTest 43 of
   139,890. These "attacks" were a handful of patterns repeated hundreds of thousands of times. Any
   model trained and tested on the raw data scores these near-copies many times over.

### 4.2 Time-aware split
Inside every (day, class) group, flows are sorted by time. The first 70% go to train, the next 15% to
validation and the last 15% to test. The model is therefore always tested on traffic that comes
*after* the traffic it learned from, and every class appears in every split.

Benign is capped at 1 M flows **in train only**. Validation and test keep the real proportions, so
precision and false-alarm rates are realistic.

| Family | Train | Validation | Test |
|---|---|---|---|
| Benign | 1,000,000 | 1,581,452 | 1,581,447 |
| DoS | 137,592 | 29,483 | 29,481 |
| DDoS | 543,169 | 116,394 | 116,392 |
| BruteForce | 65,857 | 14,112 | 14,111 |
| **Web** | **597** | **128** | **125** |
| Bot | 101,175 | 21,680 | 21,680 |
| Infiltration | 82,319 | 17,640 | 17,639 |

Checks built into the notebook: no feature vector is shared between two splits, and the
chronological order holds in all 29 (day, class) groups. **After deduplication, Web is the only
severely rare family** (1 : 1,675 against Benign in train), so it is the GAN's target.

### 4.3 Feature selection (training split only)
1. **Redundancy filter:** for each pair with |Spearman ρ| ≥ 0.95, drop the feature with the lower
   mutual information (MI) with the label. 69 → 40 features; most removed pairs are arithmetic
   identities (e.g. `Pkt Len Var` = `Pkt Len Std`²).
2. **Ranking:** mean rank of MI (filter method) and Random Forest importance (embedded method).
3. **Number of features:** the smallest k whose validation macro-F1 is within 0.005 of the best:
   **k = 25**.

[Figure: `03_k_selection.png`]

`Dst Port` ranks 2nd of 70 by importance. It describes which service the testbed attacked, not how
the attack behaves, so it is excluded from the main models.

### 4.4 Data augmentation of the Web family
Both generators are fitted on the 597 real Web training flows only, in the same representation:
signed log, then min-max scaling to [−0.9, 0.9].

The ±0.9 margin plus clipping lets the tanh generator produce *exact* minimum values. This matters
because 36–51% of Web flows carry no payload, so many features sit exactly at their minimum.
Integer features are rounded; features with ≤ 20 distinct values are snapped to a real value.

**Vanilla GAN** [8] (PyTorch):
- generator 16 → 64 → 64 → 25 (tanh); discriminator 25 → 64 → 32 → 1 (dropout 0.3);
- binary cross-entropy loss, Adam (learning rate 2·10⁻⁴, β₁ = 0.5), batch 64, 2,000 epochs;
- non-saturating generator loss, one-sided label smoothing (real target 0.9);
- every 25 epochs, the generator is scored by the mean per-feature Wasserstein distance to the real
  flows, and the best checkpoint is kept.

**SMOTE** [7]: interpolation between each Web flow and one of its 5 nearest Web neighbours.

**Quality checks** on real validation Web flows, which neither generator saw:
- **Realism:** distance to the real flows, and the share of exact copies of training flows.
- **Usefulness:** "train on synthetic, test on real" (TSTR).

### 4.5 Models and tuning
| Model | Family | Grid (tuned on the validation split) |
|---|---|---|
| Logistic Regression (baseline) | linear | C ∈ {0.1, 1, 10}; inputs: signed log + standardisation |
| Random Forest (100 trees) | bagging | min_samples_leaf ∈ {1, 5} |
| LightGBM (300 trees) [10] | boosting | num_leaves ∈ {31, 127} × learning rate ∈ {0.05, 0.1} |

- **Training sample:** ≤ 300,000 Benign and ≤ 60,000 flows per attack family, with all real Web
  flows. The `smote` and `gan` variants add 10,000 synthetic Web flows.
- **No class weights,** so that differences between the variants come from the data only.
- **Tuning:** each grid is tuned on the original variant (validation macro-F1). The best setting is
  then trained on all three variants.
- **LightGBM:** we set `reg_lambda = 1` and `min_child_weight = 1`. Without them, a class with a few
  dozen flows produced near-zero hessians and the boosting diverged.

### 4.6 Evaluation protocol
- **Model choice:** the best (model, training set) pair is chosen on **validation** macro-F1.
  Every alert threshold is also set on validation. The **test split is opened once**, in step 6.
- **Multi-class metrics:** macro precision/recall/F1 over the 7 families, Web precision/recall/F1,
  and the confusion matrix.
- **Alert metrics** (any attack vs Benign, score = 1 − P(Benign)): detection rate, false-alarm rate
  (FAR), ROC-AUC and PR-AUC.
- **Security analyses:** detection rate at a fixed FAR; recall per attack label; false-alarm cost in
  analyst hours; `Dst Port` evasion test; SHAP; latency.
- **Reproducibility:** a global seed (42), one notebook per step, `requirements.txt`, and a README
  that re-runs everything.

---

## 5. Results

### 5.1 Synthetic data quality (validation)
| | Distance to real (mean W1) | Exact copies of training flows |
|---|---|---|
| real validation flows (reference) | 0.028 | 3.1% |
| **GAN** | **0.089** | **0%** |
| SMOTE | 0.004 | 12.6% |

- **The GAN never copies,** but its flows are less faithful: it smooths the sharp spikes of real
  traffic.
- **SMOTE mostly replays the training flows:** one flow in eight is an exact copy.
- **The GAN learned part of the Web signature.** A Random Forest that never saw a real Web flow still
  finds 37% of real Web attacks, with 98% precision. [Figures: `04_gan_training.png`,
  `04_feature_distributions.png`]

### 5.2 Validation: tuning and model choice
- **Tuning:** the baseline reaches macro-F1 0.71; the trees reach 0.78–0.80, and their settings
  change the score by about 0.01.
- **Choice:** the best pair is **LightGBM + GAN** (validation macro-F1 0.834), which becomes the model
  evaluated on test.
- **Problem revealed:** Web *precision* on the full validation split, with its natural proportions,
  is only 0.18–0.29 for the trees without the GAN. [Figure: `05_validation_comparison.png`]

### 5.3 Test results (single use of the test split)
| Model | Training set | macro-F1 | Web P | Web R | Web F1 | Detection rate | FAR | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| LogReg | original | 0.675 | 0.661 | 0.296 | 0.409 | 0.842 | 8.1% | 0.937 | 0.776 |
| | + SMOTE | 0.619 | 0.013 | 0.680 | 0.026 | 0.842 | 8.5% | 0.935 | 0.766 |
| | + GAN | 0.622 | 0.019 | 0.648 | 0.036 | 0.842 | 8.3% | 0.936 | 0.772 |
| Random Forest | original | 0.774 | 0.232 | 0.752 | 0.355 | 0.912 | 1.8% | 0.986 | 0.957 |
| | + SMOTE | 0.771 | 0.206 | 0.776 | 0.326 | 0.912 | 1.8% | 0.986 | 0.958 |
| | + GAN | 0.770 | 0.203 | 0.760 | 0.320 | 0.912 | 1.8% | 0.986 | 0.960 |
| LightGBM | original | 0.770 | 0.168 | 0.840 | 0.280 | 0.910 | 1.1% | 0.980 | 0.950 |
| | + SMOTE | 0.779 | 0.212 | 0.832 | 0.338 | 0.910 | 1.1% | 0.979 | 0.950 |
| | **+ GAN** | **0.835** | **0.681** | 0.784 | **0.729** | 0.911 | **1.1%** | 0.981 | 0.951 |

[Figures: `06_test_comparison.png`, `06_roc_pr.png`]

**Answer to the research question:**
- **Validation and test agree.** LightGBM + GAN is first on both (macro-F1 0.834 vs 0.835).
- **The GAN helps the best model on Web precision.** LightGBM's Web precision rises from 0.17 to
  0.68, with recall 0.84 → 0.78. Web F1 rises from 0.28 to 0.73; SMOTE only reaches 0.34.
- **The effect depends on the model.**
  - *Random Forest:* neither method changes much.
  - *Logistic Regression:* both methods destroy Web precision (1–2%). A single linear boundary
    cannot hold 10,000 extra Web flows without also covering Benign traffic.
- **The alert view does not change.** Detection rate, FAR and both AUCs move by less than 0.005:
  Web is only 0.06% of the attacks.
- **Random Forest has slightly higher threshold-free AUCs** (PR-AUC 0.960 vs 0.951). §6.2 shows that
  LightGBM is better at the strict thresholds a SOC would use.

### 5.4 Confusion matrix of LightGBM + GAN (test)
| True ↓ / predicted → | Benign | DoS | DDoS | BruteForce | Web | Bot | Infiltration | Recall |
|---|---|---|---|---|---|---|---|---|
| Benign | 1,563,887 | 325 | 14 | 1 | 40 | 329 | 16,851 | 0.989 |
| DoS | 133 | 29,341 | 0 | 6 | 0 | 0 | 1 | 0.995 |
| DDoS | 891 | 0 | 115,501 | 0 | 0 | 0 | 0 | 0.992 |
| BruteForce | 8 | 0 | 0 | 14,101 | 2 | 0 | 0 | 0.999 |
| Web | 23 | 0 | 0 | 0 | 98 | 4 | 0 | 0.784 |
| Bot | 4,217 | 0 | 0 | 0 | 2 | 17,338 | 123 | 0.800 |
| Infiltration | 12,545 | 1 | 0 | 0 | 2 | 4 | 5,087 | 0.288 |

[Figure: `06_confusion_matrix.png`]

**False negatives (first column): 17,817 attacks missed.**
- 70% are Infiltration and 24% are Bot.
- Infiltration flows are the ordinary traffic of a compromised host, and a quarter of them were
  identical to Benign flows (§4.1).
- Bot's periodic check-ins with its command-and-control server are short and look like normal
  connections.

**False positives (first row): 17,560 Benign flows flagged, 1.1%.**
- **96% of them are labelled Infiltration:** this is the same Benign ↔ Infiltration overlap, seen from
  the other side.
- Only 40 Benign flows are labelled Web.

**Easy families:** DoS, DDoS and BruteForce are found at ≥ 99%.

---

## 6. Security-specific analysis

### 6.1 Per-attack recall (LightGBM)
| Attack | Test flows | original | + SMOTE | + GAN |
|---|---|---|---|---|
| DDoS-LOIC-HTTP / DoS-Hulk / DoS-GoldenEye | 86,185 / 21,779 / 6,210 | 1.000 | 1.000 | 1.000 |
| BruteForce-SSH | 14,106 | 0.999 | 0.999 | 0.999 |
| DDoS-HOIC | 29,829 | 0.972 | 0.974 | 0.971 |
| DoS-Slowloris | 1,486 | 0.822 | 0.789 | 0.910 |
| DoS-SlowHTTPTest | 6 | 0.000 | 0.000 | 0.000 |
| Bot | 21,680 | 0.800 | 0.800 | 0.800 |
| Infiltration | 17,639 | 0.286 | 0.292 | 0.288 |
| Web-BruteForce | 81 | 0.840 | 0.815 | 0.753 |
| Web-XSS | 33 | 0.848 | 0.818 | 0.848 |
| Web-SQLi | 11 | 0.818 | 1.000 | 0.818 |

- **The GAN's recall loss on Web is all in Web brute force** (about 7 flows). XSS and SQL injection
  keep their recall.
- **The weak points are slow DoS, Bot and Infiltration.** Slow DoS attacks hold connections open with
  very little traffic, which looks like idle Benign connections.
- **Rare labels give no firm conclusion:** with 11 SQL injection flows, one flow is 9 points.

### 6.2 Detection rate at a fixed false-alarm rate
The threshold on P(attack) is set on validation Benign flows, then applied to test.

| Training set: GAN | target FAR 1% | 0.1% | 0.01% |
|---|---|---|---|
| LightGBM: detection / test FAR | 0.907 / 0.65% | **0.887 / < 0.005%** | 0.884 / < 0.005% |
| Random Forest | ≈ 0.89 / 0.66% | 0.858 / < 0.005% | 0.818 / < 0.005% |
| Logistic Regression | ≈ 0.64 / 1.07% | 0.171 / 0.13% | 0.001 / 0.04% |

- **A threshold beats the default decision.** Predicting the most probable class gives LightGBM a
  detection rate of 0.911 at a FAR of 1.1%. A threshold set for 0.1% FAR keeps a detection rate of
  **0.887** with a test FAR **below 0.005%**: more than 200 times fewer false alarms for 2.4 points of
  detection.
- **The detection given up is cheap:** almost only Infiltration and Bot flows, which the model misses
  anyway.
- **The thresholds transfer over time for the trees.** Their test FAR stays at or below its target,
  although test traffic comes later than validation. The baseline's test FAR is up to 4× its target.
- **At low FAR, LightGBM beats Random Forest** despite Random Forest's higher AUCs.

### 6.3 Cost of false alarms
Test holds 15% of each day's Benign flows, which gives about 1.05 M Benign flows per day on this
network. Assumption: 5 analyst minutes per alert.

| LightGBM + GAN | FAR | False alerts / day | Analyst hours / day |
|---|---|---|---|
| default decision | 1.1% | 11,700 | 976 |
| threshold at 0.1% target FAR | < 0.005% | < 53 | < 4.4 |

A 1.1% FAR sounds small but would need about 120 full-time analysts. **The operating point matters
more than the choice of model.**

### 6.4 Robustness: the `Dst Port` shortcut and a port-change evasion
We trained LightGBM *with* `Dst Port` (original training set). Then we moved the test Web attacks to
port 8080, a common alternative HTTP port; the traffic itself is unchanged.

| | macro-F1 | Web recall | Web F1 | FAR |
|---|---|---|---|---|
| main model (no `Dst Port`) | **0.770** | 0.840 | 0.280 | **1.1%** |
| with `Dst Port` | 0.760 | 0.872 | 0.305 | 3.1% |
| with `Dst Port`, Web moved to port 8080 | 0.723 | **0.120** | 0.048 | 3.1% |

- **On later traffic, the port does not even help:** macro-F1 falls and the FAR triples.
- **A trivial evasion breaks the port-based model:** Web recall falls to 0.12, so 7 Web attacks in 8
  pass unnoticed.
- **Our main model is immune to this evasion by design,** because it does not see the port.

---

## 7. Explainability

### 7.1 SHAP analysis (LightGBM + GAN)
SHAP [11] (TreeExplainer) on all 125 Web test flows plus 2,000 other test flows.

| Rank | All flows, all classes (mean \|SHAP\|) | Real Web flows → "Web" output |
|---|---|---|
| 1 | Fwd Seg Size Min (0.66) | Init Fwd Win Byts (1.76) |
| 2 | Init Fwd Win Byts (0.42) | Bwd IAT Std (1.37) |
| 3 | Bwd Seg Size Avg (0.42) | Fwd Pkt Len Std (1.36) |
| 4 | Fwd Seg Size Avg (0.21) | Fwd IAT Min (1.24) |
| 5 | Fwd Pkt Len Max (0.20) | Fwd Seg Size Avg (1.07) |

[Figures: `06_shap_importance.png`, `06_shap_web.png`]

### 7.2 Security interpretation
- **TCP fingerprints come first** (`Fwd Seg Size Min`, `Init Fwd Win Byts`).
  - They are set by the operating system and the tool that open the connection. In the testbed, a few
    attacker machines produce all attacks, so one window size almost names the attacker.
  - **This is the model's main weakness.** These values are a property of the testbed, not of the
    attack. Another OS or one kernel setting changes them. It is a less visible version of the `Dst
    Port` shortcut.
- **Payload shape comes next for Web** (`Fwd Pkt Len Std`, `Fwd Seg Size Avg`).
  - Web attacks send requests of varying size: login attempts, injected scripts or SQL fragments.
  - These features describe the attack itself and are hard to change without changing it.
- **Timing is the third clue** (`Bwd IAT Std`, `Fwd IAT Min`).
  - Automated tools send requests at a regular, machine-like rhythm, and the server's answers follow
    it.
  - An attacker can add delays, at the cost of a slower attack.

---

## 8. Discussion

### 8.1 Limitations and threats to validity
- **One testbed, one year (2018), scripted benign traffic.** The results are not a measure of
  performance on a real network. A cross-dataset test (e.g. on CIC-IDS2017 or UNSW-NB15) was not done.
- **Few rare-class samples.** Test has 125 Web flows (11 SQL injections). We used one training run
  and one GAN per setting, so there are no confidence intervals. The GAN's gain (Web F1 0.28 → 0.73)
  is large and holds on both validation and test, but its exact size is uncertain.
- **The GAN only helps gradient boosting.** It does not help Random Forest and harms the linear
  baseline: synthetic data is not a model-independent fix.
- **Label quality.** Infiltration and Bot are labelled per host, and some Web labels lie outside their
  documented windows. Part of the "errors" are label noise, not model mistakes.
- **Testbed shortcuts remain** (TCP fingerprints, §7.2).
- **Training on a sample** (300,000 Benign) to fit Colab's CPU. More data could change the ranking of
  the trees.

### 8.2 Operational deployment
- **Latency** (Colab CPU, 2 cores):

  | Model | Flows per second (batches of 100,000) | ms per single flow |
  |---|---|---|
  | Logistic Regression | 523,707 | 3.5 |
  | Random Forest | 55,874 | 33.4 |
  | LightGBM | 5,462 | 4.9 |

  All models handle far more than this network's average of 13.7 flows per second. One flow at a
  time, Random Forest (33 ms per flow) would fall behind during a DDoS burst; scoring flows in
  micro-batches (e.g. every 100 ms) solves it.

- **Threshold:** set it on recent traffic of the target network, and re-check it regularly.
- **Concept drift:** retrain on the target network's own traffic. Its benign traffic differs from the
  testbed's.
- **Complementary tools:** Infiltration and Bot need host-based detection and correlation of a host's
  flows over time. A per-flow classifier cannot see them.
- **Demo** (`07_demo.ipynb`): the final IDS reads a CSV of unlabelled flows and raises alerts with the
  family and the three main SHAP reasons.

### 8.3 Ethical aspects
- **Data:** only a public research dataset was used. IP addresses and flow identifiers were removed at
  ingestion, and no raw data is published in the repository.
- **No live traffic:** no attack was generated and no system was tested.
- **Synthetic attack flows:** they are statistical feature vectors, not packets. They cannot be
  replayed against a network.
- **Human review:** an IDS with a 1% FAR would drown analysts and erode trust in alerts. Alerts must
  stay decisions for a human, with the explanation shown.

---

## 9. Conclusion and future work

**What we found:**
1. The Vanilla GAN improves the best model, LightGBM, on the rarest family. Web F1 rises from 0.28
   to 0.73, mainly through precision. SMOTE gives much less (0.34), and neither method helps Random
   Forest. Synthetic data must be evaluated per model.
2. Data cleaning matters as much as modelling. 26% of the flows were duplicates, and two "attacks"
   were a few patterns repeated hundreds of thousands of times.
3. In operation, **the threshold matters more than the model**. A threshold set on validation cuts
   false alarms more than 200 times for 2.4 points of detection.
4. Excluding `Dst Port` protects against a trivial evasion. SHAP shows that TCP fingerprints are the
   next shortcut to remove.

**Future work:**
- several runs and seeds, to give confidence intervals;
- a conditional or tabular GAN (CTGAN), and augmentation of Bot and Infiltration;
- removing the TCP fingerprint features, and a cross-dataset test;
- per-host aggregation of flows, to detect Infiltration and Bot.

---

## References

[1] I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", *Proc. 4th Int. Conf. on Information Systems Security and Privacy (ICISSP)*, pp. 108–116, 2018. doi:10.5220/0006639801080116

[2] J. L. Leevy, T. M. Khoshgoftaar, "A survey and analysis of intrusion detection models based on CSE-CIC-IDS2018 Big Data", *Journal of Big Data*, vol. 7, art. 104, 2020. doi:10.1186/s40537-020-00382-x

[3] G. Engelen, V. Rimmer, W. Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study", *IEEE Security and Privacy Workshops (SPW)*, pp. 7–12, 2021. doi:10.1109/SPW53761.2021.00009

[4] L. Liu, G. Engelen, T. Lynar, D. Essam, W. Joosen, "Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018", *IEEE Conf. on Communications and Network Security (CNS)*, pp. 254–262, 2022. doi:10.1109/CNS56114.2022.9947235

[5] R. Sommer, V. Paxson, "Outside the Closed World: On Using Machine Learning for Network Intrusion Detection", *IEEE Symposium on Security and Privacy*, pp. 305–316, 2010. doi:10.1109/SP.2010.25

[6] D. Arp, E. Quiring, F. Pendlebury, A. Warnecke, F. Pierazzi, C. Wressnegger, L. Cavallaro, K. Rieck, "Dos and Don'ts of Machine Learning in Computer Security", *31st USENIX Security Symposium*, pp. 3971–3988, 2022.

[7] N. V. Chawla, K. W. Bowyer, L. O. Hall, W. P. Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique", *Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, 2002. doi:10.1613/jair.953

[8] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, Y. Bengio, "Generative Adversarial Nets", *Advances in Neural Information Processing Systems 27 (NIPS 2014)*, pp. 2672–2680.

[9] L. Xu, M. Skoularidou, A. Cuesta-Infante, K. Veeramachaneni, "Modeling Tabular data using Conditional GAN", *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*, pp. 7335–7345.

[10] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, T.-Y. Liu, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, pp. 3146–3154.

[11] S. M. Lundberg, S.-I. Lee, "A Unified Approach to Interpreting Model Predictions", *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, pp. 4765–4774.

Dataset: CSE-CIC-IDS2018, Communications Security Establishment and Canadian Institute for Cybersecurity, https://www.unb.ca/cic/datasets/ids-2018.html

---

## AI-assistance declaration

**Tool:** Claude (Anthropic), used as an assistant through Claude Code.

**What it was used for:**
- explaining concepts and libraries (GAN training, SMOTE, SHAP, threshold selection, time-aware splitting);
- suggesting code and helping to debug the notebooks and the `src/` modules;
- proposing wording and structure for the step reports, this report and the slides;
- finding the bibliographic details of the references (venue, pages, DOI).

**What remained my own work and responsibility:** the choice of topic, dataset and research question;
the decisions at each step (cleaning rules, split, features, models, metrics); running every notebook
on Google Colab; reading the outputs and interpreting the results.

**What I checked:** every number in this report against the outputs of my own Colab runs; that the
code I submit runs and that I can explain each part of it; the references against the publishers'
pages. All final choices and any remaining errors are mine.
