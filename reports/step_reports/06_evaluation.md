# Step 6: Final evaluation, security analysis, explainability, latency

## Goal
Measure the 9 models of step 5 **once** on the untouched test split. Then analyse the results from a
security point of view: errors, operating point, attack families, cost of false alarms, robustness to a
simple evasion, explainability and latency.

## Method (`src/evaluate.py`, `notebooks/06_evaluation.ipynb`)
- **Test split:** 1,780,875 flows (88.8% Benign, 199,428 attacks, 125 Web), the last 15% of every
  (day, class) in time. It was never used before.
- **No choice is made on test.** The best model, **LightGBM trained with GAN flows**, was picked on
  validation in step 5, and every alert threshold below is set on validation Benign flows.
- **Scores:** macro and Web precision/recall/F1; the alert view (any attack vs Benign): detection rate,
  false alarm rate (FAR), ROC-AUC and PR-AUC of the score 1 − P(Benign).
- **Security analyses:**
  - confusion matrix (false negatives, false positives);
  - detection rate at a fixed FAR (1%, 0.1%, 0.01%);
  - recall per attack label;
  - cost of false alarms in analyst hours;
  - `Dst Port` shortcut and a port-change evasion;
  - SHAP;
  - latency.

## Results

### 1. The 9 models on test
| Model | Training set | macro-F1 | Web precision | Web recall | Web F1 | Detection rate | FAR | Alert ROC-AUC | Alert PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | original | 0.675 | 0.661 | 0.296 | 0.409 | 0.842 | 8.1% | 0.937 | 0.776 |
| | + SMOTE | 0.619 | 0.013 | 0.680 | 0.026 | 0.842 | 8.5% | 0.935 | 0.766 |
| | + GAN | 0.622 | 0.019 | 0.648 | 0.036 | 0.842 | 8.3% | 0.936 | 0.772 |
| Random Forest | original | 0.774 | 0.232 | 0.752 | 0.355 | 0.912 | 1.8% | 0.986 | 0.957 |
| | + SMOTE | 0.771 | 0.206 | 0.776 | 0.326 | 0.912 | 1.8% | 0.986 | 0.958 |
| | + GAN | 0.770 | 0.203 | 0.760 | 0.320 | 0.912 | 1.8% | **0.986** | **0.960** |
| LightGBM | original | 0.770 | 0.168 | **0.840** | 0.280 | 0.910 | 1.1% | 0.980 | 0.950 |
| | + SMOTE | 0.779 | 0.212 | 0.832 | 0.338 | 0.910 | 1.1% | 0.979 | 0.950 |
| | **+ GAN** | **0.835** | **0.681** | 0.784 | **0.729** | 0.911 | **1.1%** | 0.981 | 0.951 |

Detection rate, FAR and the two AUCs describe the **alert** (any attack vs Benign, score 1 − P(Benign)).

**Reading: the answer to the project's question.**
- **Validation and test agree.** LightGBM + GAN is first on both (macro-F1 0.834 → 0.835), and
  the order of the other models is the same. The validation choice was not luck.
- **The GAN helps the best model where it matters.** LightGBM's Web precision goes from 0.17 to 0.68
  (4×) for a loss of 6 points of recall (0.84 → 0.78). Web F1 rises from 0.28 to 0.73. SMOTE brings
  only 0.28 → 0.34.
- **The gain depends on the model.**
  - *Random Forest:* the GAN and SMOTE change almost nothing (≤ 3 points).
  - *Logistic Regression:* both destroy Web precision (1–2%). A linear boundary cannot fit 10,000
    extra Web flows without covering Benign traffic too.
- **Why the GAN beats SMOTE here.** SMOTE's flows lie between real Web flows (12.6% exact copies,
  step 4), so they add almost nothing new. The GAN's flows are more varied and teach LightGBM a
  tighter Web region, which excludes many Benign flows.
- **The alert view barely depends on the training set.** Detection rate, FAR and both AUCs move by
  less than 0.005 with SMOTE or the GAN: Web is 0.06% of the attacks, so the synthetic Web flows only
  change *which family* is named, not *whether* an alert is raised.
- **Random Forest has the best threshold-free alert score** (ROC-AUC 0.986, PR-AUC 0.96, against 0.981
  and 0.95 for LightGBM). The AUCs average over every threshold, including very permissive ones; at the
  strict thresholds a SOC would use (§3), LightGBM is ahead. The baseline is far behind (PR-AUC 0.77).
- **Caution:** 125 Web flows in test, one training run per setting, one GAN. A few flows move Web
  precision by several points.

### 2. Confusion matrix of LightGBM + GAN
| True ↓ / predicted → | Benign | DoS | DDoS | BruteForce | Web | Bot | Infiltration | Recall |
|---|---|---|---|---|---|---|---|---|
| Benign | **1,563,887** | 325 | 14 | 1 | 40 | 329 | 16,851 | 0.989 |
| DoS | 133 | **29,341** | 0 | 6 | 0 | 0 | 1 | 0.995 |
| DDoS | 891 | 0 | **115,501** | 0 | 0 | 0 | 0 | 0.992 |
| BruteForce | 8 | 0 | 0 | **14,101** | 2 | 0 | 0 | 0.999 |
| Web | 23 | 0 | 0 | 0 | **98** | 4 | 0 | 0.784 |
| Bot | 4,217 | 0 | 0 | 0 | 2 | **17,338** | 123 | 0.800 |
| Infiltration | 12,545 | 1 | 0 | 0 | 2 | 4 | **5,087** | 0.288 |

**False negatives (first column): 17,817 attacks missed.**
- **Infiltration is 70% of them** (12,545).
- Infiltration in this dataset is the activity of an *already compromised* internal host: browsing,
  scans and transfers from inside the network.
- Step 2 found that a quarter of Infiltration flows have exactly the same features as Benign flows.
  No flow-level model can separate those.
- **Bot comes second** (4,217, 20% of Bot). Its periodic "check-in" connections to the C&C server are
  short and look like ordinary traffic.

**False positives (first row): 17,560 Benign flows flagged (1.1%).**
- **96% of them are labelled Infiltration** (16,851).
- This is the same confusion seen from the other side: Benign and Infiltration overlap. Infiltration
  is therefore the main source of *both* missed attacks and false alarms.
- **Web false alarms are rare:** only 40 Benign flows predicted Web, against 98 real Web attacks found.

**Easy families:** DoS, DDoS and BruteForce are found at ≥ 99%. They are high-volume, repetitive
attacks with clear signatures.

### 3. Detection rate at a fixed false-alarm rate
Each threshold is set on validation Benign flows so that the target share of them raises an alert,
then applied to test.

| Model (training set: GAN) | target FAR 1% | 0.1% | 0.01% |
|---|---|---|---|
| LightGBM: detection rate / test FAR | 0.907 / 0.65% | **0.887 / < 0.005%** | 0.884 / < 0.005% |
| Random Forest | ≈ 0.89 / 0.66% | 0.858 / < 0.005% | 0.818 / < 0.005% |
| Logistic Regression | ≈ 0.64 / 1.07% | 0.171 / 0.13% | 0.001 / 0.04% |

(Other training sets: within 0.01 of these values. "≈": rounded, last digit not in the export.)

**Reading: the most useful result for a SOC.**
- **The default decision is a poor operating point.** Predicting the most probable class gives
  LightGBM a detection rate of 0.911 at a FAR of 1.1%.
- **A threshold set on validation does much better.** It keeps a detection rate of **0.887** while
  the test FAR falls **below 0.005%**: false alarms are divided by more than 200 for 2.4 points of
  detection.
- **Why so cheap:** the attacks given up are almost only Infiltration and some Bot flows, which the
  model misses anyway.
- **At strict thresholds LightGBM beats Random Forest** (0.887 vs 0.858 at 0.1% FAR; 0.884 vs 0.818 at
  0.01%), although Random Forest has the higher AUCs. The low-FAR end of the curve is the part that
  matters in operation.
- **The thresholds transfer well over time for the trees.** The test FAR stays at or below its
  target, although test comes later in each day than validation.
- **They transfer poorly for Logistic Regression:** its test FAR is up to 4× its target.

### 4. Recall per attack label (LightGBM)
| Label | Test flows | original | + SMOTE | + GAN |
|---|---|---|---|---|
| DDoS-LOIC-HTTP | 86,185 | 1.000 | 1.000 | 1.000 |
| DDoS-HOIC | 29,829 | 0.972 | 0.974 | 0.971 |
| DDoS-LOIC-UDP | 378 | 0.952 | 0.918 | 0.944 |
| DoS-Hulk | 21,779 | 1.000 | 1.000 | 1.000 |
| DoS-GoldenEye | 6,210 | 1.000 | 1.000 | 1.000 |
| DoS-Slowloris | 1,486 | 0.822 | 0.789 | **0.910** |
| DoS-SlowHTTPTest | 6 | 0.000 | 0.000 | 0.000 |
| BruteForce-SSH | 14,106 | 0.999 | 0.999 | 0.999 |
| BruteForce-FTP | 5 | 1.000 | 1.000 | 1.000 |
| Bot | 21,680 | 0.800 | 0.800 | 0.800 |
| Infiltration | 17,639 | 0.286 | 0.292 | 0.288 |
| Web-BruteForce | 81 | **0.840** | 0.815 | 0.753 |
| Web-XSS | 33 | 0.848 | 0.818 | 0.848 |
| Web-SQLi | 11 | 0.818 | 1.000 | 0.818 |

**Reading:**
- **The GAN's recall loss is all in Web-BruteForce** (−7 points, about 7 flows). XSS and SQL
  injection keep the same recall.
- **SQL injection is found 9 times out of 11**, and 11 with SMOTE. With 11 flows, one flow is 9
  points: no conclusion can be drawn between the training sets.
- **Slow DoS attacks are the weak spot of the DoS family.** Slowloris and SlowHTTPTest keep
  connections open with very little traffic, which looks like idle Benign connections.
  - SlowHTTPTest: all 6 test flows missed (too few flows to learn from).
  - Slowloris: the GAN model raises recall from 0.82 to 0.91. This is a side effect: the Web flows
    are slow HTTP connections too.

### 5. Cost of false alarms
Test holds 15% of each day's Benign flows, which gives about **1,054,000 Benign flows per day** on this
network. Assumption: 5 minutes of analyst time per alert.

| Model (GAN) | FAR | False alerts per day | Analyst hours per day | Attacks missed (test) |
|---|---|---|---|---|
| Logistic Regression | 8.3% | 87,600 | 7,300 | 31,440 |
| Random Forest | 1.8% | 19,200 | 1,600 | 17,548 |
| LightGBM | 1.1% | 11,700 | **976** | 17,817 |
| LightGBM, threshold at 0.1% FAR (§3) | < 0.005% | **< 53** | **< 4.4** | ≈ 22,500 |

**Reading:**
- **An accuracy-style result is not usable as is.** A 1.1% FAR looks small, but it means about 976
  analyst hours per day: roughly 120 full-time analysts for one small network. This is the
  base-rate problem.
- **A threshold makes the model deployable.** The threshold of §3 brings the load under one analyst
  for half a day, for about 4,700 more missed flows. Those flows are mostly Infiltration, missed
  anyway.
- **What is still missed needs other tools.** Infiltration and Bot activity are better found by
  host-based detection and by correlating several flows of the same host over time.

### 6. Robustness: the `Dst Port` shortcut and a port-change evasion (LightGBM, original training set)
| | macro-F1 | Web precision | Web recall | Web F1 | Detection rate | FAR |
|---|---|---|---|---|---|---|
| main model (no `Dst Port`) | **0.770** | 0.168 | 0.840 | 0.280 | 0.910 | **1.1%** |
| with `Dst Port` | 0.760 | 0.185 | 0.872 | 0.305 | 0.919 | 3.1% |
| with `Dst Port`, Web moved to port 8080 | 0.723 | 0.030 | **0.120** | 0.048 | 0.919 | 3.1% |

**Reading: excluding `Dst Port` in step 3 was the right choice.**
- **On test, the port does not even help.** In step 3 (validation, Random Forest) it raised macro-F1
  a little. Here, with LightGBM on later traffic, macro-F1 *falls* (0.770 → 0.760) and the FAR almost
  triples (1.1% → 3.1%). What the model learns about ports in the testbed does not carry over in time.
- **A trivial evasion breaks it.** Moving the Web attacks to port 8080 changes nothing in the attack
  itself, yet Web recall falls from 0.87 to **0.12**: 7 Web attacks in 8 pass unnoticed.
- **Our main model is immune to this evasion by design**, because it does not see the port.

### 7. Explainability (SHAP, LightGBM + GAN)
Mean |SHAP| over all 125 Web test flows plus 2,000 other flows.

| Rank | All flows, all classes | Real Web flows → "Web" output |
|---|---|---|
| 1 | Fwd Seg Size Min (0.66) | Init Fwd Win Byts (1.76) |
| 2 | Init Fwd Win Byts (0.42) | Bwd IAT Std (1.37) |
| 3 | Bwd Seg Size Avg (0.42) | Fwd Pkt Len Std (1.36) |
| 4 | Fwd Seg Size Avg (0.21) | Fwd IAT Min (1.24) |
| 5 | Fwd Pkt Len Max (0.20) | Fwd Seg Size Avg (1.07) |
| 6 | Fwd IAT Tot (0.20) | Bwd Pkts/s (0.90) |
| 7 | Init Bwd Win Byts (0.19) | Flow IAT Min (0.87) |

**Security reading:**
- **TCP fingerprints are the model's first clue**, for all classes (`Fwd Seg Size Min`,
  `Init Fwd Win Byts`) and for Web (`Init Fwd Win Byts`).
  - These describe the TCP stack of the machine that opens the connection. In the testbed, a few
    attacker machines with the same operating system and tools produce all the attacks, so a given
    window size almost "names" the attacker.
  - In the beeswarm plot, one specific value of `Init Fwd Win Byts` pushes flows strongly towards Web.
  - **This is the main weakness of the model.** These values are a property of the testbed, not of
    the attack: an attacker using another OS or changing one kernel setting changes them. It is the
    same kind of shortcut as `Dst Port`, but less obvious.
- **Payload shape comes next for Web** (`Fwd Pkt Len Std`, `Fwd Seg Size Avg`).
  - Web attacks send requests of varying size: login attempts, then injected scripts or SQL
    fragments.
  - These features describe the attack itself. They are hard to change without changing the attack.
- **Timing is the third clue** (`Bwd IAT Std`, `Fwd IAT Min`, `Flow IAT Min`).
  - Automated tools send requests at a regular, machine-like rhythm, and the server's answers follow
    the same rhythm.
  - An attacker can slow down or add random delays, at the cost of a slower attack.
- **What it means for deployment:**
  - retrain on traffic from the target network;
  - test the model against attacks launched from other operating systems;
  - consider removing the TCP fingerprint features, as was done for `Dst Port`, and measuring what it
    costs.

### 8. Latency
Measured on Colab's CPU (2 cores). "Single flow" = one prediction call per flow, as a live sensor that
does not batch would do.

| Model | Flows per second (batch of 100,000) | ms per single flow |
|---|---|---|
| Logistic Regression | 523,707 | 3.5 |
| Random Forest | 55,874 | 33.4 |
| LightGBM | 5,462 | 4.9 |

**Reading:**
- **Batch processing is fast enough for every model.** This network produced on average **13.7
  flows per second**, and LightGBM, the slowest in batch, handles 400× more.
- **One flow at a time is the limit.** Random Forest needs 33 ms per flow, about 30 flows per second:
  only twice the average rate. During an attack burst (DDoS produces thousands of flows per second)
  the sensor would fall behind.
- **The fix is micro-batching.** Score the flows collected every 100 ms in one call, which costs
  ≤ 100 ms of extra delay.
- **The per-flow time is mostly fixed overhead.** Most of it is the cost of calling the Python library
  (≈ 3.5 ms even for the linear model), not the model itself.
- **LightGBM is fast enough for real time.** It needs 4.9 ms per flow with 300 trees × 7 classes.

## Conclusion of step 6
1. **Best model: LightGBM trained with GAN flows.** On test, macro-F1 is 0.835 and Web F1 is 0.73,
   against 0.28 without augmentation. It was chosen on validation, and test confirms it.
2. **The Vanilla GAN mainly improves Web *precision*,** and only for gradient boosting. SMOTE barely
   helps. Neither method helps Random Forest, and both break the linear baseline.
3. **The hard cases are Infiltration and Bot.** They overlap with normal traffic at the flow level and
   cause most errors in both directions.
4. **The operating point matters more than the model.** A threshold set on validation divides false
   alarms by more than 200 for −2.4 points of detection, which makes the system usable by a SOC.
5. **The model still relies on testbed shortcuts.** Excluding `Dst Port` protects against a trivial
   evasion, but SHAP shows that TCP fingerprints play a similar role. They are the main limit to
   generalisation.
6. **Latency is compatible with a live sensor** if flows are scored in small batches.

## Limits
- One test split from one testbed (2018, simulated network, a few attacker machines).
- 125 Web test flows; one training run and one GAN per setting, so no confidence intervals.
- The 5-minute cost per alert is an assumption.
- The latency figures come from a shared Colab CPU.
