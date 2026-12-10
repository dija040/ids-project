# Defense slides: outline (11 slides, 12 minutes)

About 1 minute per slide; the demo takes about 1.5 minutes. One message per slide (the bold line),
then the figure or table that proves it.

| # | Title | Message (say it first) | On the slide | Time |
|---|---|---|---|---|
| 1 | GAN-Augmented Network Intrusion Detection | Can synthetic attack flows help an IDS detect rare attacks? | Title, name, module, topic 1, GitHub link | 0:30 |
| 2 | Problem and threat model | Rare attacks are missed, and false alarms drown analysts. | Research question; threat model: passive flow sensor, no payload / IP / port; attacker capabilities | 1:00 |
| 3 | Dataset: CSE-CIC-IDS2018 | 16.2 M flows, 78 features, 14 attacks, 155,000 : 1 imbalance. | `00_class_distribution.png`; 3 numbers in large type | 1:00 |
| 4 | What the data hides | 26% duplicates, a 12-hour clock, contradictory labels: cleaning changes everything. | `01_flows_per_hour.png` + 4 bullets: FTP 193k flows → 39 unique; Benign ↔ Infiltration conflicts; LOIC-UDP mislabelled; `Dst Port` shortcut | 1:30 |
| 5 | Method | Time-aware split, test used once, 25 features, 3 models × 3 training sets. | Pipeline diagram: clean → dedup → split 70/15/15 in time → features → GAN/SMOTE → models → test | 1:00 |
| 6 | Vanilla GAN for Web attacks | Web is the only rare family (597 flows); the GAN creates new flows without copying. | GAN architecture sketch; realism table (GAN 0% copies vs SMOTE 12.6%); `04_feature_distributions.png` (2–3 features) | 1:15 |
| 7 | Results on test | The GAN gives LightGBM 4× Web precision: Web F1 0.28 → 0.73. | `06_test_comparison.png` + small table: LightGBM original / SMOTE / GAN | 1:15 |
| 8 | Where the errors are | Infiltration is most of both the misses and the false alarms. | `06_confusion_matrix.png` (normalised); 2 bullets | 1:00 |
| 9 | Security analysis | The threshold matters more than the model, and the port is a trap. | Left: at 0.1% FAR target, 88.7% detection, < 53 false alerts/day vs 11,700. Right: `Dst Port` evasion, Web recall 0.87 → 0.12 | 1:15 |
| 10 | Explainability and latency | The model relies on TCP fingerprints: its next weakness. It is fast enough for live use. | `06_shap_importance.png`; latency table (4.9 ms per flow for LightGBM) | 1:00 |
| 11 | Live demo + conclusion | The IDS on new flows; what we learned; limits; future work. | Run `07_demo.ipynb` §3–5; 3 conclusions; limits: one testbed, 125 Web test flows, one run | 1:30 |

## Questions to prepare for (8 minutes)
- Why a time-aware split, and why deduplicate *before* splitting?
- Why only Web for the GAN? Why does the GAN help LightGBM but not Random Forest or Logistic Regression?
- Why is GAN precision better although its flows are less realistic than SMOTE's?
- Why macro-F1 to choose the model, and not accuracy?
- How was the alert threshold chosen, and why on validation?
- What is PR-AUC, and why is Random Forest's higher although LightGBM is better at low FAR?
- What does `Init Fwd Win Byts` mean, and how would an attacker evade it?
- How would you deploy this on a real network (drift, retraining, latency)?
- What are the limits of CSE-CIC-IDS2018?
