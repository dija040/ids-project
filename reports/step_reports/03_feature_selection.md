# Step 3: Feature selection

## Goal
Keep a small set of informative, non-redundant features for the GAN and the IDS models.

## Method (`src/features.py`)
All fitting uses the **training split** only (stratified subsample: at most 30,000 flows per family,
all 597 Web flows). The validation split is used only to choose the number of features. The test
split is not used.
1. Candidates: the 70 non-constant features minus `Dst Port` (D5).
2. Redundancy filter: for every pair with |Spearman ρ| ≥ 0.95, drop the feature with the lower
   mutual information (MI) with the family label.
3. Ranking: mean of the MI rank (filter method) and the Random Forest importance rank (embedded method).
4. Number of features k: validation macro-F1 of a Random Forest trained on the top-k features; keep
   the smallest k within 0.005 of the best score.

## Justification
- Redundant features add no information, slow training and split importance between "twins",
  which makes explanations misleading.
- A GAN must model the joint distribution of all features: fewer, non-redundant dimensions make
  this feasible with ~600 training flows.
- Two complementary ranking methods avoid depending on the biases of one (MI ignores interactions;
  impurity importance favours high-cardinality features).
- Choosing k on validation, not on train, avoids an optimistic choice; parsimony favours simpler,
  faster, more explainable models.

## Results (full run on Colab)
Subsamples: 180,597 training flows (30,000 per family, all 597 Web) and 111,880 validation flows.

### `Dst Port` is a shortcut (supports D5)
With all 70 features, `Dst Port` ranks **2nd of 70** (importance 0.086, six times a uniform share of
0.014), just behind `Fwd Seg Size Min` (0.093). Telling attacks apart by the destination port reflects the
testbed's layout (which service was attacked), not the attack's behaviour. An attacker can change it
freely, so it stays out of the main models.

### Redundancy: 69 candidates → 40 features (29 dropped)
Most dropped pairs are arithmetic identities (ρ = 1.000):
- `Tot Fwd Pkts` = `Subflow Fwd Pkts`, `TotLen Bwd Pkts` = `Subflow Bwd Byts`: CICFlowMeter almost never
  splits a flow into several subflows;
- `Fwd Pkt Len Mean` = `Fwd Seg Size Avg`, `Bwd Pkt Len Mean` = `Bwd Seg Size Avg`;
- `Pkt Len Var` = `Pkt Len Std`², and `SYN Flag Cnt` = `Fwd PSH Flags`.
Others are near-identities (ρ 0.95–0.99): `Idle Min/Mean/Max`, `Active Min/Mean/Max`, `Flow Pkts/s` vs
`Flow IAT Mean` (a rate is the inverse of a mean gap). Full list: `results/tables/03_redundant_features_dropped.csv`.

### Ranking
MI and Random Forest importance agree on the top: `Fwd Header Len` (MI rank 1, RF rank 3),
`Fwd Pkt Len Max` (3, 4) and `Fwd IAT Tot` (5, 7). They disagree on `Fwd Seg Size Min` and
`Init Fwd Win Byts`: RF ranks them 1st and 2nd, MI only 24th and 10th. These two features take few
distinct values, set by the attacking tool's TCP stack. A tree can isolate each value exactly, while
their overall dependence with the label is moderate. Combining both rankings avoids following either bias alone.

### Number of features: k = 25
| k | 5 | 10 | 15 | 20 | **25** | 30 | 40 |
|---|---|---|---|---|---|---|---|
| validation macro-F1 | 0.887 | 0.893 | 0.892 | 0.900 | **0.906** | 0.909 | 0.906 |
| validation Web F1 | 0.825 | 0.842 | 0.844 | 0.886 | **0.891** | 0.899 | 0.880 |

The best macro-F1 is 0.909 (k = 30); k = 25 is the smallest k within 0.005 of it. Beyond 30 features the
score decreases: extra features add noise. Web F1 jumps between k = 15 and k = 20, so the Web family
needs features beyond the top 15 (timing and window features).

### Selected features (25)
`Fwd Header Len`, `Fwd Pkt Len Max`, `Fwd IAT Tot`, `Init Fwd Win Byts`, `Fwd Seg Size Avg`,
`Flow Duration`, `Bwd Header Len`, `Fwd Pkt Len Std`, `Pkt Len Std`, `Subflow Bwd Byts`, `Flow Byts/s`,
`Bwd Seg Size Avg`, `Fwd Seg Size Min`, `Bwd Pkts/s`, `Flow IAT Mean`, `Subflow Fwd Pkts`, `Fwd IAT Min`,
`Init Bwd Win Byts`, `Fwd Act Data Pkts`, `Flow IAT Min`, `Bwd IAT Tot`, `Flow IAT Std`, `Bwd IAT Std`,
`Fwd IAT Std`, `RST Flag Cnt`.

**Security reading:**
- *Packet sizes and headers* (`Fwd Header Len`, `Fwd Pkt Len Max/Std`, `Fwd Seg Size Avg`): what the
  attacker sends, e.g. large HTTP requests for web attacks, tiny packets for floods.
- *TCP stack fingerprints* (`Init Fwd/Bwd Win Byts`, `Fwd Seg Size Min`): set by the attacking tool and
  OS, not by the attack itself. They are strong in this testbed but easy for an attacker to change, so
  they are a robustness risk, discussed in step 6.
- *Timing* (`Flow Duration`, IAT features, rates): the attack's rhythm. Floods are fast and regular;
  brute force repeats the same short connection.

### The cost of excluding `Dst Port` (section 8)
| Features | validation macro-F1 | validation Web F1 |
|---|---|---|
| top-25 (main) | 0.906 | 0.891 |
| top-25 + `Dst Port` | 0.912 | 0.926 |

Adding one feature, the destination port, raises Web F1 by 3.5 points. Web attacks all target the
victim's web server (port 80), so in this testbed the port alone almost identifies them. This gain does not
come from the attack's behaviour, and an attacker who uses another port (or HTTPS on 443, shared with
normal browsing) removes it. We accept a small loss on validation in exchange for a model that learns
behaviour. Step 6 measures the same gap on the test set.

### Local test on data slices (indicative only)
`Dst Port` ranked 2nd of 70 (importance 0.088 vs 0.014 for a uniform share). 26 of 69 candidates
were redundant (e.g. `Tot Fwd Pkts` ↔ `Subflow Fwd Pkts`, `Pkt Len Std` ↔ `Pkt Len Var`, ρ = 1).
