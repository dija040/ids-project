# Step 4: Vanilla GAN augmentation of the Web family

## Goal
Generate realistic synthetic Web-attack flows to rebalance the training set, check their quality, and
prepare the augmented training data for step 5. SMOTE is built the same way as the classical reference.

## Why the Web family only
After deduplication (step 2), every other attack family has tens of thousands of training flows. Web
has **597** (384 Brute Force-Web, 159 XSS, 54 SQL injection) against 1 M Benign, a ratio of 1 : 1,675.
It is the only family where a classifier lacks examples. (Version 1 of the proposal planned one GAN per
minority class; the data showed that only Web needs one.)

## Method (`src/gan.py`, `notebooks/04_gan.ipynb`)
All fitting uses the **Web flows of the training split** only. The validation split is used to judge
quality and usefulness. The test split is not opened.

1. **Representation** (shared by the GAN and SMOTE): the features selected in step 3 go through a signed
   log, sign(x)·log(1+|x|), then min-max scaling to [-0.9, 0.9]. The inverse transform clips to that range
   and maps back to real units, so every synthetic value stays in the observed range. Integer features
   are rounded; features with ≤ 20 distinct values (e.g. `Init Fwd Win Byts`) are snapped to a real value.
2. **Vanilla GAN** (Goodfellow et al., 2014): generator MLP 16 → 64 → 64 → k (tanh), discriminator MLP
   k → 64 → 32 → 1 (dropout 0.3), binary cross-entropy, Adam (lr 2e-4, β₁ = 0.5), batch 64,
   2,000 epochs, non-saturating generator loss, one-sided label smoothing (real target 0.9).
   No conditioning, no Wasserstein loss, no gradient penalty.
3. **Checkpoint selection:** every 25 epochs, 2,000 flows are generated and scored by the mean
   per-feature Wasserstein distance to the real training flows; the best generator is kept.
4. **SMOTE** (Chawla et al., 2002): new flow = x + u·(x_nn − x), u ~ U(0, 1), x_nn one of the 5 nearest
   Web neighbours, in the same scaled space and with the same post-processing.
5. **Pools:** 20,000 synthetic flows per method in `data/augmented/web_{gan,smote}.parquet`. Step 5 draws
   from them (`gan.augmented_train(method, n, features)`) to tune the number of synthetic flows.
6. **Quality checks:**
   - *fidelity:* per-feature Wasserstein distance and KS statistic, plus the Spearman correlation gap;
   - *detectability:* 5-fold ROC-AUC of a Random Forest separating real from synthetic flows;
   - *memorisation:* distance to the closest real training record (DCR) and the share of exact copies;
   - *coverage:* the nearest real attack of each synthetic flow;
   - *usefulness:* a Random Forest trained with synthetic Web flows, tested on real validation flows
     (TSTR: train on synthetic, test on real).

   The real validation Web flows serve as the reference throughout.

## Justification
- **Signed log:** flow features span up to 8 orders of magnitude (durations in µs, rates in packets/s).
  Without it, the generator would only learn the largest values.
- **The [-0.9, 0.9] margin** (found during the local test): 36–51% of Web flows carry no payload, so
  many features sit *exactly* at their minimum. A tanh almost never outputs exactly -1, but easily outputs
  "less than -0.9", which the clipping turns into that exact value. On `Bwd Seg Size Avg` the KS distance
  dropped from 0.40 to 0.16.
- **Small networks + best checkpoint** (local test): with 597 training flows, larger networks or a
  discriminator without dropout peaked early, then degraded as the discriminator overfitted. This
  instability is the textbook weakness of the vanilla GAN, which checkpoint selection mitigates.
- **SMOTE in the same space** keeps the GAN-vs-SMOTE comparison fair: only the generation mechanism differs.
- **Judging against real validation flows:** even real flows from later in the day are separable from
  the training flows (time drift), so "as good as real validation flows" is the realistic target.

## Results
_Fill in from the Colab run (sections 3, 5, 8, 9)._
- Best epoch: ___ · training time: ___
- Quality (mean W1 / correlation gap / detection AUC / DCR median / exact copies):
  real val ___ · GAN ___ · SMOTE ___
- Coverage (Brute Force / XSS / SQLi %): real ___ · GAN ___ · SMOTE ___
- Usefulness on validation (Web precision / recall / F1):
  real only ___ · GAN only ___ · SMOTE only ___ · real + 5k GAN ___ · real + 5k SMOTE ___

### Local test on data slices (indicative only)
The slices contain the same Web training flows as the full data (385 / 159 / 54). With the 15 features
selected on the slices:

| Generator setting | Best mean W1 (lower = better) |
|---|---|
| G 128-128, D 128-64, noise 32, scale [-1, 1] | 0.111 |
| same, scale [-0.9, 0.9] | 0.100 |
| noise 16 | 0.064–0.067 |
| noise 16, G 64-64, D 64-32 (**kept**) | 0.059 |
| real validation flows (reference) | 0.029 |
| SMOTE | 0.009 |

Around the kept setting, other choices gave similar scores. Changing only the random seed gave 0.054–0.076,
as much variation as changing the architecture, so the setting matters less than the instability of the
training itself. The best epoch always fell between 700 and 1,300, and quality then degraded, which
confirms the need to keep the best checkpoint. 2,000 epochs leaves margin.

On every setting, a Random Forest separates GAN flows from real ones almost perfectly (detection AUC ≈ 0.999),
but it also separates real validation flows from real training flows (AUC 0.90). SMOTE flows are not
detectable (AUC 0.37 < 0.5) because they are near-copies of real flows (median DCR 0.0006).

Full notebook run on the slices (best epoch 1,075, 3 min of training):

| | mean W1 | correlation gap | detection AUC | DCR median | exact copies |
|---|---|---|---|---|---|
| real val (reference) | 0.029 | 0.044 | 0.90 | 0.002 | 15.5% |
| GAN | 0.056 | 0.112 | 1.00 | 0.220 | 0% |
| SMOTE | 0.004 | 0.005 | 0.39 | 0.0006 | 24.1% |

Coverage (Brute Force / XSS / SQLi): real 64 / 27 / 9%, GAN 61 / 26 / 13%, SMOTE 65 / 26 / 9%. The GAN
did not collapse; all three attacks are represented.

| Training Web data (RF, validation) | Web precision | Web recall | Web F1 |
|---|---|---|---|
| real only | 0.64 | 0.85 | 0.73 |
| GAN only (TSTR) | 0.96 | 0.39 | 0.55 |
| SMOTE only | 0.96 | 0.50 | 0.65 |
| real + 5,000 GAN | 0.64 | 0.86 | 0.74 |
| real + 5,000 SMOTE | 0.67 | 0.88 | 0.76 |

**First reading.** The GAN learns a recognisable part of the Web signature: trained on GAN flows alone,
the classifier still finds 39% of real Web attacks with 96% precision. The GAN produces genuinely new
flows (no copies, t-SNE points between the real clusters), but these flows are less faithful than
SMOTE's: its histograms smooth the sharp spikes of real traffic. SMOTE is close to replaying the real
flows (24% exact copies). With a Random Forest, adding 5,000 GAN flows changes almost nothing at this
stage. Step 5 tests other models and augmentation sizes.

## Tools
PyTorch, NumPy, pandas, SciPy (Wasserstein, KS), scikit-learn (nearest neighbours, Random Forest, t-SNE).
