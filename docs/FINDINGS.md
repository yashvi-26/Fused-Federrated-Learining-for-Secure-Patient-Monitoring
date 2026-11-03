# Findings

Reproduction and audit of

> B. Almogadwy and A. Alqarafi, *"Fused federated learning framework for secure and
> decentralized patient monitoring in healthcare 5.0 using IoMT"*,
> **Scientific Reports** 15:24263 (2025). DOI `10.1038/s41598-025-06574-w`. CC-BY.

Every number below is read from a file in `results/`, produced by
`python -m src.experiments --all`. Nothing here is quoted from the paper's prose
without being checked against the paper's own tables.

---

## 0. What the paper claims

| Claim | Where |
|---|---|
| 98.21% accuracy, 1.79% miss rate | abstract, Table 2 (N=280) |
| 95.83% accuracy, 4.17% miss rate | Table 3 (N=120) |
| 96.81% precision | Table 5 |
| 95% privacy improvement | Table 5 |
| Inference-attack success 45% to under 5% | §Results |
| +15% computational overhead from encryption | §Results |
| RTS-DELM, 128/64/32 hidden units | §Proposed methodology |

## 0.1 The dataset, identified

The paper never names its dataset. It reports 400 records split 280/120, with
class totals of 250 positive and 150 negative. That is exactly the **UCI Chronic
Kidney Disease** set (ID 336): 400 records, 24 features, 250 `ckd` / 150 `notckd`.
`src/data.py` downloads it from the UCI archive and reproduces those totals, so the
rest of this document compares like with like.

The raw ARFF is malformed in three ways (embedded tabs in 15 rows, two rows with a
trailing comma, one row with a spurious empty field). All three are fixed by one
rule: drop empty tokens, because missing values in this file are always `?` and
never empty. See `clean_rows()`.

---

## Finding 1 - the method is specified twice, incompatibly

Section *Proposed methodology*, step 3, says local training computes the output
weights with the **Moore-Penrose pseudoinverse**. That is an Extreme Learning
Machine: hidden weights are random and frozen, there is no gradient descent, and
training is one linear solve.

The hyperparameter paragraph of the same paper says **Adam, learning rate 0.001,
batch size 32, 100 epochs**, ReLU and sigmoid activations. That is backpropagation.

An ELM has no epochs and an Adam-trained network has no pseudoinverse. Only one of
these can be the system that produced Tables 2-4, and the paper does not say which.
So we built both, plus the two readings of "three hidden layers" that the ELM branch
admits (`results/e2_variants_summary.csv`, 10 seeds, test set):

| Implementation | Train acc | **Test acc** (mean +/- sd) | Precision |
|---|---|---|---|
| A1 Random stacked ELM 128/64/32 (step 3, read literally) | 94.00 | **90.33 +/- 2.61** | 95.46 |
| A2 Deep ELM via ELM-autoencoders 128/64/32 (canonical) | 97.71 | **97.25 +/- 1.62** | 99.59 |
| A3 Single-layer ELM, 1024 units | 100.00 | **96.58 +/- 0.61** | 100.00 |
| B MLP, Adam, lr 0.001, batch 32, 100 epochs (hyperparameters) | 100.00 | **98.67 +/- 0.43** | 100.00 |
| *Paper* | *98.21* | *95.83* | *96.81* |

The paper's reported accuracy sits **between two mutually exclusive readings of its
own method**: 7.0 points above the literal ELM reading and 2.8 points below the
backprop reading. Both are reachable; neither is what the paper describes, because
the paper describes both.

A1 is low for an understandable reason, and it is a result about the architecture,
not a bug: stacking *untrained* random ReLU projections 128 -> 64 -> 32 discards
information at every layer, and by 32 dimensions little survives. The canonical
Deep ELM (Tang, Deng & Huang, *IEEE TNNLS* 27(4):809-821, 2016) avoids this by
pretraining each layer as an autoencoder, so each layer preserves its input. That is
A2, and it recovers 7 points. The paper cites "deep ELM" but specifies neither
construction.

## Finding 2 - the headline number is a training score

98.21% is the accuracy on the 280 records the model was fitted on (Table 2, N=280).
It is the number in the abstract and in the conclusion. The held-out number is
95.83% (Table 3, N=120). Reporting a training score as the headline result is not
an error in the arithmetic; it is a presentation choice that inflates the comparison
in Table 5, where it is placed beside other papers' test accuracies.

`results/e2_variants_summary.csv` reports both columns for every variant, and
`results/fig3_train_vs_validation.png` plots them side by side. Our A3 and B
variants reach 100.00% on train and 96.58 / 98.67% on test -- the same gap, honestly
labelled.

## Finding 3 - Table 5's precision does not follow from the paper's own confusion matrices

Table 5 reports precision 96.81%. Precision is TP / (TP + FP). From the paper's own
tables:

* Table 2 (training, N=280): TP = 170, FP = 1 -> precision = **99.42%**
* Table 3 (validation, N=120): TP = 71, FP = 0 -> precision = **100.00%**

Neither is 96.81%, and no weighting of the two produces it. `src/metrics.py`
asserts the accuracy and miss-rate arithmetic of both tables reproduces exactly
(98.21 / 1.79 and 95.83 / 4.17), so the confusion matrices themselves are
self-consistent -- the precision figure simply does not come from them.

## Finding 4 - "95% privacy improvement" has no measurable baseline

The paper names homomorphic encryption and secure multi-party computation but
specifies no scheme, no key size, no protocol and no threat model, and runs no
attack. It then reports that inference-attack success falls from 45% to under 5%.

We implemented the standard loss-threshold membership-inference attack (Yeom et al.,
*IEEE CSF* 2018) and measured its AUC. AUC 0.5 means the attacker cannot distinguish
a training patient from an unseen one; 1.0 means perfect identification
(`results/e8_privacy_mia.csv`):

| Model | MIA AUC (5 seeds) |
|---|---|
| A1 random stacked ELM | 0.500 |
| A2 Deep ELM-AE | 0.481 |
| A3 single-layer ELM | 0.533 |
| B Adam MLP | 0.498 |
| Federated ELM, plaintext aggregation | 0.526 |
| Federated ELM, Paillier aggregation | 0.526 (bit-identical) |

**The baseline leakage is already at chance.** There is no 45% attack success to
reduce. On a 400-record dataset with a 24-dimensional input and a model whose train
and test accuracies are close, there is very little to memorise.

The deeper point is a category error that the paper's framing invites: encryption of
the *updates* protects the aggregating server from seeing individual contributions.
It does not change what the *final model* leaks, because the final model is
identical either way -- we verified it is bit-identical, which is why the two
federated rows above agree to the digit. Reporting "95% privacy improvement" from
adding HE conflates two different protections.

Adding Gaussian noise does move the needle, in the wrong direction for utility:

| Gaussian sigma | MIA AUC | Test accuracy |
|---|---|---|
| 0.0 | 0.526 | 87.50 |
| 0.1 | 0.527 | 86.67 |
| 0.5 | 0.527 | 85.83 |
| 1.0 | 0.527 | 83.33 |
| 2.0 | 0.540 | 80.83 |

Noise costs 6.7 accuracy points and buys no measurable privacy here, because there
was none to buy. (This is a DP-style *mechanism*, not a DP *guarantee*: we report no
epsilon, as calibrating one needs a sensitivity bound we have not derived.)

## Finding 5 - "+15% computational overhead" is off by orders of magnitude

We implemented both primitives the paper names and timed them
(`results/e7_crypto_overhead.csv`, same machine, same payload):

| Payload | Scheme | Time | Overhead vs plaintext | Bandwidth |
|---|---|---|---|---|
| beta, 32x2 = 320 values | plaintext sum | 0.01 ms | - | 2.5 KiB |
| beta, 32x2 | pairwise additive masking | 0.35 ms | +3,307% | 2.5 KiB (unchanged) |
| beta, 32x2 | Paillier, 1024-bit | 7.19 s | ~7x10^7 % | 80 KiB (**32x**) |
| beta, 32x2 | Paillier, 2048-bit | 49.42 s | ~5x10^8 % | 160 KiB (**64x**) |
| sufficient statistics, 32x34 | Paillier, 1024-bit | 121.2 s | - | 1.33 MiB (**32x**) |

Paillier ciphertext is `2 x key_size` bits per value regardless of the plaintext, so
32x bandwidth inflation at 1024-bit keys is structural, not an implementation
artefact. The published literature agrees that naive Paillier FL is orders of
magnitude more expensive -- it is the entire motivation for BatchCrypt (USENIX ATC
2020) and FLASHE, which exist to batch many values into one ciphertext. A +15%
figure is not reachable with the scheme the paper names.

Pairwise additive masking *is* cheap in bandwidth (masks are the same size as the
payload, so 1.0x) and its +3,307% time overhead is 0.35 ms in absolute terms -- it is
a large multiple of an almost-free operation. If the paper means masking-based
secure aggregation (Bonawitz et al., *ACM CCS* 2017) rather than HE, then "+15%" is
plausible in spirit but the paper says homomorphic encryption.

Both primitives are verified correct, not just fast: masked aggregation reconstructs
the true sum to 5.1e-13 and Paillier to 8.8e-07 (fixed-point quantisation at
2^20), asserted in `src/crypto.py`.

## Finding 6 - one split, no intervals, 400 records

The paper reports a single 70/30 split and no variance. With 400 records, one split
is 120 test points, so one patient is 0.83 accuracy points. We ran 10 seeds x
stratified 5-fold = 50 folds per model (`results/e6_cv_summary.csv`):

| Model | CV accuracy (mean +/- sd over folds) | 95% CI of the mean |
|---|---|---|
| A1 random stacked ELM | 92.13 +/- 3.15 | [91.25, 93.00] |
| A2 Deep ELM-AE | 97.15 +/- 2.01 | [96.59, 97.71] |
| A3 single-layer ELM | 97.50 +/- 1.73 | [97.02, 97.98] |
| B Adam MLP | 99.20 +/- 0.90 | [98.95, 99.45] |

The confidence interval is for the *mean* over 50 folds. The paper reports *one*
split, which must be compared with the fold-to-fold spread (the sd column), not with
the interval: the paper's 95.83% is within one sd of A2, so it is consistent with the
autoencoder reading. An earlier version of this section compared it with the
intervals and called it outside all of them; that was the wrong comparison. The
fold-to-fold spread (up to 3.15 points for A1) is larger than most of the gaps
Table 5 uses to rank methods against each other.

---

# What we added

## Improvement 1 - exact federated aggregation (the main contribution)

The paper's architecture averages model weights at the server (FedAvg). For an ELM
this is the wrong algorithm, and the reason is structural. The ridge solution is

    beta = (sum_k H_k' H_k + I/C)^-1 (sum_k H_k' T_k)

The data enters **only** through two quantities that are plain sums over samples. If
each client uploads `A_k = H_k' H_k` (32x32) and `B_k = H_k' T_k` (32x2), the server
sums them and solves once -- and obtains the **exact centralised solution**, not an
approximation. The mean of several least-squares solutions is not the solution of
the pooled problem; the sum of their sufficient statistics is.

`src/fl.py` asserts equality with centralised training to 1e-8 for 2, 5 and 10
clients. We then extended the same argument to the autoencoder layers, which at
first sight cannot be federated because they need data to pretrain: each AE layer is
*itself* a ridge solve, so the same two sums carry it, one round per layer.
`federated_deep_elm_exact` is bit-identical to centralised Deep ELM in both the
layer weights and beta (asserted to 1e-6).

Measured on the 30% validation set (`results/e4_federated_scaling.csv`):

| Nodes | Naive FedAvg, 20 rounds | Exact ELM, 1 round | **Exact Deep ELM-AE, 4 rounds** |
|---|---|---|---|
| 2 | 87.50 | 87.50 | **98.33** |
| 3 | 85.00 | 87.50 | **98.33** |
| 5 | 81.67 | 87.50 | **98.33** |
| 10 | 77.50 | 87.50 | **98.33** |
| 20 | 83.33 | 87.50 | **98.33** |

Weight averaging degrades as nodes are added -- 10 points from 2 to 10 nodes --
because each node's local problem gets smaller and more ill-conditioned. Exact
aggregation is **flat**, by construction: the result does not depend on how the data
was divided at all.

The headline comparison: **97.25 +/- 1.62% validation accuracy over 10 seeds
(98.33% on seed 42), federated across 5 hospitals in 4 rounds, with exactly the
predictions of centralised training** -- `src/fl.py` asserts identical predictions on
all 10 seeds under IID and Dirichlet 0.1 splits.

The table above is one seed. Over 10 seeds (`results/e14_fedprox.csv`, same
random-stack ELM, 20 rounds) weight averaging on an even split is close to exact
(90.00 vs 90.33); the gap opens under skew, where it falls to 66.0 +/- 16.3 while
exact stays at 90.33. FedProx, the paper's other named baseline, is one ridge term for
an ELM (`fl._local_solve` with mu > 0); it narrows that gap (71.6 / 73.5 / 77.5 for
mu = 0.1 / 1 / 10) but does not close it.

Two further consequences, both free:

* **Communication.** One round per layer instead of R rounds of iteration, and the
  payload is fixed-size: it does not grow with the number of patients a hospital
  holds. 43 KiB total for exact ELM across 5 nodes vs 51 KiB for 20 rounds of FedAvg
  that ends 6 points worse.
* **Privacy.** `A_k` and `B_k` are *sums*. Additive masking and additively
  homomorphic encryption apply to them directly and without modification -- which is
  precisely the protocol the paper claims to run but never specifies. The paper's
  weight-averaging formulation does not have this property as cleanly. Secure
  aggregation is not optional, though: see Limitation 1 below.

## Limitation 1 - a single upload gives a hospital's records away

A hospital's first-layer upload is `A_k = H'H` and `B_k = H'X` with
`H = relu(X W + b)`, and the server knows `W, b` from the shared seed. For 56
patients that is 1,344 unknowns against more than 11,000 equations. A curious server
can solve for the records: `attacks.invert_upload` fits them by least squares,
starting from a smooth softplus and sharpening it to ReLU, and
`attacks.match_records` pairs them with the true records (Hungarian assignment).
`results/e13_reconstruction.csv` reports, per hospital, the restart that best fits
the upload (the attacker's own criterion), on IID and Dirichlet 0.1 splits:
see that file for the per-hospital recovery rates, from `A_k, B_k` and from `A_k`
alone. The sum over all 280 patients, which is all secure aggregation reveals, does
not give the records back.

So the uploads are private only under secure aggregation, and screening reads
single uploads. Improvement 7 makes screening work on masked sums.

## Improvement 2 - heterogeneity, which the paper names but never tests

The paper names non-IID data as a core challenge of federated healthcare and then
evaluates only on an even split. We partitioned by Dirichlet label skew, 5 seeds per
setting (`results/e9_noniid_summary.csv`):

| Dirichlet alpha | Exact aggregation | Naive FedAvg |
|---|---|---|
| 0.1 (extreme skew) | **87.50 +/- 0.00** | 72.67 +/- 9.21 |
| 0.5 | **87.50 +/- 0.00** | 76.67 +/- 7.22 |
| 1.0 | **87.50 +/- 0.00** | 84.50 +/- 1.39 |
| 10 (near IID) | **87.50 +/- 0.00** | 84.67 +/- 2.09 |

FedAvg loses 12 points under severe skew and becomes erratic (sd 9.21 -- the outcome
depends on which hospital drew which patients). Exact aggregation has **zero
variance across partitions**: it is mathematically invariant to how the data is
split, so label skew cannot affect it. This is the single cleanest argument for the
method, and it is a proof, not a trend.

## Improvement 3 - poisoning, which the paper claims robustness against

The paper asserts resistance to model poisoning without testing it. We ran a
label-flipping attack with 5 nodes (`results/e9_poisoning.csv`):

| Malicious nodes | FedAvg | Median | Trimmed mean | Krum |
|---|---|---|---|---|
| 0 | 81.67 | 84.17 | 86.67 | 67.50 |
| 1 | 75.83 | 78.33 | 69.17 | 67.50 |
| 2 | 65.83 | 50.00 | 50.00 | 25.83 |

Honest reading: **one** malicious node out of five costs FedAvg 6 points, and the
median helps a little. At **two** out of five, every aggregator collapses -- which is
expected, since Krum and trimmed mean have a published breakdown point of f < n/2
and are degenerate near it. Krum is poor even with no attacker because it selects a
single client's model and so trains on one fifth of the data.

Plain exact aggregation is **not** robust either: a poisoned client's sufficient
statistics enter the sum directly and corrupt the exact solution exactly.
Improvement 5 addresses this without giving up exactness.

## Improvement 4 - making "Real-Time Sequential" true

The acronym RTS-DELM promises real-time sequential learning, and the paper's
narrative describes streaming IoMT sensors -- but the specified algorithm is a batch
pseudoinverse that must be recomputed from scratch for every new record. We
implemented OS-ELM (Liang, Huang et al., *IEEE TNN* 17:1411-1423, 2006), whose
recursive least-squares update is verified equal to the batch solve to 6.2e-14
(`results/e10_sequential_latency.csv`):

| New records per update | Mean latency | p95 | Full retrain | Speed-up |
|---|---|---|---|---|
| 1 | **0.107 ms** | 0.146 ms | 1.96 ms | **18.4x** |
| 5 | 0.168 ms | 0.193 ms | 1.96 ms | 11.7x |
| 25 | 1.071 ms | 1.834 ms | 1.96 ms | 1.8x |

Final accuracy after streaming the whole training set one record at a time is
identical to batch training, because the update is exact rather than approximate. A
sub-millisecond per-patient update is what the paper's own acronym implies and its
specified method does not provide.

## Improvement 5 - screening: robust without giving up exactness

The paper says the server rules out "any institution's results that are unexpected
or negative", and never says how. The standard robust aggregators (median, trimmed
mean, Krum) operate on weights, throw exactness away, and in Improvement 3 all of
them collapse at two malicious hospitals out of five.

`screened_aggregate` in `src/fl.py` works on the sufficient statistics instead. For
each hospital k the server solves the model from everyone *else*,

    beta_-k = (A - A_k + I/C)^-1 (B - B_k)
    agree_k = trace(beta_-k' B_k) / n_k

`agree_k` is the average, over hospital k's own patients, of the inner product
between the others' prediction and k's label. It is computable from the statistics
already uploaded -- no extra round, no raw data. Negative means the rest of the
federation says k's labels are systematically backwards. The most negative hospital
is dropped and the scores recomputed until none is negative. There is no tuned
threshold: zero is "worse than a coin flip on this hospital". With ±1 targets a
label flip negates `B_k`, which is why the sign is the right test.

One guard decides *who may be judged*. Each hospital also uploads its per-class
record counts, and the others only judge hospital k if they hold at least a tenth as
many records of every class k holds. Without it, under label skew a hospital holding
nearly all the CKD cases is "contradicted" by peers who have barely seen CKD, and is
dropped although honest -- with 3 hospitals at Dirichlet 0.1 and no attacker at all,
that took accuracy from 98.33% to 38.33%. The 0.1 is the one tuned constant: over
160 splits (3-5 hospitals, IID to Dirichlet 0.1, 0-2 attackers) it is the smallest
ratio with no honest hospital dropped when nobody attacks.

Measured with the Deep ELM-AE pipeline, label-flip attack, 5 seeds per cell
(`results/e12_screening.csv`):

| Split | Malicious of 5 | Exact, no screening | **Exact + screening** | Honest excluded / malicious kept (total over 5 runs) |
|---|---|---|---|---|
| IID | 0 | 98.33 | **98.33** | 0 / 0 |
| IID | 1 | 91.17 | **96.50** | 0 / 0 |
| IID | 2 | 68.83 | **96.00** | 0 / 0 |
| Dirichlet 0.5 | 0 | 98.33 | **98.33** | 0 / 0 |
| Dirichlet 0.5 | 1 | 78.00 | **95.67** | 0 / 0 |
| Dirichlet 0.5 | 2 | 62.50 | 48.67 | 7 / 6 |
| Dirichlet 0.1 | 0 | 98.33 | **98.33** | 0 / 0 |
| Dirichlet 0.1 | 1 | 78.67 | **92.67** | 0 / 0 |
| Dirichlet 0.1 | 2 | 46.50 | 61.00 | 4 / 5 |

What holds: **no false alarms in 15 of 15 honest runs**, so screening never costs
the exact result when nobody attacks, and with one attacker it recovers 92-97% at
every split, including extreme skew. With two poisoned hospitals out of five on an
even split, 68.83% becomes 96.00% -- where every weight-based defence in Improvement 3
was at 65.83% or below.

What does not, stated plainly: under extreme label skew, or when the poisoned
hospitals hold a large share of one class, they *are* the consensus. Screening then
removes the honest side and can make things worse (one Dirichlet 0.1 run with two
attackers fell to 3.33%). This is the honest-majority assumption every robust aggregator makes; here
it is per class, and skew breaks it sooner.

Two further limits. Screening needs each hospital's `A_k, B_k` in the clear, and
secure aggregation hides exactly those (the same tension Byzantine-resilient secure
aggregation, e.g. So, Güler & Avestimehr, *IEEE JSAC* 2021, addresses); Improvement
7 runs both at once. And an adaptive attacker who flips just under half of
their labels keeps `agree_k` positive; we tested whole-site flips only.

Real-world reading: a site whose outcome column is coded the opposite way round is
an everyday data-integration bug, not only an attack, and it is exactly what this
catches.

## Improvement 6 - preprocessing that never pools data

Every other experiment fits imputation and scaling statistics on the pooled
training set (`preprocess()` in `src/data.py`) -- which a real federation does not
have. The paper says each node preprocesses on its own. Read literally, that puts
every hospital in a different feature space.

The fix is the same idea again. Every statistic preprocessing needs -- observed
count, sum and sum of squares per numeric column, positive count per binary column
-- is a sum, so hospitals upload those and the server combines them exactly
(`preprocess_federated`, asserted equal to a pooled fit in `src/data.py`). A median
is not a sum, so imputation uses the mean. Deep ELM-AE, 5 nodes, 5 seeds
(`results/e11_preprocessing.csv`):

| Split | Pooled fit (median impute) | **Federated sums (mean impute)** | Each hospital alone |
|---|---|---|---|
| IID | 98.33 | **99.17** | 97.53 ± 0.36 |
| Dirichlet 0.5 | 98.33 | **99.17** | 88.53 ± 4.05 |
| Dirichlet 0.1 | 98.33 | **99.17** | 83.83 ± 4.32 |

Per-hospital preprocessing loses 14.5 points under severe skew. Federated
preprocessing costs nothing; the 0.83-point gain over the pooled column is the mean
vs median imputation, not federation, and we do not claim it as an improvement.
The headline 98.33% elsewhere keeps the pooled pipeline so it stays comparable with
the paper.

## Improvement 7 - screening that never sees a single upload

Improvement 5 reads each hospital's `A_k, B_k`; Limitation 1 shows those give the
records away. The two obvious fixes fail, and E16 measures both failures:

* **Leave-one-out sums under masking.** The server then holds `A` and `A - A_k`
  and subtracts. Any two revealed sums over sets that differ by one hospital expose
  it -- the rule every design here is checked against.
* **Each hospital scores itself.** After masked aggregation the totals can be
  broadcast, and hospital k knows its own statistics, so it can compute its exact
  leave-one-out score locally. But nothing binds the report to the upload.

`cross_checked_screen` in `src/secure_screen.py` makes the score **linear in the
hospital's own upload**. A broadcast seed splits the hospitals into two groups; each
group is summed under pairwise masks, so the server learns only the two group sums.
Hospital k is scored against the *other* group's model and reports

    r_k = <beta_other, B_k>

Because `r_k` is linear in `B_k`, a group's honest reports must add up to
`<beta_other, B_group>`, which the server computes from a sum it already holds. A
hospital that inflates its score breaks that sum. The lie is detected, not trusted,
and the round is aborted (naming the liar would need sums over smaller sets, which
would expose honest hospitals). Then the loop of Improvement 5: drop the most
negative judgeable hospital, re-sum its group, repeat.

Two pieces had to be got right:

* **Exact masking.** Float masks (`crypto.pairwise_masks`) cancel to about 1e-10,
  and the ridge solves amplify that into 3.5e-3 on `beta`. `masked_sum` masks as
  SecAgg does, in integers mod 2^320 over an exact 2^200 fixed-point encoding: the
  masks cancel exactly and each masked upload is uniformly random. The honest masked
  run equals the plain one, asserted in the module's self-check.
* **An exposure audit, not an assumption.** Every run records the sets the server
  holds sums over, and a rank test asks whether any kept hospital's indicator vector
  lies in their span. If it does, the server can solve for that hospital. This
  happens: if the attacker shares a group with one honest hospital, dropping it
  re-sums the group as that one hospital. So by default a hospital that a drop would
  expose is **withheld** -- left out of the model, unblamed -- rather than exposed.
  Fewer than 4 hospitals cannot be split into two groups of two, so then the uploads
  are summed under masks without screening.

E16, same splits, attackers and seeds as E12 (5 per cell), plus 6 and 10 hospitals
(`results/e16_secure_screening.csv`; Dirichlet 0.1 over 10 hospitals has no valid
split and is skipped). Accuracy with the attacker reporting honestly:

| Split | Bad | 5: E12 | 5: **masked** | 6: E12 | 6: **masked** | 10: E12 | 10: **masked** |
|---|---|---|---|---|---|---|---|
| IID | 1 | 96.50 | 96.33 | 96.67 | 96.67 | 96.83 | 96.83 |
| IID | 2 | 96.00 | 92.50 | 95.83 | 95.33 | 96.50 | 96.50 |
| Dirichlet 0.5 | 1 | 95.67 | 81.00 | 96.83 | 96.83 | 97.50 | 97.50 |
| Dirichlet 0.5 | 2 | 48.67 | 52.33 | 60.33 | **83.00** | 96.67 | 94.50 |
| Dirichlet 0.1 | 1 | 92.67 | 92.67 | 88.67 | 87.50 | -- | -- |
| Dirichlet 0.1 | 2 | 61.00 | 67.00 | 62.33 | 57.50 | -- | -- |

With no attacker, masked screening keeps the exact 98.33% in 39 of 40 runs (one
honest hospital dropped at 5 hospitals, Dirichlet 0.1).

What holds:

* **Lies are caught every time**: 80 of 80 runs in which the attacker reports a
  positive score, at 5, 6 and 10 hospitals. Self-scoring catches none, and is worse
  than no defence: its liars' contamination gets honest hospitals dropped instead.
  With 2 liars of 5 on an even split, accuracy falls to **6.5%**.
* **Nobody is ever exposed** with withholding on: 0 honest exposures in all 200
  runs with it. Without withholding, 14 (5 hospitals) and 11 (6 hospitals) honest
  hospitals were exposed over 30 attacked runs each.
* **At 10 hospitals privacy costs nothing**: no hospital withheld, none exposed,
  accuracy equal to E12 everywhere except one cell (94.50 vs 96.67).

What does not, stated plainly:

* **Small federations pay.** The reference is half the federation, not n-1
  hospitals, so at 5 hospitals under skew it is weaker (Dirichlet 0.5, one attacker:
  81.00 vs 95.67), and withholding costs data (IID, two attackers: 92.50 vs 96.00).
  The rule the data shows: a group needs more members than attackers plus one. At 6
  hospitals one attacker costs nothing; two in the same group of three still leave
  the third member withheld.
* **The server learns more than one total**: the two group sums, the group sums after
  each drop (so a dropped hospital's own statistics leak), and one score, size and
  class count per hospital. All of this is final-round statistics only; the three
  autoencoder rounds stay masked totals. A final-round upload is far weaker than the
  first-round one E13 inverts: `Z'Z` and `Z'T` give 528 + 64 equations for the
  56 x 32 = 1,792 unknown deep features of a hospital, and `Z'Z` fixes `Z` only up
  to a rotation. It still reveals per-class feature sums, which is why withholding
  stays on.
* **Colluders can trade score.** Two liars in one group can shift score between them
  without breaking the sum; one of them must then go negative and be dropped.

One result in the other direction: at 6 hospitals, Dirichlet 0.5, two attackers,
masked screening reaches **83.00 against E12's 60.33**. E12 judges each attacker
with a model that still contains the other one; the other group's model can be
clean.

![Screening on masked uploads](../results/fig_secure_screening.png)

## Improvement 8 - four real hospitals instead of simulated splits

Every result above splits one CKD file at random. UCI Heart Disease (Janosi et
al., UCI id 45) was collected at four real hospitals, and they differ the way real
sites do (`results/e17_heart_sites.csv`):

| | Cleveland | Hungary | Switzerland | VA Long Beach |
|---|---|---|---|---|
| Patients | 303 | 294 | 123 | 200 |
| Heart disease | 45.9% | 36.1% | **93.5%** | 74.5% |
| `ca` missing | 1% | 99% | 96% | 99% |
| `thal` missing | 1% | 90% | 42% | 83% |
| `chol` missing | 0% | 8% | **100%** | 28% |

Switzerland records every cholesterol as 0, a missing code (`load_heart`
treats it as one). Only Cleveland is nearly complete.

**Which features survive (E17).** Federated mean imputation turns `ca` into a
constant at the three sites that never record it, and the sites have very
different positive rates, so an imputed column can encode *which hospital*
rather than *which patient*. A pooled 70/30 split cannot see that; only a
hospital the model never trained on can. Imputing `ca`/`thal` wins on the pooled
split (78.99 vs 77.10) and is worst on the one hospital that records them: trained
on the other three and tested on Cleveland, 70.33 +/- 8.68, against 74.55 +/- 1.78
with `ca`, `thal`, `slope` and `chol` dropped. The heart experiments use those 14
features.

**Who gains from federating (E18).** Per site, on its own held-out 30%, 5 splits
(balanced accuracy; specificity alone / federated / with threshold):

| Site | Test patients | Alone | Federated | Federated + site threshold | Specificity % |
|---|---|---|---|---|---|
| Cleveland | 91 | 74.49 | 78.74 | 79.76 | 80 / 81 / 83 |
| Hungary | 89 | 77.18 | 79.28 | 78.00 | 86 / 81 / 84 |
| Switzerland | 37 | 66.57 | 70.86 | 66.86 | 40 / 60 / 40 |
| VA Long Beach | 60 | 58.44 | 59.33 | 64.22 | 28 / 25 / 41 |

The site threshold is the cheapest fix for base-rate shift: each hospital moves
the decision cut-off so the share it calls positive on its own training patients
equals its own positive rate -- one number it already knows, nothing shared.
Federation helps the hospitals whose case mix the others share (Cleveland,
Hungary). The threshold is what helps VA Long Beach, the site whose positive rate
the others under-represent. Switzerland is the honest caveat: 37 test patients
of whom 2-3 are healthy, so its specificity moves in steps of a third to a half.

**Screening on real sites (E19).** Accuracy on every site's test patients;
attacker caught in brackets:

| Poisoned site | No screening | E12 leave-one-out | Cross-checked, masked |
|---|---|---|---|
| nobody | 78.84 | 78.84 (0/5) | 78.84 (0/5) |
| Cleveland | 66.14 | 77.04 (5/5) | 73.72 (5/5) |
| Hungary | 61.88 | 78.12 (5/5) | 75.16 (5/5) |
| Switzerland | 73.07 | 78.19 (5/5) | 76.68 (5/5) |
| VA Long Beach | 70.18 | 78.99 (5/5) | 59.93 (3/5) |

No false alarms: with nobody attacking, no screen drops any site, Switzerland
included, although it is the most different. Leave-one-out screening catches every
poisoned site. Cross-checked screening (Improvement 7) catches 18 of 20 but is the
weak one here: 4 hospitals make two groups of two, so each hospital is judged by a
model of only two others, and every drop withholds a partner. When VA Long Beach
was poisoned it twice dropped honest Hungary instead, ending below no screening at
all. That is the half-federation weakness E16 measured on CKD, now on real sites;
E16 shows it is gone by 10 hospitals. With 4 hospitals, privacy and screening
still trade against each other.

![Four real hospitals](../results/fig_heart.png)

## Improvement 9 - over a real network, one process per hospital

Everything so far runs every hospital as a list element in one Python process.
`src/net.py` runs the same rounds with a server and one OS process per hospital,
talking over TCP (`multiprocessing.connection`: authenticated, framed, standard
library only). Each hospital loads only its own site's patients.

Every upload is masked, including the preprocessing sums. Pairs of hospitals agree
a mask seed by Diffie-Hellman in the RFC 3526 2048-bit group (the server relays the
public keys and cannot derive the secrets), and mask with the exact integer masks
of Improvement 7, a fresh stream every round -- reusing one would leak the
difference of two uploads. The group's prime is rebuilt from its definition, which
uses the digits of pi, and checked against the RFC's published digits.

**Exact over the wire.** Four site processes give the in-process model to
4.4e-12 (`python -m src.net check`).

**Cost** (`results/e20_network.csv`, localhost, median of 3 runs; protocol and
masking cost, not Wi-Fi latency):

| Hospitals | Data | Full masked training (ms) | Upload per hospital (KiB) |
|---|---|---|---|
| 2 | IID split | 169 | 1354 |
| 4 | 4 real sites | 386 | 1354 |
| 6 | IID split | 664 | 1354 |
| 10 | IID split | 1467 | 1354 |

The upload is dominated by the first layer's 128 x 128 matrix. Exact masking
spends 40 bytes per value against 8 for a plain float, a 5x bandwidth price for
exactness: about 1.3 MB per hospital per training.

**Drop-out.** When VA Long Beach disconnects in the middle of layer 2, the masks no
longer cancel, so the server tells the survivors to redo that round with masks
between themselves only. One restart, about 38 ms; the three survivors
finish. Two limits: VA's earlier uploads (preprocessing, layer 1) stay in the
model, and Bonawitz et al.'s secret-shared mask recovery, which avoids the restart,
is not implemented.

Stated plainly: the server is assumed honest-but-curious -- one that swapped the
public keys it relays could unmask uploads -- and the transport pickles, so it is
for machines that share the authkey (a LAN demo, not the internet).

## Limitation 2 - what screening cannot stop

Improvement 5 and E12 test the easiest attacker: a hospital that flips every label.
E21 lets one attacker flip a fraction of its labels, either at random (noise) or
targeted -- only its positives, relabelled healthy, the attack that hides disease.
The *breaking point* is the smallest fraction caught in at least 80% of runs. The
*rule-aware* attacker knows the zero cut-off and can compute its own score (under
cross-checked screening it is even sent the reference model), so it flips the
largest fraction that keeps it in. It is modelled as an oracle over the grid: per
seed, the most damage done among fractions where it was not dropped, against the
same seed with nobody attacking. 5 seeds; heart: each site attacks in turn
(`results/e21_*.csv`).

| Data | Flip | Breaking point, E12 | Breaking point, masked | Undetected damage (points): no screen | E12 | Masked |
|---|---|---|---|---|---|---|
| CKD, 5 hospitals IID | random | 60% | 60% | 5.0 | 2.2 | 2.2 (accuracy) |
| CKD, 5 hospitals IID | targeted | 90% | 100% | 8.3 | 6.1 | 6.7 (sensitivity) |
| CKD, Dirichlet 0.5 | random | 50% | never | 18.5 | 2.8 | 32.3 (accuracy) |
| CKD, Dirichlet 0.5 | targeted | never | never | 20.3 | 5.9 | 21.6 (sensitivity) |
| Heart, 4 real sites | random | 60% | 70% | 11.2 | 2.5 | 10.7 (accuracy) |
| Heart, 4 real sites | targeted | never | never | 21.7 | 23.5 | 23.2 (sensitivity) |

**Random flips** are caught once they pass half the labels, and that is the right
place: under half, a flip is label noise, the hospital's labels still agree with
the others on balance, and the damage it can do unseen is a few points. One row is
worse than no screening: under masked screening on CKD Dirichlet 0.5 the
attacker that stays in does 32.3 points of damage against 18.5 unscreened. With
5 hospitals each group's reference holds only 2-3 of them; an attacker in one
group skews the other group's scores, and the screen keeps the attacker while it
drops or withholds honest hospitals -- the 5-hospital weakness of Improvement 7,
seen again from the attacker's side.

**Targeted flips are the real gap.** Relabelling sick patients as healthy moves
only one class, so the hospital's score stays positive far longer. On the four
heart sites no screen reaches 80% detection at any fraction, and the rule-aware
attacker removes as much sensitivity under screening as with none. Screening
checks that labels are not *backwards*; it cannot tell a hospital that misses
disease from one whose patients are healthier.

**Scaling** (E22, `results/e22_scaling.csv`). A hospital multiplies its
final-round upload, counts included, as if it held more patients. Scores are per
patient, so its sign does not change, and the sum check of Improvement 7 binds
scores to uploads, not uploads to reality. Paired with a flip under the breaking
point it amplifies damage nobody catches: CKD, 30% flipped, accuracy
97.5 at 1x, 93.7 at 3x and
83.5 at 10x, caught in 0% of runs.

The worst case is ours. The "judgeable" guard of Improvement 5 skips a hospital
when the others hold under a tenth of its records of some class -- added so that an
honest hospital holding most of one class is not dropped under skew. A 10x upload
claims ten times the records, so the others' evidence looks too small and the
attacker is skipped: on the heart sites a *whole-site* flip at 10x is caught in
0% of runs (100% at 1x and 3x) and accuracy falls to
28.6%. A guard that protects honest outliers is also a door for
an attacker who can make itself look like one.

The fix is outside the protocol: hospital sizes must be checked against something
the hospital cannot inflate (a registry of beds or admissions, an audit), or the
guard must fail closed and accept dropping honest outliers. Either is a policy
decision, not a better formula; we state it and do not claim to solve it.

![What screening cannot stop](../results/fig_attacks.png)

## Prior art we build on

Summing `H'H` and `H'T` across machines is not new: ELM* (Xin et al., *World Wide
Web* 17, 2014, doi:10.1007/s11280-013-0236-2) does it in MapReduce to scale ELM in a data centre. That setting is
trusted -- no privacy, no adversary, a single hidden layer. What this project adds
is carrying the idea into an untrusted federation: through autoencoder layers and
preprocessing, against poisoning, alongside secure aggregation, and measured against
the paper's weight averaging.

---

## Summary

| Paper's claim | What we measured |
|---|---|
| 98.21% accuracy | A training score. Test is 95.83%, which lies between two incompatible readings of the method (90.33% and 98.67%) |
| 96.81% precision | Not derivable from the paper's own confusion matrices (99.42% train, 100% validation) |
| 95% privacy improvement | Undefined. Measured MIA AUC is 0.50 before encryption -- no leakage to improve on |
| +15% encryption overhead | Paillier costs 32-64x bandwidth and seconds per round, not +15% |
| Robust to heterogeneity and poisoning | Untested in the paper. FedAvg loses 12 points under label skew; 2/5 poisoned nodes break every aggregator |
| Federated and accurate | Achievable, but not by weight averaging: exact sufficient-statistic aggregation gives **98.33%**, invariant to partition, in 4 rounds |
| Unexpected institutions are "ruled out" | Never specified. Our leave-one-out screening: 68.83% -> 96.00% with 2 of 5 poisoned, no false alarms -- while honest hospitals hold the majority |
| Each node preprocesses independently | Costs 14.5 points under skew. Summed statistics make preprocessing exact and free |
| Encryption and SMPC protect the uploads | Under exact federation a single upload gives records away (E13). Cross-checked screening runs on masked sums: lies caught 80/80, nobody exposed, equal to unmasked screening at 10 hospitals |
| Evaluated on one data set, split at random | On 4 real hospitals: federation helps the sites that share a case mix, a local threshold fixes base-rate shift, screening raises no false alarm; masked screening needs more than 4 sites |
| Robust to poisoning | Whole-site flips yes; flips under half, sick-to-healthy flips and inflated uploads get through. The skew guard can be exploited by an attacker that inflates its counts |

### What holds up

The paper's core proposition -- that an ELM-family model is a good fit for federated
healthcare because its output layer is solved in closed form, making local training
cheap and the uploaded payload tiny -- is **correct, and stronger than the paper
argues**. The paper does not notice that closed-form solvability makes *exact*
federation possible, and settles for averaging. The direction is right; the algorithm
is not the best one available for it.

### Reproducibility note

Editorial errors that a reader trying to reproduce the paper runs into:

* The methodology section contains two literal `[citation]` placeholders (the
  homomorphic-encryption and SMPC sentences).
* The miss-rate and accuracy equations are explained in terms of "Parkinson's
  disease" -- text carried over from another paper.
* The prose describing Table 3 says 76 negative and 44 positive records, and "44
  records ... of which 71 are accurately anticipated"; the table itself has 44
  negative and 76 positive. The table is self-consistent; the prose is not.
* Precision is 96.81% in Table 5 and 96.80% in the text.

The paper's Author Contributions section credits "Bassam Almogadwy, Abdul Rehman",
and assigns sole draft preparation to Abdul Rehman. Abdul Rehman is not a listed
author of the paper; listed co-author Abdulrahman Alqarafi receives no credit. We
record this as an observed inconsistency in the published record without inferring
anything from it.
