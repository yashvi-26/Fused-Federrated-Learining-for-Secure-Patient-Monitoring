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

| Model | CV accuracy | 95% CI | Paper's 95.83 inside CI? |
|---|---|---|---|
| A1 random stacked ELM | 92.13 +/- 3.15 | [91.25, 93.00] | no |
| A2 Deep ELM-AE | 97.15 +/- 2.01 | [96.59, 97.71] | no |
| A3 single-layer ELM | 97.50 +/- 1.73 | [97.02, 97.98] | no |
| B Adam MLP | 99.20 +/- 0.90 | [98.95, 99.45] | no |

The paper's number falls outside every interval -- below the two strong variants and
above the weak one. The spread across seeds (up to +/- 3.15 for A1) is larger than
most of the gaps Table 5 uses to rank methods against each other.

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

The headline comparison: **98.33% validation accuracy, federated across 5 hospitals,
in 4 rounds, provably identical to centralised training** -- against the paper's
95.83%, and against the 81.67% that the paper's own described procedure delivers.

Two further consequences, both free:

* **Communication.** One round per layer instead of R rounds of iteration, and the
  payload is fixed-size: it does not grow with the number of patients a hospital
  holds. 43 KiB total for exact ELM across 5 nodes vs 51 KiB for 20 rounds of FedAvg
  that ends 6 points worse.
* **Privacy.** `A_k` and `B_k` are *sums*. Additive masking and additively
  homomorphic encryption apply to them directly and without modification -- which is
  precisely the protocol the paper claims to run but never specifies. The paper's
  weight-averaging formulation does not have this property as cleanly.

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

The honest limitation of our own method: exact aggregation is **not** robust. A
poisoned client's sufficient statistics enter the sum directly and corrupt the exact
solution exactly. There is a real tension between exactness and robustness here;
robust aggregation of sufficient statistics is the clearest next piece of work.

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

### What holds up

The paper's core proposition -- that an ELM-family model is a good fit for federated
healthcare because its output layer is solved in closed form, making local training
cheap and the uploaded payload tiny -- is **correct, and stronger than the paper
argues**. The paper does not notice that closed-form solvability makes *exact*
federation possible, and settles for averaging. The direction is right; the algorithm
is not the best one available for it.

### Reproducibility note

The paper's Author Contributions section credits "Bassam Almogadwy, Abdul Rehman",
and assigns sole draft preparation to Abdul Rehman. Abdul Rehman is not a listed
author of the paper; listed co-author Abdulrahman Alqarafi receives no credit. We
record this as an observed inconsistency in the published record without inferring
anything from it.
