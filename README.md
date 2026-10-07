# Fused Federated Learning for Healthcare 5.0 — reproduction and extension

Minor project. A full reimplementation, audit and extension of

> B. Almogadwy and A. Alqarafi, *"Fused federated learning framework for secure and
> decentralized patient monitoring in healthcare 5.0 using IoMT"*,
> **Scientific Reports** 15:24263 (2025). [DOI 10.1038/s41598-025-06574-w](https://doi.org/10.1038/s41598-025-06574-w) (CC-BY)

**Headline result.** The paper's model class is solved in closed form, which means
federated learning over it needs no approximation at all. Uploading sufficient
statistics instead of model weights recovers the **exact** centralised model:
**98.33% validation accuracy across 5 simulated hospitals in 4 rounds**, invariant
to how the data is partitioned — against **81.67%** for the weight-averaging
procedure the paper describes, and the paper's own reported 95.83%.

Full write-up with every number and its source: **[`docs/FINDINGS.md`](docs/FINDINGS.md)**.

---

## Quick start

```bash
pip install -r requirements.txt

python -m src.experiments --all   # 12 experiments, ~6 min -> results/*.csv
python -m src.figures             # 11 figures -> results/*.png
python ppt/build_ppt.py           # ppt/Minor_Project.pptx, built from those CSVs
streamlit run app.py              # live demo
pytest tests/                     # 33 browser tests against the demo (playwright install chromium)
```

The UCI Chronic Kidney Disease dataset (400 records) downloads automatically on
first run.

### Verifying correctness

Every module self-checks with asserts and prints what it verified:

```bash
python -m src.data      # 400 rows, 250 ckd / 150 notckd, federated preprocessing == pooled
python -m src.metrics   # reproduces the paper's Table 2 and Table 3 arithmetic
python -m src.rtsdelm   # pseudoinverse solve, OS-ELM == batch (6e-14)
python -m src.fl        # exact federated == centralised (1e-8), screening, robust aggregators
python -m src.crypto    # masking (5e-13) and Paillier (9e-07) reconstruct the sum
python -m src.attacks   # membership inference, poisoning
```

## What is in here

| Path | What it does |
|---|---|
| `src/data.py` | UCI CKD download, ARFF repair, pooled and federated preprocessing, IID and Dirichlet partitioners |
| `src/rtsdelm.py` | ELM, Deep ELM via autoencoders, OS-ELM, and the Adam-MLP reading of the paper |
| `src/fl.py` | Exact sufficient-statistic aggregation, leave-one-out screening, FedAvg, FedProx, median, trimmed mean, Krum |
| `src/crypto.py` | Pairwise additive masking (SecAgg) and Paillier homomorphic aggregation, instrumented |
| `src/attacks.py` | Loss-threshold membership inference, label-flip poisoning, Gaussian perturbation |
| `src/metrics.py` | Accuracy, miss rate, sensitivity, specificity, precision, F1, confusion matrix |
| `src/experiments.py` | Runs E2–E12, writes `results/*.csv` |
| `src/figures.py` | All 11 figures, read from the CSVs |
| `app.py` | Streamlit demo: 5 hospital nodes, aggregation and skew controls, a poisoned hospital and screening, encryption, patient screening |
| `ppt/build_ppt.py` | Generates the deck (14 slides + 2 backup) with speaker notes, numbers read from the CSVs at build time |
| `docs/FINDINGS.md` | The six findings and six improvements, each traced to a file |
| `docs/QA_PREP.md` | Anticipated panel questions with answers |

## Results summary

### Reproducing the paper

The paper specifies its method twice, incompatibly — the Moore-Penrose pseudoinverse
(an ELM, no backpropagation) *and* Adam with 100 epochs (backpropagation). We built
both. 10 seeds, held-out test set:

| Implementation | Train | Test | Precision |
|---|---|---|---|
| A1 Random stacked ELM 128/64/32 (read literally) | 94.00 | 90.33 ± 2.61 | 95.46 |
| A2 Deep ELM via ELM-autoencoders (canonical) | 97.71 | 97.25 ± 1.62 | 99.59 |
| A3 Single-layer ELM, 1024 units | 100.00 | 96.58 ± 0.61 | 100.00 |
| B MLP, Adam, lr 0.001, 100 epochs | 100.00 | 98.67 ± 0.43 | 100.00 |
| *Paper* | *98.21* | *95.83* | *96.81* |

The paper's number sits between two mutually exclusive readings of its own method.

### Exact federated aggregation (the contribution)

The ridge solution depends on the data only through two sums, so clients can upload
`H'H` and `H'T` instead of weights and the server recovers the centralised model
exactly:

| Hospital nodes | Naive FedAvg, 20 rounds | Exact Deep ELM-AE, 4 rounds |
|---|---|---|
| 2 | 87.50 | **98.33** |
| 5 | 81.67 | **98.33** |
| 10 | 77.50 | **98.33** |
| 20 | 83.33 | **98.33** |

Weight averaging degrades as nodes are added; exact aggregation is flat by
construction. Under severe non-IID label skew (Dirichlet α=0.1) FedAvg falls to
72.67% ± 9.21 while exact aggregation has **zero variance across partitions**.

### Robust and federated end to end

**Screening.** Before summing, the server solves the model from every hospital but
one and checks whether it agrees with that hospital's labels; negative agreement
means the labels are backwards, and the hospital is dropped. Label-flip attack,
5 seeds:

| Split | Malicious of 5 | Exact | Exact + screening |
|---|---|---|---|
| IID | 2 | 68.83 | **96.00** |
| Dirichlet 0.5 | 1 | 78.00 | **95.67** |
| any | 0 | 98.33 | **98.33** (no false alarms in 15 runs) |

It fails when poisoned hospitals hold most of a class -- see FINDINGS, Improvement 5.

**Preprocessing.** Means, variances and counts are sums too, so imputation and
scaling federate exactly. Scaling each hospital alone, as the paper says, falls to
83.83% under severe skew; summed statistics give 99.17% at every split.

### Claims we could not support

| Paper's claim | Measured |
|---|---|
| 98.21% accuracy | A training score; held-out is 95.83% |
| 96.81% precision | Not derivable from the paper's own confusion matrices (99.42% / 100%) |
| 95% privacy improvement | Membership-inference AUC is 0.50 — chance — before any encryption |
| +15% encryption overhead | Paillier costs 32–64× bandwidth and seconds per round |
| Robust to heterogeneity and poisoning | Untested in the paper; both degrade under our tests |

## Limitations

* 400 records from a single public cohort. No external validation. Nothing here
  supports clinical deployment.
* Screening assumes honest hospitals hold the majority of each class, and it needs
  per-hospital statistics that secure aggregation hides. Doing both at once is open
  work.
* Summing `H'H` and `H'T` across machines is known (ELM*, Xin et al. 2014); the
  contribution here is the federated, adversarial setting around it.
* The noise experiments are a DP-style *mechanism*, not a DP *guarantee*: we report
  no ε, because calibrating one needs a sensitivity bound we have not derived.
* The federated setting is simulated in-process. No network, no real edge hardware.

## Dependencies

NumPy, SciPy, scikit-learn, pandas, matplotlib, seaborn, streamlit,
[`phe`](https://github.com/data61/python-paillier) (Paillier), python-pptx. No deep
learning framework — an ELM is one linear solve.

## License and attribution

Code in this repository: MIT. The source paper is CC-BY; its figures and tables are
referenced for comparison and credited to the original authors. The UCI Chronic
Kidney Disease dataset is from the UCI Machine Learning Repository (ID 336).
