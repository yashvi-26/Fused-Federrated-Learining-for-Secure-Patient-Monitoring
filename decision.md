# End-term plan and decision log

Mid-term was on 9 Oct 2026. This file turns the end-term slide (slide 15 of
`ppt/build_ppt.py`) into week-by-week work, and records each design decision with
the reason for it, so the end-term report and the viva can cite them.

Assumed calendar (the end-term date is not fixed yet; shift the weeks if it is):

| Week | Dates | Block |
|---|---|---|
| 1-2 | 21 Oct - 3 Nov | Screening and secure aggregation together |
| 3-4 | 4 - 17 Nov | Real multi-site data (UCI Heart Disease, 4 hospitals) |
| 5-6 | 18 Nov - 1 Dec | Real network (one process / laptop per hospital) |
| 7-8 | 2 - 15 Dec | Harder attackers |
| Final | 16 Dec onward | Report, deck, viva practice |

Rules that hold every week (same as mid-term):
- Every number in the report or deck comes from a CSV written by `src/experiments.py`.
- Every new piece of logic ends with an `assert`-based self-check in its module's `__main__`.
- A negative result is a result: if something does not work, measure how and why, and
  write it up instead of hiding it.
- Each block ends with: CSV(s) in `results/`, one figure, a FINDINGS.md section, a
  commit.

---

## Weeks 1-2 - screening and secure aggregation together

### The problem

E12 screening judges hospital k with the model trained on everyone else:

    beta_-k = (A - A_k + I/C)^-1 (B - B_k),   agree_k = <beta_-k, B_k> / n_k

so the server must see each hospital's own `A_k, B_k`. E13 shows that a single
upload lets a curious server rebuild the patient records. Secure aggregation (pairwise
masks) hides single uploads and reveals only sums. Today you get one protection or the
other, not both.

### Why the obvious fixes fail

1. **Ask the server for leave-one-out sums** (aggregate everyone except k, for each k).
   The server then holds both `A` and `A_-k`, so `A_k = A - A_-k`: exactly the single
   upload we were hiding. Any protocol that reveals sums over two sets which differ by
   one hospital reveals that hospital. This is the rule all designs are checked against.
2. **Let each hospital score itself.** After secure aggregation the total `A, B` can be
   broadcast, and hospital k knows its own `A_k, B_k`, so it can compute the exact LOO
   score locally. But the attacker is the one doing the computing: it just reports a
   positive score. Nothing binds the report to what it uploaded.
3. **Paillier / full MPC for the matrix inverse.** Possible in principle, but it is a
   32x32 solve per hospital under encryption. E7 already measured Paillier at orders of
   magnitude slower than plain arithmetic for sums alone. Out of scope for 2 weeks.

### Chosen design: cross-checked group screening (to be confirmed by experiment)

The idea: make the score **linear in the hospital's own upload**, using a reference
model that does not contain that hospital. Then each hospital can report its score,
and the server can check the reports against a sum it already holds.

1. The server draws a random split of the hospitals into two groups G1, G2 (sizes
   floor(n/2), ceil(n/2)) from a broadcast seed.
2. Each group runs masked secure aggregation of its final-round statistics on its own.
   The server learns `A_G1, B_G1` and `A_G2, B_G2`, never a single hospital's.
3. The server broadcasts `beta_G1`, `beta_G2` and the group class counts.
4. Hospital k in G2 computes `r_k = <beta_G1, B_k>` (and symmetric for G1), and reports
   `r_k`, `n_k` and its class counts.
5. **Sum check.** `r_k` is linear in `B_k`, so the honest reports of a group must add up
   to `<beta_G1, B_G2>`, which the server can compute from what it already has. Class
   counts must add up to the group counts. A hospital that inflates its score breaks
   the sum, so cheating is detected, not trusted. Two colluders in one group can still
   move score between them; one of them must then go negative and get dropped. Stated
   as a limitation.
6. Drop the most negative judgeable hospital (same zero cut-off and same 0.1
   "judgeable" rule as E12), re-aggregate its group without it, and repeat until nobody
   is negative.
7. The final model is the exact solve over the kept hospitals.

**What the server learns** (declared, and audited in code):
- sums over G1, G2, and over each group after a drop, so a dropped hospital's own
  statistics leak (it was dropped as an attacker, and that is the cost). An honest
  hospital dropped by mistake leaks too, so the false-drop rate matters twice;
- one score, one size and one class count per hospital.

**Audit.** After every run, check whether any *kept* hospital's indicator vector is in
the span of the revealed sets (rank test). If it is, the server can solve for that
hospital's upload: an "exposure". Example: G1 = {attacker, h}. Dropping the attacker
reveals `A_attacker`, and `A_G1 - A_attacker = A_h`. The experiment counts exposures
instead of assuming they never happen.

**Expected weakness.** The reference model is half the federation, not n-1 hospitals:
weaker, and contaminated when the attacker is in the other group. Under label skew, more
hospitals will be unjudgeable. The experiment measures how much detection this costs
against E12.

### Week 1 tasks
- [x] Write this plan.
- [x] `src/secure_screen.py`: group masked aggregation, scoring, sum check, drop loop,
      exposure audit. Self-check passes: honest federation stays exact, a flipping
      hospital is dropped, a lying one is caught, a dropped attacker's partner is
      withheld, not exposed.
- [x] Hooked into `fl.federated_deep_elm_exact` (`screen="secure"`,
      `"secure-unprotected"`, `"self"`), with all four rounds under masking.
- [x] E16 run (pulled forward from week 2), `results/e16_secure_screening*.csv`.

### Week 1 results (E16, 5 hospitals, 5 seeds per row)
- **Self-scored LOO** is identical to E12 while everyone is honest, and useless
  against a liar: liars are never dropped, and with 2 liars on IID accuracy falls to
  **6.5%**, because the liars' contamination gets 15 honest hospitals dropped instead.
- **Cross-checked groups** catch a lying attacker in **every** run (30/30 rows with a
  liar: the round is aborted). With honest reporting they match E12 on IID (96.50 vs
  96.50 with 1 attacker) and lose under skew (Dirichlet 0.5, 1 attacker: 81.0 vs
  95.7). That is the weaker half-federation reference, as predicted.
- **Exposure is real.** Without withholding, an honest partner was exposed in 1/5
  (IID, 1 attacker) to 5/5 (IID, 2 attackers) runs. With withholding, 0 exposures in
  every run. The cost: IID 2 attackers drops from 96.0 to 92.5, and 1 attacker survives
  in 5 runs (an emptied group leaves nobody to judge the rest).
- Masking had to be done in modular integers: float masks cancel only to ~1e-10,
  which the ridge solves amplify to 3.5e-3 on beta. With exact integer masks the
  honest secure run equals the plain one again.

### Week 2 tasks
- [x] E16 extended to 6 and 10 hospitals (Dirichlet 0.1 over 10 skipped: no split
      with 4+ patients per hospital exists).
- [x] Figure `results/fig_secure_screening.png`.
- [x] FINDINGS.md "Improvement 7"; Limitation 1 and Improvement 5 now point to it;
      summary table row added.
- [x] Demo: "Mask uploads while screening" option, with messages for withheld
      hospitals and for fewer than 4 hospitals. 4 new end-to-end tests.
- [x] Guard found while wiring the demo: with 2-3 hospitals a group of one would
      publish its own upload. Below 4 hospitals: one masked sum, no screening.
- [x] Final-round exposure settled by counting, not by experiment: 592 equations for
      1,792 unknowns, and `Z'Z` fixes `Z` only up to rotation, so it is far weaker
      than the first-round leak in E13. Withholding stays on (per-class sums leak).
- [ ] Deck: deferred to the final weeks (see decision log).

### Week 2 results (E16 at 5, 6, 10 hospitals)
- Lies caught in 80/80 runs at every size; self-scoring catches 0.
- With withholding, 0 honest exposures in 200 runs.
- **10 hospitals: privacy costs nothing**: 0 withheld, 0 exposed, equal to E12 in
  every cell but one (Dirichlet 0.5, two attackers: 94.50 vs 96.67).
- 6 hospitals: one attacker costs nothing; two in the same group of three still
  withhold the third member. Rule: group size > attackers + 1.
- 6 hospitals, Dirichlet 0.5, two attackers: masked **83.00 vs E12 60.33**. E12's
  leave-one-out model still contains the other attacker; the other group can be clean.

**Done when:** screening runs on masked uploads with a measured detection rate, or
there is a clear negative result saying where and why it fails.

---

## Weeks 3-4 - real multi-site data: UCI Heart Disease

Why: so far "hospitals" are random splits of one CKD file. UCI Heart Disease
(Janosi et al., UCI repository id 45) was collected at four real sites: Cleveland (303),
Hungary (294), Switzerland (123) and VA Long Beach (200), about 920 patients, 13 features.
The sites really do differ: Switzerland is about 90% positive, and Switzerland/VA are
missing most of `ca`, `thal` and `slope`. That is real heterogeneity, not a simulated
Dirichlet split.

### Week 3
- [x] Downloaded into `data/heart/` from
      `archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/` on 22 Oct.
      SHA-256:
      - `processed.cleveland.data` a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8
      - `processed.hungarian.data` d1ad108f785768cd3d7e82dc522e6f5a61eea93cccfb3a46ee8076f73fc3d796
      - `processed.switzerland.data` 834a405ccf5b66ab4056bb77794adc8df0b7125186454c0a1d002d33c6c3b314
      - `processed.va.data` e7c93d8d0d2acdadfa4c5e8de768e2191e7f618b952e29623f1f0d5949ff6b8f
      - `heart-disease.names` ec7ed5aa4ed8321097808f47b836301c2a0c36f3bb09c40b8b43b622363e6b61
- [x] `load_heart()` in `src/data.py`: 920 patients, 22 columns after one-hot of
      `cp`, `restecg`, `slope`, `thal` (a missing code stays missing in every
      indicator). `chol` and `trestbps` of 0 are missing codes: Switzerland records
      every cholesterol as 0.
- [x] Per-site profile, `results/e17_heart_sites.csv`: positive rate 36.1% (Hungary)
      to 93.5% (Switzerland); `ca` missing at 96-99% of 3 sites, `thal` at 42-90%,
      `chol` at 100% of Switzerland. Only Cleveland is nearly complete.
- [x] Federated preprocessing takes column lists (`num`, `cat`; CKD defaults
      unchanged); self-check: per-site sums == pooled fit on the heart data.
- [x] Drop or impute, decided by E17 (`results/e17_heart_features.csv`): imputing
      `ca`/`thal` wins on a pooled 70/30 split (78.99 vs 77.10) and loses on the one
      hospital that records them (test on Cleveland: 70.33 +/- 8.68 vs 74.55 +/- 1.78).
      Dropping `ca`, `thal`, `slope`, `chol` (14 features) gives the best mean
      balanced accuracy over the 4 held-out sites (71.6 vs 70.6 imputed) and the
      lowest spread.

Week 3 finding worth a slide: leave-one-site-out is already in E17 (pulled forward
from week 4, because only it can show the shortcut). A new hospital costs accuracy,
and mostly through base rate: tested on VA Long Beach (74.5% positive) the model
catches 89.6% of the sick but clears only 35.1% of the healthy.

### Week 4
- [x] E18 (`results/e18_heart_federation.csv`): per site, alone vs exact federation
      over all 4, 14 features. Federation helps Cleveland (balanced 74.49 -> 78.74)
      and Hungary (77.18 -> 79.28); Switzerland's 37 test patients hold 2-3 healthy
      ones, too few to read its specificity.
- [x] Base-rate fix: per-site threshold from the site's own positive rate. VA
      specificity 25 -> 41%, balanced 59.33 -> 64.22; Cleveland 79.76. No help where
      the site's base rate is already represented (Hungary).
- [x] E19 (`results/e19_heart_screening.csv`): no honest site dropped when nobody
      attacks (Switzerland included). E12 catches 20/20 poisoned sites.
      Cross-checked catches 18/20 and twice drops honest Hungary when VA is poisoned
      (59.93, below no screening at 70.18): 4 sites = references of 2 hospitals.
- [x] Figure `results/fig_heart.png`, FINDINGS.md "Improvement 8".
- [ ] Demo heart option: dropped (decision log).

**Done when:** exact federation, screening and federated preprocessing are re-run on
the real sites, with the per-site results in CSVs.

---

## Weeks 5-6 - real network

Why: today every hospital is a list element in one Python process. Real federation
has transport, delay, and hospitals that drop out halfway.

### Decision: stdlib transport, not Flower
Flower is built around iterative FedAvg rounds of model weights. This method sends
sufficient statistics once per layer, and masked sums need a custom message flow
anyway. `multiprocessing.connection` (Listener/Client with an `authkey`) is in the
standard library and gives authenticated framed messages over TCP. No new dependency.
Caveat to state: it pickles messages, so it is only safe between machines that share the
authkey (a LAN demo, not the internet). Arrays go as raw bytes with a shape/dtype header.

### Week 5
- [x] `src/net.py`: `server`, `hospital`, `local` and `check` roles. Mask seeds by
      Diffie-Hellman (RFC 3526 group 14, rebuilt from pi and checked), a fresh
      stream per round; preprocessing sums masked too.
- [x] Self-check: 4 site processes over TCP == in-process simulator (4.4e-12).
- [x] E20 (`results/e20_network.csv`): full masked training 0.17 s (2 hospitals) to
      1.47 s (10); about 1.3 MB uploaded per hospital; integer masks cost 5x the bytes.

### Week 6
- [x] Drop-out: a hospital that disconnects mid-round is dropped and the round redone
      among the survivors (one restart, ~38 ms). Its earlier rounds stay in.
- [ ] Multi-laptop run: needs the laptops; steps in README ("Across laptops").
      Not measured here, so no Wi-Fi latency is claimed anywhere.
- [x] Demo fallback: `python -m src.net local` runs server + 4 sites on one machine.

**Done when:** live multi-laptop run, with bytes and latency measured.

---

## Weeks 7-8 - harder attackers

Why: E12 only tests whole-site label flips, the easiest attacker to spot.

### Week 7
- [x] Partial flips 10-100%, random and targeted (only positives -> healthy), 1
      attacker; CKD IID, CKD Dirichlet 0.5, heart (each site in turn). E21,
      `results/e21_partial_flips.csv`.
- [x] Breaking point (>= 80% caught): random flips 60% under E12 on CKD IID and
      heart, 50% on CKD Dirichlet 0.5. Targeted flips: 90% on CKD IID, never on
      the heart sites.
- [x] At 50% a random flip is noise: scores sit near zero and the undetected
      damage is a few points, as expected.

### Week 8
- [x] Rule-aware attacker (oracle over the grid, `results/e21_rule_aware.csv`):
      targeted on heart removes ~23 points of sensitivity, same as no screening.
- [x] Scaling (E22): at 10x a whole-site flip escapes E12 on the heart sites (0%
      caught, accuracy 28.6): the skew guard reads inflated counts as
      "too little evidence to judge". Fix is a policy outside the protocol (verified
      sizes, or a fail-closed guard); stated, not solved.
- [x] Figure `results/fig_attacks.png`, FINDINGS.md "Limitation 2".

**Done when:** detection rate against flip fraction, with the breaking point stated,
plus the rule-aware attacker's undetected damage.

---

## Final weeks - report and viva

- [x] Re-ran `python -m src.experiments --all` and `python -m src.figures` from a clean
      checkout (`git archive HEAD`, results/ emptied): all 20 experiments and 15
      figures regenerate, exit 0, 20 min 20 s on the test laptop. `pytest tests/`:
      56 passed (48 in the browser).
- [x] End-term report: `docs/FINDINGS.md` now carries Improvements 7-9 and Limitation
      2 alongside the mid-term findings; README updated to match.
- [x] Deck: the plan slide is replaced by three results slides (masked screening,
      real hospitals over a network, what screening cannot stop); 9 mandated sections
      kept; speaker notes still budget 10:00.
- [x] Citations checked on 22 Oct: all hold. SEEK's 17.2% is a screening cohort, not
      a national estimate; ELM* gained its DOI.
- [x] Q/A prep: outdated answers replaced, eight end-term questions added.
- [ ] Two mock vivas, focused on what changed since mid-term (QA_PREP "End-term
      questions" is the script).
- [ ] Multi-laptop run (README "Across laptops"): needs the laptops.

---

## Decision log

| Date | Decision | Why |
|---|---|---|
| 21 Oct | Weeks 1-2 use cross-checked group screening, not LOO sums or self-scoring | LOO sums reveal single uploads by subtraction; self-scores are unbinding; group scores are linear in the upload, so a sum check binds them |
| 21 Oct | Exposure audit is a rank test over revealed sets, run on every experiment | "Never reveals a single upload" is a claim about set algebra, so test it, do not assume it |
| 21 Oct | Secure sums use integer masks mod 2^320 over an exact 2^200 fixed-point encoding, not float masks | Float masks broke exactness (beta off by 3.5e-3); integer masking is what SecAgg does, and it is exact and uniformly hiding |
| 21 Oct | Default policy is withholding: an honest hospital whose sum a drop would isolate is left out, not exposed | Privacy is the point of this block; the cost (data lost, ~3.5 points in the worst row) is measured and stated |
| 21 Oct | A detected lie aborts the round instead of guessing the liar | Finding the liar needs sums over smaller sets, which would expose honest hospitals |
| 21 Oct | Fewer than 4 hospitals: masked sum without screening | Two groups of two is the minimum; a group of one publishes its upload |
| 21 Oct | Deck changes wait for the final weeks | `build_ppt.py` is the mid-term deck; the end-term deck is rebuilt once, from all four blocks |
| 22 Oct | Heart experiments use 14 features (drop `ca`, `thal`, `slope`, `chol`) | Imputed as a constant at sites that never record them, they help a pooled split and hurt the one site that records them (E17) |
| 22 Oct | Leave-one-site-out pulled into week 3 | A pooled split cannot show a site shortcut; only an unseen hospital can |
| 22 Oct | Demo stays on CKD; heart results go in the report and deck | The bedside tab and its tests are built around CKD inputs; a second data set doubles the demo for no new claim |
| 22 Oct | At 4 hospitals, recommend plain leave-one-out screening and say privacy and screening still trade | Cross-checked screening dropped an honest site in 2/20 heart runs; E16 says it needs ~10 sites |
| 22 Oct | Drop-out handled by restarting the round among survivors | Simplest correct recovery; secret-shared recovery is a protocol of its own |
| 22 Oct | Preprocessing sums are masked too in the networked run | Column counts and sums per site are uploads like any other; no reason to leave them plain |
| 22 Oct | Rule-aware attacker modelled as an oracle over the flip grid | An upper bound on undetected damage needs no attack algorithm, only the screen itself |
| 22 Oct | Scaling vulnerability reported, not patched | The guard trades honest-outlier false alarms for an attack surface; which side to take is policy, and a patch would hide the trade |
| 21 Oct | Network layer on stdlib `multiprocessing.connection`, not Flower | One-shot sufficient statistics do not fit Flower's FedAvg loop; no new dependency |
