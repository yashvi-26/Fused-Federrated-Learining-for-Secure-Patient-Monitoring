# Q/A preparation

Five minutes of panel questions, 10 marks. Answer in two or three sentences, then
point at the figure. Every number here is in `results/`.

**The three numbers to never get wrong**

* Paper: **98.21%** training, **95.83%** validation.
* Ours, federated across 5 hospitals: **98.33%** validation, **4 rounds**, provably
  identical to centralised.
* Paper's own described procedure (weight averaging), implemented faithfully:
  **81.67%**.

---

### "Your number doesn't match the paper's 98.21%. Did you fail to reproduce it?"

98.21% is the paper's **training** accuracy, on the 280 records the model was fitted
on. Its held-out number is 95.83%. Our best federated model gets 98.33% on held-out
data, which is higher than both. The gap is not a reproduction failure: it is that
the paper's method is specified two incompatible ways, and we implemented both --
the literal ELM reading gives 90.33% and the stated-hyperparameter reading gives
98.67%. The paper's 95.83% sits between them. *(Figure: fig3, fig2)*

### "What is an Extreme Learning Machine, and why is there no backpropagation?"

The hidden layer weights are drawn at random and never updated. Only the output
layer is learned, and because the output layer is linear, the optimal weights come
from one least-squares solve -- the Moore-Penrose pseudoinverse -- instead of
gradient descent. Training is milliseconds, and it is a global optimum for that
random feature map, not a local one. The cost is that the features are not learned,
which is why we also tested the autoencoder-pretrained variant.

### "Then why does your deep ELM beat the random-stack version by seven points?"

Stacking three *untrained* random ReLU projections, 128 then 64 then 32, throws away
information at each step; by 32 dimensions very little of the original signal is
left. The canonical Deep ELM pretrains each layer as an autoencoder -- the layer's
weights are the ones that best reconstruct its own input -- so each layer preserves
information instead of destroying it. The paper says "deep ELM, 128/64/32" and never
says which construction it used. *(Tang, Deng & Huang, IEEE TNNLS 2016)*

### "What exactly is your contribution over the paper?"

That for this model class, federated learning does not need to approximate anything.
The ridge solution depends on the data only through two sums, `H'H` and `H'T`. If
each hospital uploads those two matrices instead of its model weights, the server
sums them and solves once, and the answer is the **exact** centralised model --
asserted to 1e-8 in `src/fl.py`. We extended the same argument to the autoencoder
layers, so the whole network federates exactly in four rounds. The paper averages
weights, which for a closed-form solver is strictly worse: 81.67% vs 98.33%.

### "Why is averaging the weights worse? FedAvg is standard."

FedAvg is standard for gradient-trained models where the average of nearby
parameters is still a reasonable parameter. Here each hospital solves its own
least-squares problem exactly, and the mean of several exact solutions is not the
solution of the pooled problem -- particularly when each local problem is small and
ill-conditioned. Our figure shows FedAvg *degrading* as nodes are added, from 87.5%
at 2 nodes to 77.5% at 10, while exact aggregation is perfectly flat. *(fig_federated_scaling)*

### "Is the privacy real, or is it security theatre?"

The cryptography is real and verified: pairwise additive masking reconstructs the
true sum to 5e-13, Paillier to 9e-07, both asserted in `src/crypto.py`. What is not
real is the paper's "95% privacy improvement." We ran the standard membership
inference attack and measured AUC 0.50 -- chance -- *before* any encryption, so there
is no 45% attack success to reduce to 5%. Encryption stops the *server* from seeing
individual hospitals' updates; it does not change what the final model leaks,
because the final model is bit-identical either way.

### "So your system has no privacy benefit?"

It has one, and a precise one: raw patient records never leave the hospital, and the
server never sees any single hospital's contribution -- only the masked total.
That is the defensible claim. The claim we could not support is that encryption
reduces what an attacker learns from the *released model*; that is a different
threat, and on this dataset there is nothing measurable to defend against.

### "400 samples. Is that enough to conclude anything?"

No, and that is one of our findings. With 120 test points, one patient is 0.83
accuracy points, so Table 5's ranking of methods separated by one or two points is
not meaningful. We ran 10 seeds x stratified 5-fold -- 50 folds per model -- and the
paper's 95.83% falls outside the 95% confidence interval of every variant we built.
The right next step is an external cohort, which is on the Future Work slide.
*(fig_cv_confidence)*

### "What does 'fused' mean in Fused Federated Learning?"

The paper never defines it operationally. Reading the architecture, it means the
combination of federated learning with the RTS-DELM model plus the encryption layer
-- fusion of techniques, not fusion of data or sensor modalities. We say so plainly
rather than guessing; it is listed as an under-specification, not a defect.

### "Is your Paillier implementation actually homomorphic, or just encrypt-decrypt?"

Actually homomorphic. The server multiplies ciphertexts together and never holds the
private key; multiplying Paillier ciphertexts adds the plaintexts. We quantise to
fixed point at 2^20 first, since Paillier is integer-only, which is where the 9e-07
reconstruction error comes from. The `phe` library provides the primitive; the
protocol is ours.

### "You say +15% overhead is wrong. What did you measure?"

Paillier ciphertext is twice the key size per value regardless of plaintext, so a
1024-bit key gives 32x bandwidth inflation structurally -- 2.5 KiB of weights becomes
80 KiB. In time, one aggregation of 320 values took 7.2 seconds against 0.01
milliseconds plaintext. This matches the literature: BatchCrypt (USENIX ATC 2020)
exists specifically because naive Paillier FL is orders of magnitude too slow.
+15% is not reachable with the scheme the paper names. *(fig_crypto_overhead)*

### "Is your method robust to a malicious hospital?"

No, and we say so. A poisoned hospital's sufficient statistics enter the sum
directly, so exact aggregation inherits the attack exactly. We tested four robust
aggregators on the weight-averaging path: one malicious node out of five costs
FedAvg six points, and at two out of five every aggregator collapses -- expected,
since trimmed mean and Krum have a breakdown point below n/2. Robust aggregation of
sufficient statistics is the clearest next piece of work. *(fig_poisoning)*

### "Why not use PyTorch / Flower / TensorFlow Federated?"

An ELM is one linear solve, so NumPy is the whole implementation; adding a deep
learning framework would have added dependencies and no capability. For the
federation we wrote a ~200-line in-process simulator rather than using Flower,
because every result here is a deterministic computation on a fixed seed, and a
network layer would add flakiness in a live demo without changing a single number.
The one framework we did use is scikit-learn, for the Adam-MLP variant, because it
matches the paper's stated hyperparameters exactly.

### "How do you know your implementation is correct and not just lucky?"

Each module has an assert-based self-check that runs with `python -m src.<module>`.
The ones that matter: exact federated aggregation equals centralised training to
1e-8; federated Deep ELM-AE is bit-identical to centralised in both layer weights
and output weights to 1e-6; the OS-ELM recursive update equals the batch solve to
6e-14; masked aggregation and Paillier both reconstruct the true sum; and
`src/metrics.py` asserts that our metric code reproduces the paper's own Table 2 and
Table 3 arithmetic exactly. If any of those break, the result is wrong and the test
fails loudly.

### "What is RTS in RTS-DELM, and does your system do it?"

Real-Time Sequential. The paper's acronym promises streaming updates but its
specified method is a batch pseudoinverse that must be recomputed from scratch for
every new record. We implemented OS-ELM, whose recursive least-squares update folds
in a new patient in 0.107 ms versus 1.96 ms to retrain -- 18x faster, and exact, so
the accuracy is identical to batch. *(fig_sequential)*

### "Could this be deployed in a hospital?"

Not as it stands, and nothing in our results would justify that. 400 patients from
one cohort, no external validation, no calibration study, no prospective trial, and
a screening task where a false negative is a missed kidney disease. What we have
built is a reproduction and a methods contribution. Clinical deployment needs an
external cohort and a regulatory pathway, both on the Future Work slide.

### "What would you do next, with another month?"

Three things, in order: robust aggregation of sufficient statistics, which is the
real gap in our own method; a formal differential privacy analysis with a derived
sensitivity bound so we can state an epsilon instead of just adding noise; and an
external validation cohort, because every conclusion here rests on 400 records.

---

## Things to concede immediately if challenged

Conceding a real limitation fast is worth more marks than defending it.

* Our 98.33% is one seed on one split; the cross-validation figure is the honest
  summary, not the headline.
* Exact aggregation is not Byzantine-robust. Stated in the findings, not hidden.
* We report no epsilon, so our noise experiment is a DP-style mechanism and not a
  differential privacy guarantee.
* We could not verify the paper's dataset identity from the paper itself -- we
  inferred UCI CKD from the record counts and class balance matching exactly.
* The paper is not reproducible as written; both of our readings are
  interpretations, and we say which is which everywhere.
