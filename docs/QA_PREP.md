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

Plain exact aggregation is not -- a poisoned hospital's statistics enter the sum
directly. That is why we added screening. For each hospital the server solves the
model from everyone else and checks whether it agrees with that hospital's labels;
negative agreement means its labels are backwards, so it is dropped. With two
poisoned hospitals of five, accuracy goes from 68.8% to 96.0%, where median, trimmed
mean and Krum were all at 65.8% or below. With no attacker it never fired in 15 runs,
so the exact result is kept. *(fig_screening)*

### "When does screening fail?"

When the poisoned hospitals hold most of a class. Then they are the consensus, and
screening removes the honest side instead -- under extreme skew it can make things
worse. Every robust aggregator assumes an honest majority; ours needs it per class.
We show those cells in the figure rather than hiding them.

### "Why is the threshold zero? Did you tune it?"

No tuning. agree_k is the average of prediction times label over that hospital's
patients, under the others' model. Zero is what a model that knows nothing about
the hospital would score; negative is worse than a coin flip. With plus/minus-one
targets, flipping every label simply negates B_k, so the sign is exactly the thing
an attack changes.

### "Doesn't screening defeat the encryption?"

It did at mid-term; not any more. Plain screening reads each hospital's A_k and
B_k, which secure aggregation hides. Cross-checked screening splits the hospitals
into two groups, so the server only ever sees group sums, and scores each hospital
against the *other* group's model. That score is linear in the hospital's own
upload, so the scores have to add up to a number the server can compute, and a
liar breaks the sum: caught in 80 of 80 runs. A rank test checks that no kept
hospital can be solved for: 0 exposed in 200 runs. The cost: it needs about 10
hospitals to match plain screening; at 4-5 it is weaker (FINDINGS, Improvement 7).
Related work on the same tension: So, Güler & Avestimehr, IEEE JSAC 2021.

### "Is summing H'H and H'T your invention?"

No, and we cite it on the literature slide: ELM* (Xin et al., 2014) sums them in
MapReduce to scale ELM in a data centre. What is ours is carrying it into an
untrusted federation -- through the autoencoder layers and the preprocessing, against
poisoning with screening, next to secure aggregation -- and showing it beats the
paper's own weight averaging by 16.7 points.

### "You say four rounds instead of twenty. Is it cheaper?"

In rounds, yes. In bytes, no: 1.4 MiB total for five hospitals against 51 KiB for
twenty rounds of FedAvg, because each autoencoder layer uploads a matrix rather than
a vector. The slide states that trade-off. 1.4 MiB is still small for a hospital link,
and fewer rounds means fewer chances for a flaky connection to stall training.

### "Your preprocessing result is 99.17%. Why is the headline 98.33%?"

Federated preprocessing has to impute with the mean, because a median is not a sum.
That changes the pipeline, so the 0.83-point difference is mean vs median, not
federation. We keep the pooled pipeline for the headline so it stays comparable with
the paper, and claim only that federating preprocessing costs nothing.

### "What real-world problem does this solve?"

Hospitals that may not share patient records -- under India's DPDP Act 2023, HIPAA or
GDPR -- can still train one CKD screening model together and get exactly the model
pooling would give. Each hospital's part is a few small matrices, computed in
milliseconds on an ordinary CPU, so a district hospital can take part. And a site
whose labels are coded backwards, which happens in data integration as well as in
attacks, is caught automatically. CKD matters because it is common and silent: over
800 million people, and most do not know they have it.

### "What was the hardest problem you hit?"

Two, both on the Work Done slide. The autoencoder layers looked impossible to
federate, because pretraining a layer needs data -- until we saw each layer is itself
a ridge solve, so the same two sums carry it. And we found our own preprocessing was
quietly fitting on pooled data, which contradicts the whole premise; fixing it gave
Improvement 6.

### "Explain the algorithm in thirty seconds."

Round zero: hospitals upload column sums, the server returns mean and standard
deviation. Rounds one to three: for each autoencoder layer, hospitals upload H'H and
H'Z, the server solves and broadcasts the layer. Round four: hospitals upload H'H and
H'T, the server screens out anyone the others contradict, sums the rest and solves
once. If nobody is screened out, the result equals centralised training exactly.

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

Three things, in order: verified hospital sizes, because an attacker that inflates
its upload walks through screening (Limitation 2); a formal differential privacy
analysis with a derived sensitivity bound so we can state an epsilon; and a
detector for sick-to-healthy flips, which sign-based screening cannot see.

---

## End-term questions

### "What did you do after the mid-term?"

Four blocks, each in `decision.md` with its decisions: screening that works on
masked uploads; four real hospitals instead of random splits (UCI Heart Disease);
the federation over TCP with one process per hospital; and harder attackers. Each
ended in a CSV, a figure and a FINDINGS section, including the parts that failed.

### "How can the server check a score it cannot see the inputs of?"

Linearity. Hospital k reports r_k = <beta_other, B_k>. The server knows beta_other
and the group's sum B_group, so the honest reports must add up to
<beta_other, B_group>. It never learns B_k, only that the reports are consistent
with the uploads.

### "Why integers mod 2^320 instead of ordinary float masks?"

Float masks cancel only to about 1e-10, and the ridge solves amplified that to
3.5e-3 on beta. Real secure aggregation works in modular integers; we encode every
float exactly at a 2^200 scale, so masks cancel exactly and the masked upload is
uniformly random.

### "Why do you withhold an honest hospital? Isn't that throwing data away?"

Yes, deliberately. If an attacker shares a group with one honest hospital,
dropping the attacker turns the group sum into that hospital's own upload. We
leave it out unblamed rather than expose it. At 10 hospitals this never happens.

### "Did federation actually help any real hospital?"

Cleveland: balanced accuracy 74.5 alone, 78.7 federated, 79.8 with its own
threshold. VA Long Beach mostly needed the threshold: its specificity went from 25%
to 41%. Switzerland has only 2-3 healthy test patients, so we do not claim
anything about it.

### "Why did you drop ca and thal? They are strong predictors."

Three of the four hospitals almost never record them. Imputed, they become a
constant at those sites, so they can encode which hospital rather than which
patient. They help on a random split and hurt on Cleveland, the one site that
records them, when the model is trained on the other three (70.3 vs 74.6).

### "Is it really over a network?"

Over TCP between separate OS processes, each loading only its own site, with
masks agreed by Diffie-Hellman. Same model as in-process to 4e-12. We measured it on
one machine, so we claim protocol cost, not Wi-Fi latency; the README has the
multi-laptop commands.

### "What attack beats your screening?"

Three. Flipping under half the labels (noise, a few points of damage). Relabelling
only sick patients as healthy: no screen catches it reliably on the heart sites,
and it removes about 23 points of sensitivity. And inflating the upload: at 10x
even a whole-site flip escapes, because our skew guard reads the inflated counts as
too little evidence to judge.

---

## Things to concede immediately if challenged

Conceding a real limitation fast is worth more marks than defending it.

* Our 98.33% is one seed on one split; the cross-validation figure is the honest
  summary, not the headline.
* Plain exact aggregation is not Byzantine-robust; screening fixes it only while
  honest hospitals hold the majority of each class, and on masked uploads only well
  at around 10 hospitals.
* Our own skew guard is exploitable by an attacker that inflates its upload; the
  fix (verified sizes) is outside the protocol and we have not built it.
* The multi-laptop run was not measured; the network numbers are localhost.
* Summing H'H and H'T is known (ELM*, 2014). Our contribution is the federated,
  adversarial setting around it.
* Exact Deep ELM-AE uses fewer rounds but more bytes than FedAvg.
* We report no epsilon, so our noise experiment is a DP-style mechanism and not a
  differential privacy guarantee.
* We could not verify the paper's dataset identity from the paper itself -- we
  inferred UCI CKD from the record counts and class balance matching exactly.
* The paper is not reproducible as written; both of our readings are
  interpretations, and we say which is which everywhere.
