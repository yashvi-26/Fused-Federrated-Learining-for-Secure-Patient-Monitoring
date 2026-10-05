"""RTS-DELM: the two mutually-exclusive readings of the paper's method.

The paper specifies the algorithm twice, incompatibly:

  Variant A (methodology step 3): random frozen hidden layers, output weights
      solved analytically by the Moore-Penrose pseudoinverse. No backprop.
      -> class DELM below.
  Variant B (hyperparameter paragraph): 128/64/32 ReLU + sigmoid trained with
      Adam, lr=0.001, batch=32, 100 epochs. Pure backprop.
      -> sklearn MLPClassifier, built by make_variant_b().

An ELM has no gradient steps and an Adam-trained MLP has no pseudoinverse, so
only one of these can be what was run. We implement both and report both.

OSELM adds the recursive least-squares update that makes the "Real-Time
Sequential" in the paper's own acronym actually true -- the paper describes
sequential processing but specifies only a batch pseudoinverse.
"""
import numpy as np

HIDDEN = (128, 64, 32)   # the paper's stated architecture


def _relu(z):
    return np.maximum(z, 0.0)


class DELM:
    """Stacked random-feature network with an analytically solved output layer.

    Hidden weights are drawn once and frozen; only `beta` is learned, by solving
    the ridge-regularised least-squares problem

        beta = (H^T H + I/C)^-1 H^T T

    which reduces to the plain Moore-Penrose solution beta = pinv(H) T as
    C -> inf (set C=None for exactly that).

    In the federated setting every client MUST share identical hidden weights,
    or their `beta` vectors live in different random feature spaces and
    averaging them is meaningless. We enforce this by seeding the hidden layers
    from a server-broadcast seed -- a requirement the paper never mentions.
    """

    def __init__(self, hidden=HIDDEN, C=1e4, seed=42, n_classes=2):
        self.hidden, self.C, self.seed, self.n_classes = hidden, C, seed, n_classes
        self.Ws, self.bs, self.beta = None, None, None

    def _init_hidden(self, n_features):
        rng = np.random.default_rng(self.seed)
        self.Ws, self.bs, prev = [], [], n_features
        for h in self.hidden:
            # Scaled uniform init keeps pre-activations in a sane range so the
            # stacked ReLU features neither saturate nor collapse to zero.
            lim = np.sqrt(6.0 / (prev + h))
            self.Ws.append(rng.uniform(-lim, lim, (prev, h)))
            self.bs.append(rng.uniform(-lim, lim, h))
            prev = h

    def hidden_features(self, X):
        """Project inputs through the frozen random stack -> H."""
        if self.Ws is None:
            self._init_hidden(X.shape[1])
        Z = np.asarray(X, dtype=float)
        for W, b in zip(self.Ws, self.bs):
            Z = _relu(Z @ W + b)
        return Z

    def _targets(self, y):
        T = np.full((len(y), self.n_classes), -1.0)
        T[np.arange(len(y)), np.asarray(y, int)] = 1.0
        return T

    def fit(self, X, y):
        H = self.hidden_features(X)
        T = self._targets(y)
        if self.C is None:
            self.beta = np.linalg.pinv(H) @ T
        else:
            d = H.shape[1]
            self.beta = np.linalg.solve(H.T @ H + np.eye(d) / self.C, H.T @ T)
        return self

    def decision(self, X):
        return self.hidden_features(X) @ self.beta

    def predict(self, X):
        return self.decision(X).argmax(1)

    def predict_proba(self, X):
        """Softmax over the raw decision scores (ELM outputs are unnormalised)."""
        s = self.decision(X)
        s = s - s.max(1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(1, keepdims=True)

    # ---- federated plumbing: only `beta` ever leaves the client ----
    def get_weights(self):
        return self.beta.copy()

    def set_weights(self, beta):
        self.beta = np.asarray(beta, dtype=float).copy()

    @property
    def n_params(self):
        return self.hidden[-1] * self.n_classes


class OSELM(DELM):
    """Online-sequential ELM: recursive least squares, no retraining from scratch.

    Boyd/RLS update for a new chunk (H_k, T_k):
        P_k    = P_{k-1} - P_{k-1} H_k^T (I + H_k P_{k-1} H_k^T)^-1 H_k P_{k-1}
        beta_k = beta_{k-1} + P_k H_k^T (T_k - H_k beta_{k-1})

    Processing a stream chunk-by-chunk is mathematically identical to one batch
    ridge solve over all the data seen so far -- asserted in the self-check.
    """

    def fit(self, X, y):
        H, T = self.hidden_features(X), self._targets(y)
        d = H.shape[1]
        self.P = np.linalg.inv(H.T @ H + np.eye(d) / self.C)
        self.beta = self.P @ H.T @ T
        return self

    def partial_fit(self, X, y):
        H, T = self.hidden_features(X), self._targets(y)
        S = np.eye(len(H)) + H @ self.P @ H.T
        K = self.P @ H.T @ np.linalg.inv(S)
        self.P = self.P - K @ H @ self.P
        self.beta = self.beta + self.P @ H.T @ (T - H @ self.beta)
        return self


class DeepELM_AE(DELM):
    """Canonical Deep ELM (Tang, Deng & Huang, IEEE TNNLS 27(4):809-821, 2016).

    The paper says "three hidden layers, 128/64/32" but never says how those
    layers are obtained. Read literally -- stacked *untrained random* layers --
    accuracy collapses, because each random ReLU projection discards
    information and by 32 dimensions little is left.

    The canonical construction instead pretrains each layer as an ELM
    autoencoder: a random projection is used to reconstruct the layer's own
    input, and the *reconstruction* weights (not the random ones) become the
    layer weights. Each layer therefore preserves its input, and depth stops
    being destructive.

        H_ae = g(Z W + b)              random projection
        v    = argmin ||H_ae v - Z||^2 + ||v||^2 / C      (ridge solve)
        Z'   = g(Z v^T)                layer output, weights learned not random
    """

    def _init_hidden(self, n_features):
        raise RuntimeError("DeepELM_AE builds its layers from data; call fit() first")

    def _build(self, X):
        rng = np.random.default_rng(self.seed)
        Z, prev = np.asarray(X, float), X.shape[1]
        self.Ws, self.bs = [], []
        for h in self.hidden:
            lim = np.sqrt(6.0 / (prev + h))
            W = rng.uniform(-lim, lim, (prev, h))
            b = rng.uniform(-lim, lim, h)
            H_ae = _relu(Z @ W + b)
            # Reconstruct this layer's input from the random features.
            v = np.linalg.solve(H_ae.T @ H_ae + np.eye(h) / self.C, H_ae.T @ Z)
            self.Ws.append(v.T)                 # learned, not random
            self.bs.append(np.zeros(h))         # canonical ML-ELM uses no bias here
            Z, prev = _relu(Z @ v.T), h
        return self

    def hidden_features(self, X):
        if self.Ws is None:
            raise RuntimeError("call fit() before hidden_features()")
        Z = np.asarray(X, float)
        for W, b in zip(self.Ws, self.bs):
            Z = _relu(Z @ W + b)
        return Z

    def fit(self, X, y):
        self._build(X)
        return super().fit(X, y)


def make_variant_b(seed=42, max_iter=100):
    """The paper's other spec: 128/64/32 ReLU, Adam, lr 0.001, batch 32, 100 epochs."""
    from sklearn.neural_network import MLPClassifier
    return MLPClassifier(hidden_layer_sizes=HIDDEN, activation="relu",
                         solver="adam", learning_rate_init=0.001,
                         batch_size=32, max_iter=max_iter, random_state=seed)


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # 1. Pseudoinverse solves a known linear system exactly.
    A = rng.normal(size=(60, 8)); x = rng.normal(size=(8, 2))
    assert np.allclose(np.linalg.pinv(A) @ (A @ x), x, atol=1e-8)

    # 2. Clients sharing a seed share hidden features; different seeds do not.
    X = rng.normal(size=(40, 24))
    assert np.allclose(DELM(seed=7).hidden_features(X), DELM(seed=7).hidden_features(X))
    assert not np.allclose(DELM(seed=7).hidden_features(X), DELM(seed=8).hidden_features(X))

    # 3. OS-ELM streaming == one batch solve over the same data (the RLS identity).
    Xs, ys = rng.normal(size=(300, 24)), rng.integers(0, 2, 300)
    batch = DELM(seed=1).fit(Xs, ys)
    online = OSELM(seed=1).fit(Xs[:100], ys[:100])
    for s in range(100, 300, 50):
        online.partial_fit(Xs[s:s + 50], ys[s:s + 50])
    assert np.allclose(batch.beta, online.beta, atol=1e-6), \
        np.abs(batch.beta - online.beta).max()

    # 4. Only the output layer is communicated.
    m = DELM()
    m.fit(Xs, ys)
    assert m.get_weights().shape == (32, 2) and m.n_params == 64


    # 5. ELM-autoencoder layers preserve information that random stacking destroys.
    Xi = rng.normal(size=(200, 24)); yi = (Xi[:, 0] + Xi[:, 3] > 0).astype(int)
    rand_stack = DELM(hidden=(128, 64, 32), seed=1).fit(Xi, yi)
    ae_stack = DeepELM_AE(hidden=(128, 64, 32), seed=1).fit(Xi, yi)
    r_acc = (rand_stack.predict(Xi) == yi).mean()
    a_acc = (ae_stack.predict(Xi) == yi).mean()
    assert a_acc >= r_acc, f"AE stack {a_acc} should not be worse than random {r_acc}"
    print(f"    deep stack on a linearly-separable task: "
          f"random {r_acc:.3f} vs ELM-AE {a_acc:.3f}")

    print("OK  pseudoinverse exact; shared-seed hidden layers match")
    print(f"    OS-ELM sequential == batch ridge solve (max diff "
          f"{np.abs(batch.beta - online.beta).max():.2e})")
    print(f"    communicated payload: {m.n_params} floats "
          f"({m.n_params * 8} bytes) per round")
