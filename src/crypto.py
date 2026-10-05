"""Secure aggregation: additive masking (SecAgg) and Paillier homomorphic encryption.

The paper claims homomorphic encryption plus SMPC but specifies no scheme, no
key size and no protocol, and reports a "+15% computational overhead" with no
stated methodology. This module implements both primitives for real and
measures what they actually cost.

Why this composes with src/fl.py: exact federated ELM aggregates A_k and B_k,
which are SUMS over clients. Both primitives here compute a sum and nothing
else, so neither perturbs the result -- secure aggregation of an exact ELM is
still exact. That is asserted in the self-check below.

  * additive masking (Bonawitz et al., ACM CCS 2017): clients add pairwise
    masks that cancel in the sum. Information-theoretically hiding, essentially
    free, but reveals the sum to the server and needs a dropout recovery path.
  * Paillier: Enc(a)*Enc(b) = Enc(a+b). The server never sees plaintext at all,
    but pays a large constant factor.
"""
import time
import numpy as np

SCALE = 2 ** 20          # fixed-point scale, as real HE deployments use


def pairwise_masks(n_clients, shape, seed=0):
    """Masks that sum to exactly zero across clients.

    Client i and client j derive a shared random r_ij from a common seed; i adds
    it and j subtracts it, so every term cancels once all clients are summed.
    """
    masks = [np.zeros(shape) for _ in range(n_clients)]
    rng = np.random.default_rng(seed)
    for i in range(n_clients):
        for j in range(i + 1, n_clients):
            r = rng.normal(0, 1e3, shape)      # large relative to the signal
            masks[i] += r
            masks[j] -= r
    return masks


def secure_aggregate_masked(vectors, seed=0):
    """Sum client vectors under additive masking. Returns (sum, seconds)."""
    t0 = time.perf_counter()
    masks = pairwise_masks(len(vectors), np.shape(vectors[0]), seed)
    masked = [v + m for v, m in zip(vectors, masks)]
    total = sum(masked)                        # masks cancel here
    return total, time.perf_counter() - t0


def quantize(x, scale=SCALE):
    return np.rint(np.asarray(x, float) * scale).astype(object)


def dequantize(x, scale=SCALE):
    return np.asarray(x, float) / scale


def paillier_aggregate(vectors, key_size=2048, scale=SCALE):
    """Encrypt, sum under encryption, decrypt. Returns (sum, timings, bytes)."""
    from phe import paillier

    t0 = time.perf_counter()
    pub, priv = paillier.generate_paillier_keypair(n_length=key_size)
    t_keygen = time.perf_counter() - t0

    flat = [quantize(np.asarray(v, float).ravel(), scale) for v in vectors]

    t0 = time.perf_counter()
    encrypted = [[pub.encrypt(int(v)) for v in f] for f in flat]
    t_encrypt = time.perf_counter() - t0

    t0 = time.perf_counter()
    acc = encrypted[0]
    for e in encrypted[1:]:
        acc = [a + b for a, b in zip(acc, e)]   # homomorphic addition
    t_aggregate = time.perf_counter() - t0

    t0 = time.perf_counter()
    out = np.array([priv.decrypt(c) for c in acc], dtype=float)
    t_decrypt = time.perf_counter() - t0

    # A Paillier ciphertext modulo n^2 occupies 2*key_size bits.
    ct_bytes = 2 * key_size // 8
    n_values = sum(len(f) for f in flat)
    timings = {"keygen": t_keygen, "encrypt": t_encrypt,
               "aggregate": t_aggregate, "decrypt": t_decrypt,
               "total": t_keygen + t_encrypt + t_aggregate + t_decrypt}
    sizes = {"plaintext_bytes": n_values * 8,
             "ciphertext_bytes": n_values * ct_bytes,
             "inflation": ct_bytes / 8.0}
    return dequantize(out, scale).reshape(np.shape(vectors[0])), timings, sizes


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    vecs = [rng.normal(size=(8, 2)) for _ in range(5)]
    truth = sum(vecs)

    # 1. Masking is exact: masks cancel to floating-point round-off.
    got, t_mask = secure_aggregate_masked(vecs)
    assert np.allclose(got, truth, atol=1e-6), np.abs(got - truth).max()

    # 2. Masks genuinely hide each individual contribution.
    masks = pairwise_masks(5, (8, 2), seed=0)
    assert np.abs(masks[0]).mean() > 100, "mask must dominate the signal"
    assert np.allclose(sum(masks), 0, atol=1e-6), "masks must cancel exactly"

    # 3. Paillier round-trips to quantisation precision.
    got_he, timings, sizes = paillier_aggregate(vecs, key_size=1024)
    assert np.allclose(got_he, truth, atol=1e-5), np.abs(got_he - truth).max()

    print(f"OK  additive masking exact (max err {np.abs(got - truth).max():.2e}, "
          f"{t_mask * 1000:.2f} ms)")
    print(f"OK  Paillier homomorphic sum correct "
          f"(max err {np.abs(got_he - truth).max():.2e})")
    print(f"    80 values, 1024-bit key: encrypt {timings['encrypt']:.2f}s  "
          f"aggregate {timings['aggregate']:.3f}s  decrypt {timings['decrypt']:.2f}s")
    print(f"    ciphertext inflation {sizes['inflation']:.0f}x "
          f"({sizes['plaintext_bytes']}B -> {sizes['ciphertext_bytes']:,}B)")
