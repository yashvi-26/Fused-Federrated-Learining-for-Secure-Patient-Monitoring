"""Pair-secret establishment for the masks: Diffie-Hellman and two alternatives.

The masks of src/secure_screen.py need one secret per pair of hospitals, known to
both and not to the server. Three ways to get it are implemented behind one
interface so the networked protocol (src/net.py) can run with any of them:

  dh      finite-field Diffie-Hellman, RFC 3526 2048-bit MODP group (the default;
          Python integers only, no dependency). ~112-bit security.
  dh_ossl the same group and protocol computed by OpenSSL (through the
          cryptography package): separates the cost of the algorithm from that of
          pure-Python big-integer arithmetic.
  ecdh    elliptic-curve Diffie-Hellman on Curve25519 (X25519, RFC 7748).
          ~128-bit security, 32-byte public keys.
  rsa     RSA-OAEP key transport (RFC 8017), 2048-bit keys: for each pair the
          lower-indexed hospital draws a random 32-byte secret and encrypts it to
          the other's public key; the server relays the ciphertexts. Needs one
          extra message round and n(n-1)/2 ciphertexts. ~112-bit security.
  rsa3072 same with 3072-bit keys, ~128-bit security.

    python -m src.keyx     -> self-check, then results/e24_keyx_micro.csv
"""
import csv
import os
import secrets
import time

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import dh as _dh, padding, rsa, x25519

SCHEMES = ("dh", "dh_ossl", "ecdh", "rsa", "rsa3072")
SECURITY_BITS = {"dh": 112, "dh_ossl": 112, "ecdh": 128, "rsa": 112, "rsa3072": 128}
_OAEP = padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None)


def _dh_group():
    from .net import G, P
    return G, P


class KeyExchange:
    """One hospital's side. `public()` goes in the hello message; `agree()` turns
    the peers' public values (plus, for RSA, the relayed ciphertexts) into secrets."""

    def __init__(self, scheme):
        assert scheme in SCHEMES, scheme
        self.scheme = scheme
        t = time.perf_counter()
        if scheme == "dh":
            G, P = _dh_group()
            self._sk = secrets.randbelow(P - 3) + 2
            self._pk = pow(G, self._sk, P)
        elif scheme == "dh_ossl":
            G, P = _dh_group()
            self._sk = _dh.DHParameterNumbers(P, G).parameters().generate_private_key()
            self._pk = self._sk.public_key().public_numbers().y
        elif scheme == "ecdh":
            self._sk = x25519.X25519PrivateKey.generate()
            self._pk = self._sk.public_key().public_bytes(serialization.Encoding.Raw,
                                                         serialization.PublicFormat.Raw)
        else:
            bits = 3072 if scheme == "rsa3072" else 2048
            self._sk = rsa.generate_private_key(public_exponent=65537, key_size=bits)
            self._pk = self._sk.public_key().public_bytes(serialization.Encoding.DER,
                                                         serialization.PublicFormat.SubjectPublicKeyInfo)
        self.keygen_s = time.perf_counter() - t
        self.agree_s = 0.0
        self._mine = {}          # RSA: secrets this hospital chose

    def public(self):
        return self._pk

    def public_bytes(self):
        return (self._pk.bit_length() + 7) // 8 if isinstance(self._pk, int) else len(self._pk)

    @property
    def interactive(self):
        """Key transport needs a second message: ciphertexts relayed by the server."""
        return self.scheme.startswith("rsa")

    def outgoing(self, me, pubs):
        """RSA only: {peer: ciphertext} for every higher-indexed peer."""
        t = time.perf_counter()
        out = {}
        for j, pk in pubs.items():
            if j > me:
                s = secrets.token_bytes(32)
                self._mine[j] = s
                out[j] = serialization.load_der_public_key(pk).encrypt(s, _OAEP)
        self.agree_s += time.perf_counter() - t
        return out

    def agree(self, me, pubs, incoming=None):
        """{peer: shared secret as hex}. incoming = {peer: ciphertext} for RSA."""
        t = time.perf_counter()
        sec = {}
        for j, pk in pubs.items():
            if j == me:
                continue
            if self.scheme == "dh":
                _, P = _dh_group()
                sec[j] = format(pow(pk, self._sk, P), "x")
            elif self.scheme == "dh_ossl":
                G, P = _dh_group()
                peer = _dh.DHPublicNumbers(pk, _dh.DHParameterNumbers(P, G)).public_key()
                sec[j] = self._sk.exchange(peer).hex()
            elif self.scheme == "ecdh":
                sec[j] = self._sk.exchange(x25519.X25519PublicKey.from_public_bytes(pk)).hex()
            else:
                sec[j] = (self._mine[j] if j > me else self._sk.decrypt(incoming[j], _OAEP)).hex()
        self.agree_s += time.perf_counter() - t
        return sec


def setup_in_memory(scheme, n):
    """All n hospitals' key setup without a network: (secrets per hospital, stats)."""
    kx = [KeyExchange(scheme) for _ in range(n)]
    pubs = {i: k.public() for i, k in enumerate(kx)}
    inbox = {i: {} for i in range(n)}
    ct_bytes = 0
    if kx[0].interactive:
        for i, k in enumerate(kx):
            for j, ct in k.outgoing(i, pubs).items():
                inbox[j][i] = ct
                ct_bytes += len(ct)
    sec = [k.agree(i, pubs, inbox[i]) for i, k in enumerate(kx)]
    return sec, {"keygen_s": [k.keygen_s for k in kx], "agree_s": [k.agree_s for k in kx],
                 "pub_bytes": kx[0].public_bytes(), "ct_bytes": ct_bytes}


def check():
    for s in SCHEMES:
        sec, _ = setup_in_memory(s, 5)
        for i in range(5):
            for j in range(5):
                if i != j:
                    assert sec[i][j] == sec[j][i], (s, i, j)
        assert len({sec[i][j] for i in range(5) for j in range(5) if i < j}) == 10, s
    print("OK  all five schemes give every pair the same secret, distinct across pairs")


def micro(repeats=5, sizes=(4, 10, 20)):
    rows = []
    for s in SCHEMES:
        for n in sizes:
            for r in range(repeats):
                _, st = setup_in_memory(s, n)
                msgs = 2 * n + (2 * n if s.startswith("rsa") else 0)   # hello + setup (+ ct up + ct down)
                pub_traffic = n * st["pub_bytes"] + n * n * st["pub_bytes"]  # up once, broadcast to all
                rows.append({"scheme": s, "hospitals": n, "repeat": r,
                             "keygen_ms": 1000 * sum(st["keygen_s"]) / n,
                             "agree_ms": 1000 * sum(st["agree_s"]) / n,
                             "per_hospital_ms": 1000 * (sum(st["keygen_s"]) + sum(st["agree_s"])) / n,
                             "public_key_bytes": st["pub_bytes"],
                             "setup_traffic_kb": (pub_traffic + 2 * st["ct_bytes"]) / 1024,
                             "messages": msgs, "rounds": 2 if s.startswith("rsa") else 1,
                             "security_bits": SECURITY_BITS[s]})
    os.makedirs("results", exist_ok=True)
    with open("results/e24_keyx_micro_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    import statistics as stt
    summ = []
    for s in SCHEMES:
        for n in sizes:
            rr = [r for r in rows if r["scheme"] == s and r["hospitals"] == n]
            summ.append({"scheme": s, "hospitals": n,
                         **{k: round(stt.median([r[k] for r in rr]), 3)
                            for k in ("keygen_ms", "agree_ms", "per_hospital_ms", "setup_traffic_kb")},
                         "public_key_bytes": rr[0]["public_key_bytes"], "messages": rr[0]["messages"],
                         "rounds": rr[0]["rounds"], "security_bits": rr[0]["security_bits"]})
    with open("results/e24_keyx_micro.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader(); w.writerows(summ)
    for r in summ:
        print(r)


if __name__ == "__main__":
    check()
    micro()
