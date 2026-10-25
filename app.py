"""Live IoMT demo: five hospitals train a shared CKD model without sharing patients.

    streamlit run app.py

Three tabs, matching the three claims the deck makes:
  1. Federated round   -- watch the nodes train and the server aggregate
  2. Privacy           -- encrypt the uploads and attack the result
  3. Patient screening -- one bedside prediction from the global model
"""
import time

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from src.data import (load_ckd, preprocess_federated, partition_iid,
                      partition_dirichlet, NUMERIC, CATEGORICAL, POSITIVE_LEVEL)
from src.rtsdelm import DeepELM_AE, HIDDEN
from src.fl import federated_elm, federated_deep_elm_exact
from src.metrics import all_metrics
from src.crypto import secure_aggregate_masked, paillier_aggregate
from src.attacks import membership_inference_auc, attack_advantage

st.set_page_config(page_title="Fused Federated Learning for IoMT", layout="wide")

HOSPITALS = ["Hospital A", "Hospital B", "Hospital C", "Hospital D", "Hospital E"]


@st.cache_data
def get_data(seed=42):
    """Raw records only: scaling happens per hospital, once the split is known."""
    X, y = load_ckd()
    a, b, ytr, yte = train_test_split(X, y, test_size=0.30,
                                      random_state=seed, stratify=y)
    return ytr.to_numpy(), yte.to_numpy(), a, b


@st.cache_resource
def central_model(Xtr, ytr):
    return DeepELM_AE(seed=42).fit(Xtr, ytr)


ytr, yte, RAW_TR, RAW_TE = get_data()
# Unchecked box = the other level of that feature, not a missing value.
NEG = {c: next(v for v in RAW_TR[c].dropna().unique() if v != POSITIVE_LEVEL[c])
       for c in CATEGORICAL}

st.title("Fused Federated Learning for Secure Patient Monitoring")
st.caption("Reproduction and extension of Almogadwy & Alqarafi, *Scientific Reports* "
           "15:24263 (2025) -- UCI Chronic Kidney Disease, 400 patients, "
           "280 train / 120 validation")

tab1, tab2, tab3 = st.tabs(["Federated round", "Privacy", "Patient screening"])

# --------------------------------------------------------------- federated
with tab1:
    c1, c2 = st.columns([1, 2])
    with c1:
        n_nodes = st.slider("Hospital nodes", 2, 5, 5)
        skew = st.select_slider(
            "Data distribution across hospitals",
            options=["IID (identical case mix)", "Mild skew", "Severe skew"],
            value="IID (identical case mix)")
        method = st.radio(
            "Aggregation at the server",
            ["Exact sufficient statistics (ours)",
             "Naive weight averaging (as the paper implies)"])
        attack = st.checkbox(f"{HOSPITALS[0]} uploads flipped labels "
                             "(an attack, or a site that codes CKD backwards)")
        screen = st.checkbox("Screen uploads before summing (ours)", value=True,
                             disabled=not method.startswith("Exact"))
        masked = st.checkbox("Mask uploads while screening: the server never sees "
                             "one hospital's matrices", value=False,
                             disabled=not (method.startswith("Exact") and screen))
        go = st.button("Run federated training", type="primary")

    alpha = {"IID (identical case mix)": None, "Mild skew": 1.0,
             "Severe skew": 0.1}[skew]
    parts = (partition_iid(len(ytr), n_nodes, seed=0) if alpha is None
             else partition_dirichlet(ytr, n_nodes, alpha, seed=0))
    # Fill values, mean and std come from per-hospital sums: nothing pooled.
    Xtr, Xte, _ = preprocess_federated(RAW_TR, RAW_TE, parts)

    with c2:
        st.markdown("**What each hospital holds** (raw records never leave the node)")
        st.dataframe(pd.DataFrame({
            "Hospital": HOSPITALS[:n_nodes],
            "Patients": [len(p) for p in parts],
            "CKD cases": [int(ytr[p].sum()) for p in parts],
            "Healthy": [int((1 - ytr[p]).sum()) for p in parts],
        }), hide_index=True, width="stretch")

    if go:
        poison = (0,) if attack else ()
        with st.spinner("Hospitals training locally..."):
            t0 = time.perf_counter()
            if method.startswith("Exact"):
                mode = "secure" if (screen and masked) else screen
                model, nbytes = federated_deep_elm_exact(parts, Xtr, ytr, seed=42,
                                                         poison=poison, screen=mode)
                rounds, hist = len(HIDDEN) + 1, None
            else:
                model, hist, nbytes = federated_elm(parts, Xtr, ytr, rounds=20,
                                                    poison=poison,
                                                    Xte=Xte, yte=yte, seed=42)
                rounds = 20
            secs = time.perf_counter() - t0            # training time only

        r = all_metrics(yte, model.predict(Xte))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Validation accuracy", f"{r['accuracy']:.2f}%",
                  f"{r['accuracy'] - 95.83:+.2f} vs paper")
        m2.metric("Sensitivity (CKD caught)", f"{r['sensitivity']:.2f}%")
        m3.metric("Rounds", rounds)
        m4.metric("Uploaded", f"{nbytes / 1024:.0f} KiB", f"{secs:.2f} s")
        st.caption("Federated preprocessing imputes with the mean, so this differs "
                   "slightly from slide 10.")

        st.markdown("**Confusion matrix, validation set (N=120)** -- "
                    "same layout as Table 3 of the paper")
        st.dataframe(pd.DataFrame(
            [[r["tn"], r["fp"]], [r["fn"], r["tp"]]],
            index=["Actual: healthy", "Actual: CKD"],
            columns=["Predicted healthy", "Predicted CKD"]),
            width="stretch")

        if hist:
            st.line_chart(pd.DataFrame(hist).set_index("round")[["test_acc"]],
                          y_label="Validation accuracy (%)")
            st.warning("Weight averaging never recovers the centralised model: "
                       "each hospital solves a different least-squares problem and "
                       "the mean of the solutions is not the solution of the mean.")
        else:
            kept = getattr(model, "kept", range(n_nodes))
            info = getattr(model, "screen_info", {})
            withheld = [HOSPITALS[i] for i in info.get("withheld", [])]
            dropped = [HOSPITALS[i] for i in range(n_nodes)
                       if i not in kept and HOSPITALS[i] not in withheld]
            if info.get("screened"):
                st.info("Masked: the server saw only sums over groups of hospitals, "
                        f"{info['revealed']} sums in all, none of which isolates a "
                        "hospital that stayed in.")
            if withheld:
                st.warning(f"{', '.join(withheld)} left out unblamed: it shared a "
                           "group with the excluded hospital, so summing it in would "
                           "have revealed its upload.")
            if info and not info["screened"]:
                st.warning("Masked screening needs at least 4 hospitals: with fewer, "
                           "one of the two groups would be a single hospital and its "
                           "\"group sum\" would be its own upload. The uploads were "
                           "summed under masks without screening.")
            elif dropped:
                st.error(f"Screening excluded {', '.join(dropped)}: the model the other "
                         "hospitals trained says its labels are systematically "
                         "backwards. The rest were summed exactly.")
            elif attack and screen:
                st.warning(f"Screening could not overrule {HOSPITALS[0]}: with fewer "
                           "than three hospitals, or when it holds nearly all of one "
                           "class, nobody holds enough evidence to outvote it, so its "
                           "flipped labels went into the sum.")
            elif attack:
                st.warning("The flipped labels went straight into the sum -- exact "
                           "aggregation inherits the attack exactly. Turn screening on.")
            else:
                st.success("Each node uploaded only two summed matrices (H'H and H'T). "
                           "Summing them reconstructs the centralised model **exactly** "
                           "-- federation costs zero accuracy here, at any node count."
                           + (" Screening ran and excluded nobody." if screen else ""))
        st.session_state["model"] = model
        st.session_state["model_desc"] = (
            f"{method.split(' (')[0].lower()}, {n_nodes} hospitals, {skew.lower()}"
            + (f", {HOSPITALS[0]} poisoned" if attack else "")
            + f" -- {r['accuracy']:.2f}% validation accuracy")
        st.session_state["model_bad"] = r["accuracy"] < 90

# ------------------------------------------------------------------ privacy
with tab2:
    st.markdown("The paper claims *95% privacy improvement* and *+15% encryption "
                "overhead* without defining or measuring either. Here both are "
                "measured.")
    c1, c2 = st.columns(2)
    with c1:
        scheme = st.radio("Protect the uploads with",
                          ["Nothing (plaintext)",
                           "Pairwise additive masking (SecAgg)",
                           "Paillier homomorphic encryption"])
        key_bits = (st.select_slider("Paillier key size", [1024, 2048], 1024)
                    if scheme.startswith("Paillier") else None)
        run = st.button("Aggregate and attack", type="primary")

    if run:
        model, _ = federated_deep_elm_exact(parts, Xtr, ytr, seed=42)
        # Each hospital's real final-round upload, B_k = H'T (32 x 2).
        vecs = [Bk for _, Bk in model.uploads[-1]]
        truth = sum(vecs)

        if scheme.startswith("Nothing"):
            t0 = time.perf_counter()
            agg = sum(vecs)
            secs, note = time.perf_counter() - t0, "server sees every raw update"
        elif scheme.startswith("Pairwise"):
            agg, secs = secure_aggregate_masked(vecs, seed=0)
            note = "masks cancel in the sum; the server sees only the total"
        else:
            with st.spinner(f"Generating a {key_bits}-bit Paillier keypair..."):
                agg, timings, sizes = paillier_aggregate(vecs, key_size=key_bits)
            secs = timings["total"]
            note = (f"server adds ciphertexts without ever decrypting them; "
                    f"{sizes['inflation']:.0f}x bandwidth")

        err = float(np.abs(agg - truth).max())
        auc = membership_inference_auc(model, Xtr, ytr, Xte, yte)
        c2.metric("Aggregation time", f"{secs * 1000:.1f} ms")
        c2.metric("Reconstruction error vs plaintext sum", f"{err:.2e}",
                  "cryptography is lossless" if err < 1e-5 else "")
        c2.metric("Membership-inference AUC", f"{auc:.3f}",
                  f"advantage {attack_advantage(auc):+.3f}")
        st.info(f"Encrypted: each hospital's final-round upload B_k = H'T "
                f"({vecs[0].size} values per hospital). {note}")
        st.caption("AUC 0.5 means the attacker cannot tell training patients from "
                   "unseen ones. It is already ~0.5 before any encryption is added, "
                   "so the paper's '45% to under 5%' has no measurable baseline to "
                   "improve on. Encryption protects the *server* from seeing updates; "
                   "it does not change what the final model leaks.")

# -------------------------------------------------------- patient screening
with tab3:
    st.markdown("Bedside screening with the global model. Values default to the "
                "median of the training cohort.")
    model = st.session_state.get("model")
    if model is None:
        model = central_model(Xtr, ytr)
        st.caption("Model: centralised Deep ELM (no federated run yet).")
    elif st.session_state["model_bad"]:
        st.error(f"Model from the last federated run: {st.session_state['model_desc']}. "
                 "Predictions here are unreliable -- retrain with exact aggregation "
                 "and screening on.")
    else:
        st.caption(f"Model from the last federated run: {st.session_state['model_desc']}.")

    defaults = RAW_TR.median(numeric_only=True)
    vals, cols = {}, st.columns(4)
    for i, c in enumerate(NUMERIC):
        vals[c] = cols[i % 4].number_input(c, value=float(defaults[c]), format="%.3f")
    for j, c in enumerate(CATEGORICAL):
        flag = cols[(len(NUMERIC) + j) % 4].checkbox(
            f"{c} = {POSITIVE_LEVEL[c]}", value=False)
        vals[c] = POSITIVE_LEVEL[c] if flag else NEG[c]

    if st.button("Screen patient", type="primary"):
        row = pd.DataFrame([vals])[RAW_TR.columns]
        _, x, _ = preprocess_federated(RAW_TR, row, parts)
        p = model.predict_proba(x)[0] if hasattr(model, "predict_proba") else None
        pred = int(model.predict(x)[0])
        st.metric("Prediction", "CKD" if pred else "Healthy")
        if p is not None:
            st.progress(float(np.clip(p[1], 0, 1)),
                        text=f"model score for CKD: {p[1]:.3f}")
        st.caption("Screening aid only -- 400 training records is far too small a "
                   "cohort for clinical deployment. See the Future Work slide.")
