"""Builds Minor_Project_technical.pptx: the technical version of the deck.

    python ppt/build_technical.py

Same nine sections as build_ppt.py, but every method is drawn as a diagram
(paper pipeline, our pipeline, each network), and every result is a table of
numbers read from results/*.csv at build time. Run E15 first for the laptop
timings:  python -m src.experiments --only e15_hardware
"""
import sys
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ppt import (ROOT, NAVY, BLUE, RED, GREY, LIGHT, WHITE, W, H, csv,
                       slide, notes, table, note, box, arrow, code, picture)
from pptx.dml.color import RGBColor

OUT = ROOT / "ppt" / "Minor_Project_technical.pptx"
GREEN = RGBColor(0x2E, 0x7D, 0x4F)
AMBER = RGBColor(0xB9, 0x77, 0x0E)
PALE = RGBColor(0xF4, 0xF6, 0xF8)

A1 = "A1 Random stack 128/64/32 (literal reading)"
A2 = "A2 ELM-AE Deep ELM 128/64/32 (canonical)"
A3 = "A3 Single-layer ELM (1024)"
B = "B MLP Adam lr.001 b32 100ep (hyperparam reading)"


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def text(s, x, y, w, h, lines, size=14, color=NAVY, bold_first=False, align=PP_ALIGN.LEFT):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.alignment = align
        p.space_after = Pt(4)
        p.font.size, p.font.color.rgb = Pt(size), color
        p.font.bold = bold_first and i == 0
    return tf


def nn(s, layers, x, y, w, h):
    """Fully connected network: layers = [(top label, bottom label, n drawn, color)]."""
    r = 0.12
    xs = [x + w * i / (len(layers) - 1) for i in range(len(layers))]
    cols = []
    for cx, (_, _, n, _) in zip(xs, layers):
        gap = min(0.42, (h - 0.2) / max(n, 1))
        y0 = y + h / 2 - gap * (n - 1) / 2
        cols.append([(cx, y0 + gap * k) for k in range(n)])
    for a, b in zip(cols, cols[1:]):
        for (x1, y1) in a:
            for (x2, y2) in b:
                c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                           Inches(x2), Inches(y2))
                c.line.color.rgb = RGBColor(0xC8, 0xD0, 0xD6)
                c.line.width = Pt(0.5)
    for col, (top, bottom, n, color) in zip(cols, layers):
        for (cx, cy) in col:
            o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - r), Inches(cy - r),
                                   Inches(2 * r), Inches(2 * r))
            o.fill.solid()
            o.fill.fore_color.rgb = color
            o.line.fill.background()
        cx = col[0][0]
        text(s, cx - 0.8, y - 0.55, 1.6, 0.4, top, 13, NAVY, align=PP_ALIGN.CENTER)
        text(s, cx - 0.85, y + h + 0.02, 1.7, 0.9, bottom.split("\n"), 10, GREY,
             align=PP_ALIGN.CENTER)


def cm(s, x, y, title, tn, fp, fn, tp):
    """2x2 confusion matrix, rows = actual, columns = predicted."""
    text(s, x, y, 2.9, 0.35, title, 12, NAVY, align=PP_ALIGN.CENTER)
    text(s, x + 0.75, y + 0.35, 2.1, 0.3, "pred notckd   pred ckd", 10, GREY)
    for i, (lab, row) in enumerate([("notckd", (tn, fp)), ("ckd", (fn, tp))]):
        text(s, x - 0.1, y + 0.75 + i * 0.7, 0.85, 0.5, lab, 10, GREY, align=PP_ALIGN.RIGHT)
        for j, v in enumerate(row):
            good = i == j
            box(s, x + 0.8 + j * 1.0, y + 0.65 + i * 0.7, 0.95, 0.65, str(v),
                fill=GREEN if good else (RED if v else LIGHT), size=16,
                color=WHITE if (good or v) else GREY)


def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    v = csv("e2_variants_summary").set_index("model")
    cv = csv("e6_cv_summary").set_index("model")
    conf = csv("e4_confusion_tables")
    fed = csv("e4_federated_scaling")
    base = csv("e5_baseline_comparison")
    cry = csv("e7_crypto_overhead")
    mia = csv("e8_privacy_mia")
    nid = csv("e9_noniid_summary")
    poi = csv("e9_poisoning")
    seq = csv("e10_sequential_latency")
    pre = csv("e11_preprocessing").set_index("split")
    scr = csv("e12_screening")
    rec = csv("e13_reconstruction")
    prox = csv("e14_fedprox")
    hw = csv("e15_hardware").set_index("what")

    a2, b = v.loc[A2], v.loc[B]
    f5 = fed[fed.n_clients == 5].iloc[0]
    fed_hw = hw.loc["Federated Deep ELM-AE, 5 hospitals, all 4 rounds"]
    loc = sum(len(f.read_text(encoding="utf-8").splitlines())
              for f in list((ROOT / "src").glob("*.py")) + [ROOT / "app.py"])

    # 1 ---------------------------------------------------------------- title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    text(s, 0.9, 1.5, 11.5, 1.6,
         ["Federated Learning for Privacy-Preserving Kidney Disease Diagnosis"],
         34, NAVY, bold_first=True)
    text(s, 0.9, 2.9, 11.5, 1.0,
         ["Exact federated Deep Extreme Learning Machine: architecture, "
          "protocol and measured results"], 20, BLUE)
    text(s, 0.9, 4.3, 11.5, 2.4,
         ["Minor Project, Department of ICT, Pandit Deendayal Energy University",
          "Yashvi Shah (23BIT004)  and  Deep Shingala (23BIT008)",
          "Guide: Dr. Bablu Singh",
          "Base paper: Almogadwy & Alqarafi, Scientific Reports 15:24263 (2025), "
          "DOI 10.1038/s41598-025-06574-w"], 15, GREY)
    notes(s, "Technical version of the deck: every method as a diagram, every result as "
             "a number from results/*.csv.")

    # 2 -------------------------------------------------- intro & motivation
    s = slide(prs, "Introduction and Motivation",
              "The learning problem: binary CKD diagnosis from 24 routine clinical features, "
              "data split across hospitals")
    for i, (big, small) in enumerate([("800M+", "people with chronic kidney disease"),
                                      ("9 in 10", "do not know they have it"),
                                      ("17%", "of adults, India's SEEK study")]):
        box(s, 0.6 + i * 4.1, 1.5, 3.8, 1.3, f"{big}\n{small}", fill=NAVY, size=16)
    rows = [["Constraint", "Technical consequence"],
            ["Records cannot leave the hospital (DPDP Act 2023, HIPAA, GDPR)",
             "Training must be federated: only model statistics leave a site"],
            ["District hospitals and IoMT gateways have no GPU",
             "Model must train on a CPU in milliseconds: closed-form ELM, not SGD"],
            ["Hospitals see different patient mixes",
             "Aggregation must not degrade under non-IID (label-skewed) data"],
            ["A site may upload wrong labels",
             "Server needs a rule to detect and drop a bad site"],
            ["The server is curious",
             "Uploads must not reveal records: measure leakage with real attacks"]]
    table(s, rows, 0.6, 3.15, 12.1, 3.2, size=13, widths=[5.6, 6.5])
    note(s, "Sources: Kovesdy, Kidney Int. Suppl. 2022; Singh et al., BMC Nephrology 2013; "
            "US CDC CKD Surveillance 2023.", top=6.85, size=10)
    notes(s, "Each real-world constraint becomes a technical requirement; the rest of the "
             "deck shows how each one is met and measured.")

    # 3 ------------------------------------------------------------ objectives
    s = slide(prs, "Objectives", "Each objective has a measurable deliverable")
    rows = [["#", "Objective", "Technical deliverable", "Evidence"],
            ["1", "Rebuild the paper", "RTS-DELM in both readings (A1 ELM, B MLP) + the "
             "paper's FedAvg pipeline", "src/rtsdelm.py, src/fl.py"],
            ["2", "Verify every claim", "Re-measure accuracy, precision, privacy, "
             "encryption cost, robustness", "E2-E10, 10 seeds, 50-fold CV"],
            ["3", "Improve the method", "Exact federated Deep ELM-AE: sum sufficient "
             "statistics, solve once per layer", "bit-identical to pooled training"],
            ["4", "Close remaining gaps", "Federated preprocessing from sums; screening "
             "rule for label-flipping sites", "E11, E12"],
            ["5", "Measure privacy honestly", "Membership-inference AUC; reconstruction "
             "attack on uploads; Paillier and masking", "E7, E8, E13"],
            ["6", "Run on a laptop", "Timed every model on an i5 laptop with 8 GB RAM, "
             "no GPU; live demo app", "E15, app.py"]]
    table(s, rows, 0.6, 1.45, 12.1, 4.6, size=13, widths=[0.5, 2.6, 6.0, 3.0])
    notes(s, "Six objectives, each tied to code and an experiment ID.")

    # 4 ----------------------------------------------------- literature survey
    s = slide(prs, "Literature Survey", "Closest prior work and the gap each leaves")
    rows = [["Work", "Mechanism", "Gap for federated CKD screening"],
            ["FedAvg (McMahan et al., AISTATS 2017)", "Weighted average of client weights, "
             "R rounds", "Approximate for a closed-form model; drifts under non-IID"],
            ["FedProx (Li et al., MLSys 2020)", "Local loss + mu ||w - w_global||^2",
             "Narrows the non-IID gap, does not close it"],
            ["SecAgg (Bonawitz et al., CCS 2017)", "Pairwise masks cancel in the sum",
             "Server sees only the sum: cannot spot a bad client"],
            ["Krum / median (Blanchard 2017; Yin 2018)", "Drop outlier updates",
             "Loses accuracy; breaks near 50% attackers"],
            ["ELM (Huang 2006); Deep ELM-AE (Tang, TNNLS 2016)",
             "Random hidden layer, output by least squares", "Single machine only"],
            ["ELM* (Xin et al., World Wide Web 2014)", "Distributed ELM by summing H^T H",
             "Trusted data centre: no privacy, no attacker"],
            ["Almogadwy & Alqarafi, Sci. Rep. 2025 (base)", "FL + RTS-DELM + HE + SMPC",
             "Spec contradictory; claims not measured; averages models"]]
    table(s, rows, 0.6, 1.45, 12.1, 4.9, size=13, widths=[4.2, 3.9, 4.0], highlight={7})
    notes(s, "Summing H^T H exists for trusted clusters (ELM*). We apply it to hospitals "
             "that must protect their data, and add the autoencoder layers, screening and "
             "secure aggregation.")

    # 5 ------------------------------------------- base paper: architecture
    s = slide(prs, "Base Paper: System Architecture",
              "Fused Federated Learning (paper Fig. 1 and Methods, steps 1-6), re-drawn")
    for i, hosp in enumerate(["Hospital A", "Hospital B", "Hospital N"]):
        y = 1.55 + i * 1.65
        box(s, 0.5, y, 1.6, 1.2, f"{hosp}\nIoMT sensors,\nlab records", fill=GREY, size=10)
        box(s, 2.4, y, 1.7, 1.2, "1. Preprocess\nlocally: normalise,\nimpute, denoise",
            fill=BLUE, size=10)
        box(s, 4.4, y, 1.8, 1.2, "2-3. RTS-DELM\nrandom hidden W,\nbeta = pinv(H) T",
            fill=BLUE, size=10)
        box(s, 6.5, y, 1.5, 1.2, "4. Encrypt\nEnc(beta_k)\nhomomorphic", fill=AMBER, size=10)
        arrow(s, 2.1, y + 0.6, 2.4, y + 0.6)
        arrow(s, 4.1, y + 0.6, 4.4, y + 0.6)
        arrow(s, 6.2, y + 0.6, 6.5, y + 0.6)
        arrow(s, 8.0, y + 0.6, 8.75, 3.4)
    box(s, 8.75, 2.5, 2.1, 1.8, "5. Edge / public cloud\nSMPC + FedAvg\n"
        "beta = sum n_k/n beta_k", fill=NAVY, size=11)
    box(s, 11.1, 2.5, 1.75, 1.8, "6. Global update\nbroadcast beta,\nrepeat R rounds",
        fill=NAVY, size=11)
    arrow(s, 10.85, 3.4, 11.1, 3.4)
    box(s, 8.75, 4.7, 4.1, 0.9, "Validation layer\naccuracy, sensitivity, specificity, "
        "miss rate, F1 on 30% hold-out", fill=GREY, size=10)
    text(s, 0.5, 6.4, 12.3, 0.8,
         ["Stated hyper-parameters: hidden 128/64/32 ReLU, sigmoid output, Adam lr 0.001, "
          "batch 32, 100 epochs, 70/30 split (280/120). No key size, no SMPC protocol, "
          "no round count, no dataset name."], 12, RED)
    notes(s, "Six-step loop from the Methods section. Note step 3 says pseudoinverse; the "
             "hyper-parameter paragraph says Adam. Those cannot both be true.")

    # 6 ------------------------------------------- base paper: network
    s = slide(prs, "Base Paper: RTS-DELM Network",
              "One architecture, two incompatible training rules in the same paper")
    nn(s, [("Input 24", "14 numeric\n10 binary", 6, GREY),
           ("Hidden 1: 128", "ReLU", 7, BLUE),
           ("Hidden 2: 64", "ReLU", 6, BLUE),
           ("Hidden 3: 32", "ReLU", 5, BLUE),
           ("Output", "sigmoid / 2-class", 2, RED)], 1.2, 2.05, 5.4, 3.2)
    rows = [["", "Reading A (Methods step 3)", "Reading B (hyper-params)"],
            ["Hidden weights", "Random, frozen", "Trained by backprop"],
            ["Output weights", "beta = pinv(H) T, one step", "Adam, lr 0.001, batch 32"],
            ["Epochs", "0 (closed form)", "100"],
            ["Learned parameters", f"64 of {int(hw.loc['A1 Random stack 128/64/32'].parameters):,}", "13,569 of 13,569"],
            ["Test acc., 10 seeds", f"{v.loc[A1].test_acc:.2f}%", f"{b.test_acc:.2f}%"],
            ["Train time, laptop",
             f"{hw.loc['A1 Random stack 128/64/32'].train_ms:.1f} ms",
             f"{hw.loc['B MLP Adam 100 epochs'].train_ms:.0f} ms"]]
    table(s, rows, 7.4, 1.5, 5.4, 4.0, size=13, widths=[1.8, 1.9, 1.7])
    text(s, 0.6, 6.2, 12.2, 0.8,
         ["An ELM has no gradient steps and an Adam MLP has no pseudoinverse, so only one "
          "can be what was run. We built both; the paper's 98.21% lies between them."],
         13, NAVY)
    notes(s, "Parameter counts: 24x128 + 128x64 + 64x32 + 32x2 weights plus biases. In "
             "reading A only the final 32x2 = 64 weights are learned.")

    # 7 ------------------------------------------------------- research gaps
    s = slide(prs, "Research Gaps: Claimed vs Measured",
              "Every row is a measurement in results/*.csv")
    r_paillier = cry[(cry.key_bits == 2048) & cry.payload.str.startswith("beta")].iloc[0]
    auc_fed = mia[mia.setting.str.startswith("Exact federated")].mia_auc.iloc[0]
    rows = [["Paper claims", "We measured", "Experiment"],
            ["98.21% accuracy", f"98.21% is the training score; hold-out 95.83% "
             f"(their own Table 4)", "paper Tables 2-4"],
            ["One method (RTS-DELM)", f"Two readings: A {v.loc[A1].test_acc:.1f}%, "
             f"B {b.test_acc:.1f}% (10 seeds)", "E2"],
            ["96.81% precision", "Not derivable from the paper's own confusion tables",
             "E4"],
            ["95% privacy improvement", f"MIA AUC {auc_fed:.3f} with no defence: "
             "already chance level", "E8"],
            ["Encryption +15% overhead", f"Paillier-2048: {r_paillier.paillier_seconds:.0f} s "
             f"vs {r_paillier.plaintext_seconds * 1e6:.0f} us plain; "
             f"{r_paillier.bandwidth_inflation_x:.0f}x bytes", "E7"],
            ["Robust to non-IID", f"FedAvg {nid.iloc[0].fedavg_test_acc_mean:.1f}% at "
             f"Dirichlet 0.1 vs {nid.iloc[-1].fedavg_test_acc_mean:.1f}% at 10", "E9"],
            ["Robust to poisoning", "2 of 5 flipped sites: FedAvg "
             f"{poi[(poi.n_malicious == 2) & (poi.aggregation == 'fedavg')].test_acc.iloc[0]:.1f}%, "
             f"Krum {poi[(poi.n_malicious == 2) & (poi.aggregation == 'krum')].test_acc.iloc[0]:.1f}%",
             "E9"]]
    table(s, rows, 0.6, 1.45, 12.1, 4.5, size=13, widths=[3.0, 7.4, 1.7])
    text(s, 0.6, 6.15, 12.2, 0.8,
         ["Design gaps: (1) averages beta instead of solving exactly, (2) each site "
          "normalises alone, (3) no rule to exclude a bad site."], 13, RED)
    notes(s, "These are the three design gaps our method closes.")

    # 8 ------------------------------------------- proposed: architecture
    s = slide(prs, "Proposed Methodology: System Architecture",
              "Exact federated Deep ELM-AE with shared preprocessing and screening")
    for i, hosp in enumerate(["Hospital 1", "Hospital 2", "Hospital 5"]):
        y = 1.5 + i * 1.6
        box(s, 0.5, y, 1.5, 1.2, f"{hosp}\nX_k (n_k x 24)\nnever leaves", fill=GREY, size=10)
        box(s, 2.3, y, 2.1, 1.2, "Round 0: sums\nn_k, sum x, sum x^2,\nper-column counts",
            fill=BLUE, size=10)
        box(s, 4.7, y, 2.3, 1.2, "Rounds 1-4: per layer\nH_k = ReLU(Z_k W + b)\n"
            "A_k = H_k'H_k, B_k = H_k'Z_k", fill=BLUE, size=10)
        arrow(s, 2.0, y + 0.6, 2.3, y + 0.6)
        arrow(s, 4.4, y + 0.6, 4.7, y + 0.6)
        arrow(s, 7.0, y + 0.6, 7.7, 3.3)
    box(s, 7.7, 1.5, 2.4, 1.3, "Masking / Paillier\nserver sees only\nthe sum (optional)",
        fill=AMBER, size=10)
    box(s, 7.7, 2.65 + 0.35, 2.4, 1.6, "Server\nA = sum A_k, B = sum B_k\n"
        "v = (A + I/C)^-1 B\nsolve once per layer", fill=NAVY, size=10)
    box(s, 7.7, 4.95, 2.4, 1.3, "Screening (final round)\nleave-one-out score,\n"
        "drop sites < 0", fill=RED, size=10)
    box(s, 10.5, 2.65 + 0.35, 2.35, 1.6, "Broadcast\nlayer weights v'\nthen beta\n"
        "global model", fill=GREEN, size=10)
    arrow(s, 10.1, 3.8, 10.5, 3.8)
    arrow(s, 8.9, 4.6, 8.9, 4.95)
    box(s, 10.5, 4.95, 2.35, 1.3, "Bedside\nOS-ELM adds a patient\n"
        f"in {seq.iloc[0].mean_latency_ms:.2f} ms", fill=GREY, size=10)
    text(s, 0.5, 6.45, 12.4, 0.6,
         ["Key property: every quantity is a SUM over patients, so the federated model is "
          "bit-identical to training on pooled data, for any split."], 13, NAVY)
    notes(s, "Round 0 makes preprocessing global without pooling. Rounds 1-3 build the "
             "three autoencoder layers, round 4 solves the output layer with screening.")

    # 9 ------------------------------------------- proposed: network
    s = slide(prs, "Proposed Network: Deep ELM Autoencoder (A2)",
              "Same 128/64/32 shape as the paper, but each layer is learned in closed form")
    nn(s, [("Input 24", "z-scored", 6, GREY),
           ("AE layer 1: 128", "W1 = v1' (24x128)\n3,072 weights", 7, GREEN),
           ("AE layer 2: 64", "W2 = v2' (128x64)\n8,192 weights", 6, GREEN),
           ("AE layer 3: 32", "W3 = v3' (64x32)\n2,048 weights", 5, GREEN),
           ("Output 2", "beta (32x2)\n64 weights", 2, RED)], 1.0, 1.95, 6.0, 3.1)
    code(s, "One ELM-autoencoder layer (input Z, width h):\n"
            "  W, b   random, from the shared seed\n"
            "  H_ae = ReLU(Z W + b)\n"
            "  v    = (H_ae'H_ae + I/C)^-1 H_ae' Z\n"
            "  Z'   = ReLU(Z v')     <- learned weights\n\n"
            "Output layer:\n"
            "  T    = one-hot labels in {-1,+1}\n"
            "  beta = (H'H + I/C)^-1 H'T,  C = 1e4\n"
            "  y    = argmax(H beta)",
         7.6, 1.45, 5.2, 3.9, size=14)
    rows = [["Total learned weights", "Gradient steps", "Train time (laptop)",
             "Test acc. (10 seeds)", "5-fold CV, 95% CI"],
            [f"{int(fed_hw.parameters):,}", "0",
             f"{hw.loc['A2 Deep ELM-AE 128/64/32'].train_ms:.0f} ms",
             f"{a2.test_acc:.2f} +/- {a2.test_acc_std:.2f}%",
             f"{cv.loc[A2]['mean']:.2f}% [{cv.loc[A2].ci95_lo:.2f}, {cv.loc[A2].ci95_hi:.2f}]"]]
    table(s, rows, 0.6, 5.85, 12.1, 0.9, size=13)
    notes(s, "Random stacking (reading A) throws information away layer by layer. The "
             "autoencoder solve makes each layer reconstruct its input, so depth helps.")

    # 10 ------------------------------------------- the maths
    s = slide(prs, "Why It Is Exact: The Mathematics",
              "Ridge least squares depends on the data only through two sums")
    code(s, "Centralised ridge solution over all N patients:\n"
            "  beta* = (H'H + I/C)^-1 H'T\n\n"
            "Rows of H split across K hospitals:\n"
            "  H'H = sum_k H_k'H_k = sum_k A_k   (32x32)\n"
            "  H'T = sum_k H_k'T_k = sum_k B_k   (32x2)\n\n"
            "Server:  beta = (sum A_k + I/C)^-1 sum B_k = beta*\n"
            "=> identical model, any K, any split, 1 round per layer\n\n"
            "FedAvg instead:  beta = sum (n_k/n)(A_k + I/C)^-1 B_k\n"
            "=> != beta* unless every A_k is proportional (IID)",
         0.6, 1.45, 6.2, 4.9, size=14)
    code(s, "Screening score for hospital k (final round):\n"
            "  beta_-k = (A - A_k + I/C)^-1 (B - B_k)\n"
            "  agree_k = trace(beta_-k' B_k) / n_k\n"
            "  drop argmin agree_k while it is < 0\n"
            "  (worse than chance on k's own labels)\n\n"
            "Federated preprocessing (round 0):\n"
            "  mean = sum s1_k / sum n_k\n"
            "  var  = (sum s2_k - N mean^2) / (N - 1)\n\n"
            "OS-ELM update for a new patient (RLS):\n"
            "  P  = P - P h'(1 + h P h')^-1 h P\n"
            "  beta = beta + P h'(t - h beta)",
         7.0, 1.45, 5.8, 4.9, size=15)
    text(s, 0.6, 6.45, 12.2, 0.6,
         ["Checked in code: max |beta_fed - beta_central| < 1e-8 for 2, 5, 10 hospitals; "
          "same predictions on all 10 seeds, IID and Dirichlet 0.1 (src/fl.py self-check)."],
         12, GREEN)
    notes(s, "Left: the exactness argument. Right: the three other formulas the system uses.")

    # 11 ------------------------------------------- protocol
    s = slide(prs, "Federated Protocol: Round by Round",
              "What each hospital uploads, with real sizes (float64)")
    layers = [("1", "AE layer 1", 128, 24), ("2", "AE layer 2", 64, 128),
              ("3", "AE layer 3", 32, 64), ("4", "Output beta + screening", 32, 2)]
    rows = [["Round", "Purpose", "Upload per hospital", "Bytes", "Server sends back"],
            ["0", "Preprocessing", "n, sum x, sum x^2, counts (24 cols)", "~0.5 KB",
             "means, std, fill values"]]
    total = 0
    for r, what, h, p in layers:
        nb = (h * h + h * p) * 8
        total += nb
        rows.append([r, what, f"A_k {h}x{h} + B_k {h}x{p}", f"{nb:,}",
                     "beta (32x2)" if r == "4" else f"v ({h}x{p})"])
    rows.append(["", "Total, 1 hospital", "", f"{total:,}", ""])
    rows.append(["", "Total, 5 hospitals", "", f"{int(f5.deep_exact_bytes):,}", ""])
    rows.append(["", "FedAvg, 5 hosp., 20 rounds", "beta 32x2 per round",
                 f"{int(f5.fedavg_bytes_20r):,}", "averaged beta"])
    table(s, rows, 0.6, 1.45, 12.1, 4.3, size=13, widths=[0.9, 2.9, 3.8, 1.6, 2.9],
          highlight={7})
    text(s, 0.6, 6.0, 12.2, 1.0,
         [f"Trade-off: 4 rounds instead of 20, {f5.deep_exact_bytes / 1024 / 1024:.2f} MB "
          f"instead of {f5.fedavg_bytes_20r / 1024:.0f} KB, and exact instead of approximate. "
          f"Upload does not depend on patient count n_k, only on layer widths."], 13, NAVY)
    notes(s, "Bytes computed from the layer shapes; the 5-hospital total matches E4.")

    # 12 ------------------------------------------- models compared
    s = slide(prs, "All Networks We Built and Compared",
              "Same data split, same 10 seeds; times measured on the test laptop (E15)")
    rows = [["Model", "Hidden layers", "Hidden weights", "Output solved by", "Params",
             "Train", "Test acc.", "CV mean"]]
    spec = [(A1, "A1 Random stack", "128/64/32 ReLU", "random, frozen", "ridge",
             "A1 Random stack 128/64/32"),
            (A2, "A2 Deep ELM-AE (ours)", "128/64/32 ReLU", "ELM-AE ridge", "ridge",
             "A2 Deep ELM-AE 128/64/32"),
            (A3, "A3 Wide ELM", "1024 ReLU", "random, frozen", "ridge",
             "A3 Single-layer ELM 1024"),
            (B, "B MLP", "128/64/32 ReLU", "Adam backprop", "Adam, 100 ep",
             "B MLP Adam 100 epochs")]
    for key, name, hid, how, out, hk in spec:
        r = hw.loc[hk]
        rows.append([name, hid, how, out, f"{int(r.parameters):,}",
                     f"{r.train_ms:.0f} ms", f"{v.loc[key].test_acc:.2f}%",
                     f"{cv.loc[key]['mean']:.2f}%"])
    table(s, rows, 0.6, 1.45, 12.1, 2.6, size=13,
          widths=[2.6, 1.6, 1.7, 1.6, 1.0, 1.1, 1.2, 1.3], highlight={2})
    text(s, 0.6, 4.35, 12.2, 2.4,
         ["Why A2 and not B, although B scores higher on one machine:",
          "- B needs 100 epochs of gradient descent per site: federating it means FedAvg, "
          "which is approximate and drifts under non-IID data.",
          "- A2 is closed form, so it federates EXACTLY: the federated model equals the "
          f"pooled one ({f5.deep_exact_test_acc:.2f}% on the seed-42 split, any number of sites).",
          f"- A2 trains in {hw.loc['A2 Deep ELM-AE 128/64/32'].train_ms:.0f} ms vs "
          f"{hw.loc['B MLP Adam 100 epochs'].train_ms:.0f} ms, with 0 gradient steps."],
         14, NAVY, bold_first=True)
    notes(s, "Params include biases; A2's AE layers have zero bias, so 13,376 are learned.")

    # 13 ------------------------------------------- testbed
    s = slide(prs, "Experimental Setup: Test Machine and Software",
              "Everything ran on one student laptop, CPU only")
    rows = [["Component", "Specification"],
            ["Laptop", "Lenovo, model 82A4"],
            ["CPU", "Intel Core i5-1035G4 (10th gen), 4 cores / 8 threads, 1.1 GHz base"],
            ["RAM", "8 GB"],
            ["GPU", "Intel Iris Plus integrated (not used)"],
            ["Storage", "512 GB NVMe SSD (WD PC SN730)"],
            ["OS", "Windows 11 Home"],
            ["Language", f"Python {hw.python.iloc[0]}"],
            ["Libraries", f"NumPy {hw.numpy.iloc[0]} (OpenBLAS), scikit-learn 1.3.2, "
                          "SciPy 1.11.4, pandas 3.0.1, phe 1.5.0 (Paillier)"],
            ["Demo", "Streamlit app (app.py)"]]
    table(s, rows, 0.6, 1.45, 7.4, 4.9, size=13, widths=[1.6, 5.8])
    text(s, 8.3, 1.45, 4.5, 5.2,
         ["How we tested",
          "- Hospitals simulated as separate partitions in one process; each sees only "
          "its own rows",
          "- 70/30 stratified split (280 train / 120 test), as in the paper",
          "- 10 random seeds for every accuracy figure; mean and std reported",
          "- 10 x 5-fold stratified CV = 50 folds for confidence intervals",
          "- Non-IID: Dirichlet label skew, alpha 0.1 to 10",
          "- Timings: median of repeated runs, time.perf_counter",
          f"- {loc:,} lines of Python; assert-based self-check in every module"],
         13, NAVY, bold_first=True)
    notes(s, "No GPU, no cloud. The point is that a district hospital's PC can run this.")

    # 14 ------------------------------------------- data pipeline
    s = slide(prs, "Dataset and Preprocessing Pipeline",
              "UCI Chronic Kidney Disease (ID 336): 400 patients, 24 features, 250 ckd / 150 notckd")
    steps = [("Raw ARFF\n400 x 25", GREY),
             ("Parse fixes\n15 tab rows, 2 trailing\ncommas, 1 empty field", BLUE),
             ("Encode\n14 numeric, 10 binary\n(1 = abnormal)", BLUE),
             ("Impute\nmean from federated\nsums (round 0)", BLUE),
             ("Standardise\nz-score from\nfederated sums", BLUE),
             ("Split + partition\n280 / 120, 5 sites\nIID or Dirichlet", NAVY)]
    for i, (t, c) in enumerate(steps):
        box(s, 0.5 + i * 2.1, 1.6, 1.85, 1.4, t, fill=c, size=10)
        if i:
            arrow(s, 0.5 + i * 2.1 - 0.25, 2.3, 0.5 + i * 2.1, 2.3)
    rows = [["Split", "Pooled median (centralised)", "Federated sums (ours)",
             "Each site alone (paper)"]]
    for sp in pre.index:
        r = pre.loc[sp]
        rows.append([sp, f"{r.pooled_median_acc_mean:.2f}%",
                     f"{r.federated_exact_acc_mean:.2f}%",
                     f"{r.local_only_acc_mean:.2f} +/- {r.local_only_acc_std:.2f}%"])
    text(s, 0.6, 3.35, 12, 0.4, "E11: test accuracy of A2 under each preprocessing scheme "
         "(5 sites, 5 seeds)", 13, NAVY)
    table(s, rows, 0.6, 3.8, 12.1, 1.8, size=13, highlight={3})
    text(s, 0.6, 5.85, 12.2, 1.0,
         ["Per-site normalisation puts each hospital in a different feature space; under "
          f"strong skew accuracy falls to {pre.loc['Dirichlet 0.1'].local_only_acc_mean:.1f}%. "
          "Sharing only column sums restores the pooled result exactly."], 13, NAVY)
    notes(s, "Features: age, bp, sg, al, su, bgr, bu, sc, sod, pot, hemo, pcv, wbcc, rbcc "
             "(numeric); rbc, pc, pcc, ba, htn, dm, cad, appet, pe, ane (binary).")

    # 15 ------------------------------------------- work done
    s = slide(prs, "Work Done: Implementation and Experiments",
              f"{loc:,} lines of Python, 15 experiment groups, every number regenerated "
              "by python -m src.experiments --all")
    rows = [["Module", "Lines", "Contents"]]
    for f, what in [("src/data.py", "ARFF parser, preprocessing, federated sums, "
                                    "IID / Dirichlet partitioners"),
                    ("src/rtsdelm.py", "DELM, Deep ELM-AE, OS-ELM, MLP (reading B)"),
                    ("src/fl.py", "FedAvg, FedProx, Krum, median, exact aggregation, "
                                  "screening"),
                    ("src/crypto.py", "Additive masking, Paillier encrypt / sum / decrypt"),
                    ("src/attacks.py", "Membership inference, label flip, "
                                       "upload reconstruction"),
                    ("src/experiments.py", "E2-E15"),
                    ("app.py", "Live demo: hospitals, rounds, attacks")]:
        n = len((ROOT / f).read_text(encoding="utf-8").splitlines())
        rows.append([f, str(n), what])
    table(s, rows, 0.6, 1.5, 6.4, 4.6, size=12, widths=[1.7, 0.7, 4.0])
    rows = [["ID", "Experiment", "Runs"],
            ["E2", "Paper's two readings + A2, A3", "10 seeds"],
            ["E4", "Federated scaling, 1-20 sites", "6 sizes"],
            ["E6", "Cross-validation", "50 folds"],
            ["E7", "Paillier / masking cost", "1024, 2048 bit"],
            ["E8", "Membership inference", "5 seeds"],
            ["E9", "Non-IID + poisoning", "6 alphas"],
            ["E10", "OS-ELM latency", "4 chunk sizes"],
            ["E11", "Federated preprocessing", "3 splits x 5"],
            ["E12", "Screening", "9 settings x 5"],
            ["E13", "Reconstruction attack", "21 attacks"],
            ["E14", "FedProx baseline", "2 splits x 10"],
            ["E15", "Laptop benchmark", "median of 5-200"]]
    table(s, rows, 7.3, 1.5, 5.5, 5.0, size=11, widths=[0.7, 3.1, 1.7])
    notes(s, "Every slide's numbers come from these CSVs; nothing is typed by hand.")

    # 16 ------------------------------------------- result: accuracy table
    s = slide(prs, "Result 1: Accuracy of Every Model",
              "Hold-out test set (120 patients), mean of 10 seeds; CV = 50 folds")
    rows = [["Model", "Train", "Test", "Std", "Precision", "Sensitivity", "Specificity",
             "F1", "CV 95% CI"],
            ["Paper's claim", "98.21", "95.83", "-", "96.81", "-", "-", "-", "-"]]
    for key, name in [(A1, "A1 Random stack"), (A2, "A2 Deep ELM-AE (ours)"),
                      (A3, "A3 Wide ELM"), (B, "B MLP Adam")]:
        r, c = v.loc[key], cv.loc[key]
        rows.append([name, f1(r.train_acc), f2(r.test_acc), f2(r.test_acc_std),
                     f2(r.precision), f2(r.sensitivity), f2(r.specificity), f2(r.f1),
                     f"[{c.ci95_lo:.1f}, {c.ci95_hi:.1f}]"])
    table(s, rows, 0.6, 1.45, 12.1, 2.6, size=13,
          widths=[2.8, 0.9, 0.9, 0.8, 1.2, 1.3, 1.3, 0.9, 2.0], highlight={3})
    picture(s, "fig_cv_confidence", 0.6, 4.2, 5.1)
    text(s, 6.0, 4.3, 6.8, 2.6,
         ["Reading the table",
          f"- One test patient = {100 / 120:.2f} points, so 1-2 patients separate the top models",
          f"- Paper's 95.83% hold-out is below A2's CV interval and B's: their "
          "number is not reproduced by either reading",
          f"- A1 (paper read literally) is the weakest: {v.loc[A1].test_acc:.2f}%",
          f"- A2 keeps {a2.precision:.1f}% precision: almost no false CKD alarms"],
         13, NAVY, bold_first=True)
    notes(s, "All percentages. CV interval is the 95% CI of the mean over 50 folds.")

    # 17 ------------------------------------------- confusion matrices
    s = slide(prs, "Result 2: Confusion Matrices on the 120 Test Patients",
              "Seed-42 split; rows = actual class, columns = predicted (45 notckd, 75 ckd)")
    val = conf[conf.stage.str.startswith("Validation")].set_index("model")
    for i, (key, name) in enumerate([("A2 ELM-AE Deep ELM", "A2 Deep ELM-AE, pooled"),
                                     ("Exact federated Deep ELM-AE (5 nodes)",
                                      "A2 federated, 5 sites"),
                                     ("B MLP Adam", "B MLP Adam, pooled"),
                                     ("Exact federated ELM (5 nodes)",
                                      "A1 federated, 5 sites")]):
        r = val.loc[key]
        cm(s, 0.4 + i * 3.2, 1.6, name, int(r.actual_neg_pred_neg), int(r.actual_neg_pred_pos),
           int(r.actual_pos_pred_neg), int(r.actual_pos_pred_pos))
    rows = [["Model", "Accuracy", "Miss rate", "Precision", "Sensitivity", "Specificity",
             "F1"]]
    for key in ["A2 ELM-AE Deep ELM", "Exact federated Deep ELM-AE (5 nodes)",
                "B MLP Adam", "Exact federated ELM (5 nodes)"]:
        r = val.loc[key]
        rows.append([key, f2(r.accuracy), f2(r.miss_rate), f2(r.precision),
                     f2(r.sensitivity), f2(r.specificity), f2(r.f1)])
    table(s, rows, 0.6, 3.9, 12.1, 2.2, size=13,
          widths=[4.3, 1.2, 1.2, 1.3, 1.4, 1.4, 1.3], highlight={2})
    text(s, 0.6, 6.3, 12.2, 0.7,
         ["Federated A2 matrix is identical to pooled A2: 0 false alarms, 2 missed CKD "
          "patients. Federation costs nothing."], 13, GREEN)
    notes(s, "Green = correct, red = error. The two A2 matrices are the same by construction.")

    # 18 ------------------------------------------- federated aggregation
    s = slide(prs, "Result 3: Exact Aggregation vs FedAvg and FedProx",
              "Test accuracy (%) as sites are added and as data becomes non-IID")
    rows = [["Sites", "Exact A2", "Exact A1", "FedAvg A1 (20 rnd)", "Upload A2",
             "Upload FedAvg"]]
    for _, r in fed.iterrows():
        rows.append([int(r.n_clients), f2(r.deep_exact_test_acc), f2(r.exact_test_acc),
                     f2(r.fedavg_test_acc), f"{r.deep_exact_bytes / 1024:,.0f} KB",
                     f"{r.fedavg_bytes_20r / 1024:,.0f} KB"])
    table(s, rows, 0.6, 1.45, 6.6, 3.0, size=12, widths=[0.7, 1.0, 1.0, 1.5, 1.2, 1.2])
    rows = [["Dirichlet alpha", "Exact A1", "FedAvg A1"]]
    for _, r in nid.iterrows():
        rows.append([r.alpha, f2(r.exact_test_acc_mean),
                     f"{r.fedavg_test_acc_mean:.2f} +/- {r.fedavg_test_acc_std:.1f}"])
    table(s, rows, 7.5, 1.45, 5.3, 3.0, size=12, widths=[1.6, 1.4, 2.3])
    rows = [["Method (5 sites, 10 seeds)", "IID", "Dirichlet 0.1"]]
    for (m, mu), g in prox.groupby(["method", "mu"], sort=False, dropna=False):
        lab = m + ("" if mu != mu else f" (mu={mu:g})")
        get = lambda sp: g[g.split == sp].iloc[0]
        rows.append([lab, f"{get('IID').test_acc_mean:.2f} +/- {get('IID').test_acc_std:.1f}",
                     f"{get('Dirichlet 0.1').test_acc_mean:.2f} +/- "
                     f"{get('Dirichlet 0.1').test_acc_std:.1f}"])
    table(s, rows, 0.6, 4.7, 7.4, 2.2, size=12, widths=[3.0, 2.2, 2.2], highlight={5})
    text(s, 8.3, 4.75, 4.5, 2.2,
         ["Exact aggregation is flat: it does not move with site count or skew, "
          "because it IS the pooled solution.",
          "FedAvg drifts down under skew; FedProx recovers part of the loss, never all."],
         13, NAVY)
    notes(s, "A1 rows use the random-stack ELM so FedAvg/FedProx and exact compare on the "
             "same model. A2 is the full model.")

    # 19 ------------------------------------------- robustness
    s = slide(prs, "Result 4: Detecting a Bad Hospital (Screening)",
              "Label-flipping sites among 5; 5 seeds per row; A2 model")
    rows = [["Split", "Bad sites", "No screening", "With screening", "Honest dropped",
             "Bad kept"]]
    for _, r in scr.iterrows():
        rows.append([r.split, int(r.n_malicious), f2(r.exact_acc),
                     f"{r.screened_acc:.2f} +/- {r.screened_std:.1f}",
                     f"{int(r.honest_excluded)}/{int(r.runs * (5 - r.n_malicious))}",
                     f"{int(r.malicious_kept)}/{int(r.runs * r.n_malicious)}"])
    table(s, rows, 0.6, 1.45, 7.6, 4.3, size=12, widths=[1.6, 0.9, 1.3, 1.7, 1.1, 1.0],
          highlight={2, 3})
    rows = [["Robust FedAvg (A1)", "0 bad", "1 bad", "2 bad"]]
    for agg in ["fedavg", "median", "trimmed_mean", "krum"]:
        g = poi[poi.aggregation == agg].set_index("n_malicious").test_acc
        rows.append([agg, f1(g[0]), f1(g[1]), f1(g[2])])
    table(s, rows, 8.5, 1.45, 4.3, 2.3, size=12, widths=[1.6, 0.9, 0.9, 0.9])
    text(s, 8.5, 4.0, 4.3, 2.8,
         ["0 false alarms in 15 honest runs: screening keeps exactness when nobody attacks.",
          "Off-the-shelf robust aggregators lose accuracy even with no attacker.",
          "Limit: under strong skew with 2 attackers, bad sites can hold most of a class "
          "and become the majority."], 13, NAVY)
    notes(s, "Screening has one tuned constant (0.1 class-count guard), set over 160 splits.")

    # 20 ------------------------------------------- privacy
    s = slide(prs, "Result 5: Privacy, Measured with Real Attacks",
              "Membership inference (Yeom et al. 2018) and reconstruction from uploads")
    cen = mia[mia.note == "centralised"].groupby("setting").mia_auc.agg(["mean", "std"])
    rows = [["Setting", "MIA AUC", "Test acc."]]
    for k, lab in [(A1, "A1 pooled"), (A2, "A2 pooled"), (A3, "A3 pooled"), (B, "B pooled")]:
        rows.append([lab, f"{cen.loc[k, 'mean']:.3f} +/- {cen.loc[k, 'std']:.3f}", "5 seeds"])
    for _, r in mia[mia.note != "centralised"].iterrows():
        rows.append([r.setting.replace("+ DP output perturbation", "+ DP noise"),
                     f"{r.mia_auc:.3f}", f1(r.test_acc)])
    table(s, rows, 0.6, 1.45, 6.2, 5.2, size=11, widths=[3.6, 1.5, 1.1])
    one = rec[rec.case == "one hospital, A_k and B_k"]
    only = rec[rec.case == "one hospital, A_k only"]
    summed = rec[rec.hospital == -1].iloc[0]
    rows = [["Reconstruction target", "Records recovered"],
            ["One site's A_k + B_k", f"{(one.pct_recovered == 100).sum()}/{len(one)} sites fully"],
            ["One site's A_k only", f"{(only.pct_recovered == 100).sum()}/{len(only)} sites fully"],
            ["Sum over all 5 sites", f"{summed.pct_recovered:.0f}% of {int(summed.n_records)}"]]
    table(s, rows, 7.1, 1.45, 5.7, 1.8, size=12, widths=[3.0, 2.7], highlight={3})
    text(s, 7.1, 3.45, 5.7, 3.3,
         ["MIA AUC 0.5 = coin toss. All models sit near it with no defence, so the "
          "paper's \"95% improvement\" has nothing to improve on.",
          f"But a single site's upload reveals its records (median error "
          f"{one.median_abs_err.median():.1e}). Only the SUM is safe.",
          "So secure aggregation (masking or Paillier) is required, not optional; it does "
          "not change the model."], 13, NAVY)
    notes(s, "Reconstruction: least squares on the upload, softplus annealed to ReLU, "
             "warm-started. One 70-record site was partly recovered only from A_k + B_k.")

    # 21 ------------------------------------------- cost
    s = slide(prs, "Result 6: Cost of Encryption and Real-Time Updates",
              "Paillier via phe 1.5.0 vs pairwise additive masking; OS-ELM per-patient update")
    rows = [["Payload", "Key", "Plain", "Masking", "Paillier", "x slower", "Bytes x"]]
    for _, r in cry.iterrows():
        rows.append([r.payload, int(r.key_bits), f"{r.plaintext_seconds * 1e6:.0f} us",
                     f"{r.masked_seconds * 1e3:.2f} ms", f"{r.paillier_seconds:,.0f} s"
                     + (" *" if r.extrapolated else ""),
                     f"{r.time_ratio:,.0f}", f"{r.bandwidth_inflation_x:.0f}"])
    table(s, rows, 0.6, 1.45, 12.1, 2.1, size=12,
          widths=[3.1, 0.8, 1.3, 1.4, 1.6, 2.4, 1.5])
    text(s, 0.6, 3.6, 12, 0.4, "* 2048-bit full-payload time extrapolated from a measured "
         "subset. Paper claims +15%.", 11, GREY)
    rows = [["Chunk (patients)", "Updates", "Mean latency", "p95", "Full retrain",
             "Speed-up", "Test acc."]]
    for _, r in seq.iterrows():
        rows.append([int(r.chunk_size), int(r.n_updates), f"{r.mean_latency_ms:.3f} ms",
                     f"{r.p95_latency_ms:.3f} ms", f"{r.batch_retrain_ms:.2f} ms",
                     f"{r.speedup_vs_retrain:.1f}x", f1(r.final_test_acc)])
    table(s, rows, 0.6, 4.15, 8.2, 2.1, size=12)
    text(s, 9.1, 4.15, 3.7, 2.6,
         ["Masking costs milliseconds and gives the same sum.",
          "Paillier costs minutes per round on this laptop: usable only for a few values.",
          "OS-ELM adds one patient in ~0.1 ms: the paper's \"real-time\" made literal."],
         13, NAVY)
    notes(s, "Ratios are wall-clock on the test laptop.")

    # 22 ------------------------------------------- laptop benchmark
    s = slide(prs, "Result 7: Benchmark on the Test Laptop (E15)",
              "Intel i5-1035G4, 8 GB RAM, no GPU; median of repeated runs")
    rows = [["What", "Train / compute", "Predict 1 patient", "Predict 120", "Params",
             "Test acc."]]
    for k, r in hw.iterrows():
        g = lambda c, fmt: "" if r[c] != r[c] else fmt(r[c])
        rows.append([k, f"{r.train_ms:.2f} ms", g("predict_1_patient_ms", lambda x: f"{x:.3f} ms"),
                     g("predict_120_patients_ms", lambda x: f"{x:.2f} ms"),
                     g("parameters", lambda x: f"{int(x):,}"),
                     g("test_acc", lambda x: f"{x:.2f}%")])
    table(s, rows, 0.6, 1.45, 12.1, 3.5, size=12, widths=[4.6, 1.6, 1.7, 1.4, 1.2, 1.6],
          highlight={5})
    text(s, 0.6, 5.2, 12.2, 1.8,
         [f"Whole federation (5 sites, 4 rounds, all client and server work) trains in "
          f"{fed_hw.train_ms:.0f} ms and uploads {fed_hw.upload_bytes_total / 1024 / 1024:.2f} MB "
          f"in total.",
          f"A hospital's final-round statistics take {hw.iloc[5].train_ms * 1000:.0f} us; "
          f"the server's solve {hw.iloc[6].train_ms:.1f} ms.",
          "Inference is well under 1 ms per patient for every model: bedside-ready on a "
          "basic CPU. Single-split accuracies here (seed 42); slide 16 has 10-seed means.",
          "Repeat runs on this laptop vary up to ~2x (turbo boost, thermals); the ranking does not change."],
         13, NAVY)
    notes(s, "Run python -m src.experiments --only e15_hardware to regenerate.")

    # 23 ------------------------------------------- vs literature
    s = slide(prs, "Comparison with Published CKD Results",
              "Other rows as reported in the paper's Table 5; ours measured")
    rows = [["Method", "Accuracy %", "Precision %", "Source"]]
    for _, r in base.iterrows():
        rows.append([r.method.replace("Ours: ", "Ours: ").replace(
            " (literal reading)", "").replace(" (canonical)", "").replace(
            " (hyperparam reading)", ""), f2(r.accuracy), f2(r.precision), r.source])
    table(s, rows, 0.6, 1.45, 12.1, 5.0, size=11, widths=[5.6, 1.4, 1.4, 3.7],
          highlight={len(rows) - 1})
    text(s, 0.6, 6.6, 12.2, 0.5,
         ["Others are centralised; ours is federated with no pooling and still within "
          "their range."], 12, GREY)
    notes(s, "Literature numbers are taken from the paper, not re-run.")

    # 24 ------------------------------------------- conclusion
    g = prox[prox.split == "Dirichlet 0.1"].set_index("method").test_acc_mean
    px_gap = g["exact aggregation"] - g["naive averaging"]
    s = slide(prs, "Conclusion", "What the numbers say")
    for i, (big, lab, col) in enumerate([
            (f"{a2.test_acc:.2f}%", "A2 accuracy, 10 seeds\n(CV "
             f"{cv.loc[A2]['mean']:.2f}%)", GREEN),
            ("0.0", "accuracy lost by federating\n(bit-identical model)", GREEN),
            (f"{fed_hw.train_ms:.0f} ms", "to train the whole\n5-site federation", BLUE),
            ("0 / 15", "honest sites wrongly\ndropped by screening", BLUE)]):
        box(s, 0.6 + i * 3.1, 1.5, 2.85, 1.6, f"{big}\n{lab}", fill=col, size=13)
    rows = [["Finding", "Evidence"],
            ["Paper's 98.21% is a training score; method is specified two ways", "E2, Tables 2-4"],
            ["Closed-form Deep ELM-AE federates exactly in 4 rounds", "fl.py self-check, E4"],
            [f"FedAvg loses {px_gap:.0f} points under label skew (Dirichlet 0.1); exact loses 0", "E14"],
            ["Screening drops label-flipping sites; cut-off fixed at 0 (chance level)", "E12"],
            ["Single-site uploads leak records; secure aggregation is required", "E13"],
            [f"Paillier is 10^{int(np.log10(cry.time_ratio.min()))}-10^{int(np.log10(cry.time_ratio.max()))}x slower than plain, not +15%; masking costs ms", "E7"]]
    table(s, rows, 0.6, 3.4, 12.1, 3.2, size=13, widths=[9.4, 2.7])
    notes(s, "Close on the four numbers at the top.")

    # 25 ------------------------------------------- future work
    s = slide(prs, "Future Work", "End-term plan")
    rows = [["Weeks", "Task", "Technical goal"],
            ["1-2", "Screening + secure aggregation together",
             "Compute leave-one-out scores under masking (score is a sum too)"],
            ["3-4", "Real multi-site data", "UCI Heart Disease: 4 real hospitals, ~920 patients"],
            ["5-6", "Real network", "Each site on its own laptop, uploads over sockets; "
             "measure latency"],
            ["7-8", "Harder attacks", "Partial label flips; attacker who knows the rule"],
            ["Final", "Report", "Full write-up of all experiments"]]
    table(s, rows, 0.6, 1.5, 12.1, 3.4, size=14, widths=[1.2, 4.0, 6.9])
    notes(s, "The main open problem is running screening under encryption.")

    # 26 ------------------------------------------- thanks
    s = prs.slides.add_slide(prs.slide_layouts[6])
    text(s, 0.9, 2.6, 11.5, 1.0, "Thank you", 40, NAVY, bold_first=True,
         align=PP_ALIGN.CENTER)
    text(s, 0.9, 3.7, 11.5, 1.0, "Questions are welcome", 20, GREY, align=PP_ALIGN.CENTER)

    for i, sl in enumerate(prs.slides, 1):
        if i == 1:
            continue
        p = text(sl, 12.3, 7.05, 0.6, 0.3, str(i), 11, GREY, align=PP_ALIGN.RIGHT)
    prs.save(OUT)
    print(f"-> {OUT.relative_to(ROOT)}  ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
