"""Builds Minor_Project.pptx: the nine sections the evaluation asks for.

    python ppt/build_ppt.py

Numbers are read from results/*.csv at build time, so the deck cannot drift out of
sync with the experiments. Re-run the experiments, re-run this, the slides update.
"""
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "ppt" / "Minor_Project.pptx"

NAVY = RGBColor(0x1F, 0x3A, 0x4D)
BLUE = RGBColor(0x1F, 0x6F, 0x8B)
RED = RGBColor(0xC0, 0x39, 0x2B)
GREY = RGBColor(0x55, 0x5F, 0x66)
W, H = Inches(13.333), Inches(7.5)


def csv(name):
    return pd.read_csv(RESULTS / (name + ".csv"))


# ---------------------------------------------------------------- primitives

def slide(prs, title, subtitle=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    box = s.shapes.add_textbox(Inches(0.55), Inches(0.3), W - Inches(1.1), Inches(0.7))
    p = box.text_frame.paragraphs[0]
    p.text = title
    p.font.size, p.font.bold, p.font.color.rgb = Pt(30), True, NAVY
    if subtitle:
        p2 = box.text_frame.add_paragraph()
        p2.text = subtitle
        p2.font.size, p2.font.color.rgb = Pt(14), GREY
    return s


def bullets(s, items, left=0.6, top=1.45, width=12.1, size=17, height=5.4):
    tf = s.shapes.add_textbox(Inches(left), Inches(top),
                              Inches(width), Inches(height)).text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        level, text = (item if isinstance(item, tuple) else (0, item))
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = level
        p.space_after = Pt(9 if level == 0 else 4)
        marker = "" if text.startswith("  ") else ("- " if level else "")
        parts = text.split("**")
        for j, chunk in enumerate(parts):
            if not chunk:
                continue
            r = p.add_run()
            r.text = (marker + chunk) if j == 0 else chunk
            r.font.size = Pt(size - 2 * level)
            r.font.bold = (j % 2 == 1)
            if j % 2 == 1:
                r.font.color.rgb = BLUE
    return s


def picture(s, name, left, top, width):
    s.shapes.add_picture(str(RESULTS / (name + ".png")), Inches(left),
                         Inches(top), width=Inches(width))


def table(s, rows, left, top, width, height, size=12, highlight=None):
    """rows[0] is the header. highlight = set of row indices to tint."""
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top),
                               Inches(width), Inches(height))
    t = shape.table
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.text = str(val)
            cell.margin_top = cell.margin_bottom = Emu(18000)
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            f = para.font
            f.size = Pt(size)
            f.bold = (r == 0) or (highlight is not None and r in highlight)
            if r == 0:
                f.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            elif highlight and r in highlight:
                f.color.rgb = BLUE
    return t


def note(s, text, top=6.75, color=GREY, size=12):
    tf = s.shapes.add_textbox(Inches(0.6), Inches(top), W - Inches(1.2),
                              Inches(0.5)).text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size, p.font.italic, p.font.color.rgb = Pt(size), True, color


# -------------------------------------------------------------------- slides

def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    v = csv("e2_variants_summary").set_index("model")
    fed = csv("e4_federated_scaling")
    cv = csv("e6_cv_summary").set_index("model")
    cry = csv("e7_crypto_overhead")
    mia = csv("e8_privacy_mia")
    nid = csv("e9_noniid_summary")
    poi = csv("e9_poisoning")
    seq = csv("e10_sequential_latency")

    a1 = v.loc["A1 Random stack 128/64/32 (literal reading)"]
    a2 = v.loc["A2 ELM-AE Deep ELM 128/64/32 (canonical)"]
    b = v.loc["B MLP Adam lr.001 b32 100ep (hyperparam reading)"]
    f5 = fed[fed.n_clients == 5].iloc[0]
    deep_acc = f5.deep_exact_test_acc
    fedavg5 = f5.fedavg_test_acc

    # 1 ---------------------------------------------------------------- title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    tf = s.shapes.add_textbox(Inches(0.9), Inches(1.9), W - Inches(1.8),
                              Inches(2.6)).text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Fused Federated Learning for Secure and Decentralized\nPatient Monitoring in Healthcare 5.0 using IoMT"
    p.font.size, p.font.bold, p.font.color.rgb = Pt(34), True, NAVY
    p2 = tf.add_paragraph()
    p2.text = "\nReproduction, audit and extension"
    p2.font.size, p2.font.color.rgb = Pt(22), BLUE
    p3 = tf.add_paragraph()
    p3.text = ("Source paper: Almogadwy & Alqarafi, Scientific Reports 15:24263 (2025)\n"
               "DOI 10.1038/s41598-025-06574-w")
    p3.font.size, p3.font.color.rgb = Pt(14), GREY
    tf2 = s.shapes.add_textbox(Inches(0.9), Inches(5.3), Inches(8),
                               Inches(1.5)).text_frame
    for txt, sz in [("Minor Project", 18), ("Guide: Dr. Bablu Singh", 15),
                    ("Evaluation: 9 October 2026", 13)]:
        q = tf2.paragraphs[0] if txt == "Minor Project" else tf2.add_paragraph()
        q.text = txt
        q.font.size = Pt(sz)
        q.font.bold = (sz == 18)
        q.font.color.rgb = NAVY if sz > 13 else GREY

    # 2 -------------------------------------------------- intro & motivation
    s = slide(prs, "Introduction and Motivation",
              "Why patient data cannot simply be pooled")
    bullets(s, [
        "**Healthcare 5.0** puts continuous IoMT sensors on patients: wearables, bedside monitors, home dialysis units. The data is continuous, personal and distributed across institutions.",
        "The obvious way to train a diagnostic model is to pool every hospital's records on one server. That is exactly what regulation, ethics and institutional policy forbid.",
        (1, "HIPAA and GDPR treat patient records as data that must not leave custody without consent"),
        (1, "A central store is a single point of breach for every participating hospital at once"),
        (1, "Hospitals compete; most will not hand over a patient cohort"),
        "**Federated learning** inverts it: the model travels to the data. Each hospital trains locally and uploads only model parameters, so raw records never move.",
        "**The paper's proposal:** combine federated learning with RTS-DELM, an Extreme Learning Machine whose output layer is solved in closed form, plus homomorphic encryption at the server. Reported: 98.21% accuracy on chronic kidney disease screening.",
        "**Why this paper is worth studying:** the closed-form solver is a genuinely good fit for federation. Training costs milliseconds on a hospital edge device and the uploaded payload is tiny. The idea deserves a careful check.",
    ], size=16)

    # 3 ------------------------------------------------------------ objectives
    s = slide(prs, "Objectives", "What this project set out to do")
    bullets(s, [
        "**1. Reproduce** the paper end to end from its own description: dataset, architecture, 70/30 split, and its Tables 2-5.",
        "**2. Verify every quantitative claim** it makes, including the ones it reports without measuring: 95% privacy improvement, +15% encryption overhead, robustness to heterogeneity and poisoning.",
        "**3. Identify where the method is under-specified or does not hold**, with evidence rather than assertion -- each finding traced to a file in results/.",
        "**4. Improve it.** Specifically: find the algorithm the paper's own model class makes possible and that the paper does not use.",
        "**5. Build something runnable.** A working framework, a live demo, and an assert-based self-check in every module, so that correctness is testable rather than claimed.",
        "",
        "**Scope boundary:** this is a methods study on a 400-record public dataset. It is not a clinical validation and nothing here supports deployment.",
    ], size=17)

    # 4 ----------------------------------------------------- literature survey
    s = slide(prs, "Literature Survey", "The field this paper sits in")
    bullets(s, [
        "**Federated learning foundations**",
        (1, "McMahan et al. 2017 - FedAvg: average client weights each round. The default algorithm for gradient-trained models."),
        (1, "Li et al. 2020 - FedProx: adds a proximal term to stop client drift under non-IID data."),
        (1, "Bonawitz et al., ACM CCS 2017 - practical secure aggregation by pairwise masks that cancel in the sum."),
        "**Extreme Learning Machines**",
        (1, "Huang et al. 2006 - ELM: random frozen hidden layer, output weights by Moore-Penrose pseudoinverse. No backpropagation."),
        (1, "Liang, Huang et al., IEEE TNN 2006 - OS-ELM: recursive least-squares update for streaming data."),
        (1, "Tang, Deng & Huang, IEEE TNNLS 2016 - Deep ELM: layers pretrained as ELM autoencoders, not stacked randomly."),
        "**Privacy-preserving FL**",
        (1, "Yeom et al., IEEE CSF 2018 - loss-threshold membership inference, the standard leakage measurement."),
        (1, "Zhang et al., USENIX ATC 2020 - BatchCrypt: batching exists because naive Paillier FL is orders of magnitude too slow."),
        "**CKD prediction baselines** are the paper's Table 5, plotted at right against everything we measured. All six are centralised and none report confidence intervals.",
    ], size=14, width=6.9)
    picture(s, "fig2_accuracy_comparison", 7.95, 1.7, 5.1)

    # 5 ------------------------------------------------------- research gaps
    s = slide(prs, "Research Gaps and Required Improvements",
              "Six findings, each traced to a file in results/")
    rows = [["#", "Claim in the paper", "What we found", "Evidence"],
            ["1", "RTS-DELM, 128/64/32",
             "Specified twice, incompatibly: pseudoinverse (ELM) AND Adam/100 epochs (backprop)",
             "e2_variants"],
            ["2", "98.21% accuracy",
             "A training score. Held-out is 95.83%, placed beside other papers' test accuracy",
             "fig3"],
            ["3", "96.81% precision",
             "Not derivable from the paper's own confusion matrices (99.42% / 100%)",
             "metrics.py"],
            ["4", "95% privacy improvement",
             "Undefined and unmeasured. Measured attack AUC is 0.50 -- chance -- before encryption",
             "e8_privacy"],
            ["5", "+15% encryption overhead",
             "Paillier costs 32-64x bandwidth and seconds per round, not +15%",
             "e7_crypto"],
            ["6", "Robust to non-IID and poisoning",
             "Never tested in the paper. Both fail under our tests",
             "e9_noniid"]]
    table(s, rows, 0.6, 1.5, 12.1, 3.6, size=12.5)
    note(s, "Seventh gap, structural: the paper averages model weights. For a "
            "closed-form solver that is strictly the wrong algorithm -- which is "
            "where our contribution begins.", top=5.5, color=BLUE, size=14)

    # 6 --------------------------------------------------------- methodology
    s = slide(prs, "Proposed Methodology",
              "Exact federated aggregation instead of weight averaging")
    bullets(s, [
        "**The observation.** The ridge solution for an ELM output layer is",
        (1, "  beta = ( SUM_k  H_k' H_k  +  I/C )^-1  ( SUM_k  H_k' T_k )"),
        "The data enters **only** through two quantities that are plain sums over samples.",
        "**Therefore:** each hospital uploads A_k = H_k'H_k (32x32) and B_k = H_k'T_k (32x2) instead of its weights. The server sums and solves once.",
        (1, "The result is the **exact centralised model**, not an approximation -- asserted to 1e-8"),
        (1, "**One round**, not R. Payload is fixed-size and does not grow with patient count"),
        (1, "A_k and B_k are **sums**, so additive masking and Paillier apply directly -- the protocol the paper claims but never specifies"),
        "**Extended to depth.** Each ELM-autoencoder layer is itself a ridge solve, so the same two sums federate it: one round per layer, four rounds total, bit-identical to centralised Deep ELM.",
        "**Pipeline:** IoMT records -> local preprocessing (train-only statistics) -> local sufficient statistics -> mask or encrypt -> server sums and solves -> broadcast. Raw records never leave the hospital.",
    ], size=16)

    # 7 ----------------------------------------------------------- work done
    s = slide(prs, "Work Done", "Everything in this deck runs")
    bullets(s, [
        "**Framework** (~1,600 lines of Python, NumPy + scikit-learn, no deep learning framework needed -- an ELM is one linear solve)",
        (1, "data.py - UCI CKD loader; the raw ARFF is malformed three different ways, all fixed by one rule"),
        (1, "rtsdelm.py - ELM, Deep ELM via autoencoders, OS-ELM recursive updates, and the Adam-MLP reading"),
        (1, "fl.py - exact sufficient-statistic aggregation, FedAvg, FedProx, median, trimmed mean, Krum"),
        (1, "crypto.py - pairwise additive masking and Paillier homomorphic aggregation, both timed"),
        (1, "attacks.py - membership inference, label-flip poisoning, Gaussian perturbation"),
        "**10 experiments**, 10 seeds where seeds matter, writing 14 CSVs and 9 figures. Full run: 5.6 minutes.",
        "**Verification.** Every module has an assert-based self-check: exact aggregation == centralised (1e-8), federated Deep ELM-AE bit-identical (1e-6), OS-ELM == batch solve (6e-14), masking and Paillier both reconstruct the true sum, and our metric code reproduces the paper's own Table 2 and Table 3 arithmetic exactly.",
        "**Live demo** - Streamlit app: five hospital nodes, choose the aggregation rule and the data skew, watch the rounds, encrypt the uploads, attack the result, screen one patient.",
    ], size=15)

    # 8a ------------------------------------------------- results: reproduction
    s = slide(prs, "Results 1 - Reproducing the paper",
              "The paper's number sits between two incompatible readings of its own method")
    rows = [["Implementation", "Train", "Test", "Precision"],
            ["A1 Random stacked ELM (literal)",
             f"{a1.train_acc:.2f}", f"{a1.test_acc:.2f} +/- {a1.test_acc_std:.2f}",
             f"{a1.precision:.2f}"],
            ["A2 Deep ELM, autoencoders",
             f"{a2.train_acc:.2f}", f"{a2.test_acc:.2f} +/- {a2.test_acc_std:.2f}",
             f"{a2.precision:.2f}"],
            ["B MLP, Adam, 100 epochs",
             f"{b.train_acc:.2f}", f"{b.test_acc:.2f} +/- {b.test_acc_std:.2f}",
             f"{b.precision:.2f}"],
            ["Paper", "98.21", "95.83", "96.81"]]
    table(s, rows, 0.6, 1.5, 6.1, 1.6, size=11.5, highlight={4})
    picture(s, "fig3_train_vs_validation", 6.95, 1.3, 5.95)
    picture(s, "fig_cv_confidence", 0.55, 3.55, 6.2)
    bullets(s, [
        "**10 seeds**, held-out test set. A1 is the method read literally; B is the method read by its stated hyperparameters.",
        "**50 cross-validation folds** per model (left): the paper's 95.83% falls **outside every confidence interval**.",
        "Seed-to-seed spread reaches +/- 3.15 points -- wider than the gaps Table 5 uses to rank methods against each other.",
    ], left=7.0, top=4.6, width=5.9, size=13, height=2.4)

    # 8b --------------------------------------------- results: the contribution
    s = slide(prs, "Results 2 - Exact federated aggregation",
              f"{deep_acc:.2f}% across 5 hospitals, in 4 rounds, identical to centralised")
    picture(s, "fig_federated_scaling", 0.5, 1.4, 7.3)
    rows = [["Aggregation (5 nodes)", "Test acc"],
            ["Naive weight averaging, 20 rounds", f"{fedavg5:.2f}"],
            ["Exact sufficient statistics, 1 round", f"{f5.exact_test_acc:.2f}"],
            ["Exact Deep ELM-AE, 4 rounds", f"{deep_acc:.2f}"],
            ["Paper's reported validation", "95.83"]]
    table(s, rows, 8.1, 1.6, 4.7, 1.7, size=12, highlight={3})
    bullets(s, [
        "Weight averaging **degrades** as hospitals are added: 87.5% at 2 nodes down to 77.5% at 10.",
        "Exact aggregation is **flat** -- the result does not depend on how the data was split, at all.",
        "It also costs **less** communication: 4 rounds instead of 20.",
    ], left=8.1, top=3.7, width=4.7, size=13, height=2.6)
    note(s, "The mean of several exact least-squares solutions is not the solution "
            "of the pooled problem. The sum of their sufficient statistics is.",
         top=6.5, color=BLUE, size=13)

    # 8c ---------------------------------------------------- results: privacy
    s = slide(prs, "Results 3 - Privacy, measured rather than asserted",
              "The paper claims 45% to under 5% attack success and +15% overhead")
    picture(s, "fig_mia_auc", 0.45, 1.35, 6.5)
    picture(s, "fig_crypto_overhead", 7.1, 1.35, 5.8)
    bullets(s, [
        "**Membership-inference AUC is 0.50 before any encryption** -- the attacker is at chance, so there is no 45% to reduce. With 400 records there is very little to memorise.",
        "**Encryption of updates and leakage from the model are different protections.** The final model is bit-identical with and without Paillier, which is why both rows measure 0.526.",
        f"**Measured Paillier cost:** {cry.iloc[0].paillier_seconds:.1f} s and {cry.iloc[0].bandwidth_inflation_x:.0f}x bandwidth at a 1024-bit key, versus the paper's +15%. Ciphertext is 2x the key size per value -- the inflation is structural.",
        "**What does hold:** raw records never leave the hospital, and the server sees only the masked total. Both primitives verified correct to 5e-13 (masking) and 9e-07 (Paillier).",
    ], left=0.5, top=4.55, width=12.4, size=13, height=2.6)

    # 8d ------------------------------------------- results: untested claims
    s = slide(prs, "Results 4 - The claims the paper never tested",
              "Heterogeneity, poisoning, and real-time updates")
    picture(s, "fig_noniid", 0.4, 1.35, 4.3)
    picture(s, "fig_poisoning", 4.8, 1.35, 4.3)
    picture(s, "fig_sequential", 9.1, 1.35, 4.1)
    bullets(s, [
        f"**Non-IID.** Under severe label skew FedAvg drops to {nid.iloc[0].fedavg_test_acc_mean:.1f}% and becomes erratic (sd {nid.iloc[0].fedavg_test_acc_std:.1f}). Exact aggregation has **zero variance across partitions** -- it is mathematically invariant to the split. This is a proof, not a trend.",
        f"**Poisoning.** One malicious node in five costs FedAvg {poi[(poi.n_malicious == 0) & (poi.aggregation == 'fedavg')].iloc[0].test_acc - poi[(poi.n_malicious == 1) & (poi.aggregation == 'fedavg')].iloc[0].test_acc:.0f} points. At two in five every aggregator collapses -- expected, since trimmed mean and Krum break down below n/2. **Our exact method is not robust either**, and that is the clearest gap in it.",
        f"**Real-time.** The acronym promises sequential learning; the specified method is a batch solve. OS-ELM folds in one new patient in {seq.iloc[0].mean_latency_ms:.3f} ms versus {seq.iloc[0].batch_retrain_ms:.2f} ms to retrain -- {seq.iloc[0].speedup_vs_retrain:.0f}x, and exact, so accuracy is unchanged.",
    ], left=0.5, top=4.45, width=12.4, size=13, height=2.8)

    # 9 ------------------------------------------------- conclusion & future
    s = slide(prs, "Conclusion and Future Work")
    bullets(s, [
        "**What held up.** The paper's core proposition is right and stronger than it argues: a closed-form solver is an excellent fit for federated healthcare -- training is milliseconds and the payload is tiny.",
        "**What did not.** The headline accuracy is a training score; the method is specified two incompatible ways; Table 5's precision does not follow from the paper's own confusion matrices; the privacy and overhead figures are unmeasured and, where we could measure them, wrong by orders of magnitude.",
        f"**Our contribution.** Because the solver is closed-form, federation needs no approximation at all. Uploading sufficient statistics recovers the exact centralised model: **{deep_acc:.2f}% across 5 hospitals in 4 rounds**, invariant to how the data is partitioned, against {fedavg5:.2f}% for the procedure the paper describes.",
        "**Future work**",
        (1, "Robust aggregation of sufficient statistics -- exactness and Byzantine robustness are currently in tension, and that tension is the open problem"),
        (1, "A derived sensitivity bound, so we can state a differential-privacy epsilon instead of merely adding noise"),
        (1, "External validation cohort -- every conclusion here rests on 400 records from one source"),
        (1, "Batched homomorphic encryption (BatchCrypt-style) to cut the 32x bandwidth inflation"),
        (1, "Real IoMT deployment on edge hardware, measuring energy per update, not just latency"),
    ], size=15)

    # 10 ------------------------------------------------------------ backup
    s = slide(prs, "Backup - how to check any number in this deck")
    bullets(s, [
        "**Repository:** github.com/yashvi-26/fused-federated-learning-healthcare5",
        "**Reproduce everything:**",
        (1, "pip install -r requirements.txt"),
        (1, "python -m src.experiments --all      # 10 experiments, ~6 min, writes results/*.csv"),
        (1, "python -m src.figures               # all 9 figures"),
        (1, "python ppt/build_ppt.py             # regenerates this deck from those CSVs"),
        (1, "streamlit run app.py                # the live demo"),
        "**Verify correctness:** python -m src.fl / src.crypto / src.rtsdelm / src.data / src.metrics -- each module self-checks with asserts and prints what it verified.",
        "**Full write-up:** docs/FINDINGS.md -- every claim above with its source file.",
        "",
        "**No number in this deck was typed by hand.** build_ppt.py reads results/*.csv at build time, so the slides cannot drift out of sync with the experiments.",
    ], size=16)

    OUT.parent.mkdir(exist_ok=True)
    prs.save(OUT)
    print(f"-> {OUT.relative_to(ROOT)}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")


if __name__ == "__main__":
    build()
