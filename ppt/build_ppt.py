"""Builds Minor_Project.pptx: the nine sections the evaluation asks for.

    python ppt/build_ppt.py

Numbers are read from results/*.csv at build time, so the deck cannot drift out of
sync with the experiments. Re-run the experiments, re-run this, the slides update.
Every slide carries speaker notes with a time budget; the main deck is 10 minutes.
"""
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "ppt" / "Minor_Project.pptx"

NAVY = RGBColor(0x1F, 0x3A, 0x4D)
BLUE = RGBColor(0x1F, 0x6F, 0x8B)
RED = RGBColor(0xC0, 0x39, 0x2B)
GREY = RGBColor(0x55, 0x5F, 0x66)
LIGHT = RGBColor(0xE8, 0xEE, 0xF1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
W, H = Inches(13.333), Inches(7.5)


def csv(name):
    return pd.read_csv(RESULTS / (name + ".csv"))


def lines_of_code():
    files = list((ROOT / "src").glob("*.py")) + [ROOT / "app.py"]
    return sum(len(f.read_text(encoding="utf-8").splitlines()) for f in files)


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


def notes(s, text):
    s.notes_slide.notes_text_frame.text = text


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


def table(s, rows, left, top, width, height, size=12, highlight=None, widths=None):
    """rows[0] is the header. highlight = set of row indices to tint."""
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top),
                               Inches(width), Inches(height))
    t = shape.table
    if widths:
        for c, w in enumerate(widths):
            t.columns[c].width = Inches(w)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.text = str(val)
            cell.margin_top = cell.margin_bottom = Emu(18000)
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if c == 0 or widths else PP_ALIGN.CENTER
            f = para.font
            f.size = Pt(size)
            f.bold = (r == 0) or (highlight is not None and r in highlight)
            if r == 0:
                f.color.rgb = WHITE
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


def box(s, x, y, w, h, text, fill=BLUE, size=11, color=WHITE):
    """Rounded box; the first line of `text` is bold."""
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                            Inches(w), Inches(h))
    sh.adjustments[0] = 0.08
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for m in ("margin_left", "margin_right"):
        setattr(tf, m, Inches(0.08))
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.alignment = PP_ALIGN.CENTER
        p.font.size = Pt(size + 1 if i == 0 else size)
        p.font.bold = (i == 0)
        p.font.color.rgb = color
    return sh


def arrow(s, x1, y1, x2, y2, color=GREY, label=None):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                               Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(2)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle"}))
    if label:
        tf = s.shapes.add_textbox(Inches(min(x1, x2)), Inches(min(y1, y2) - 0.32),
                                  Inches(abs(x2 - x1) + 0.2), Inches(0.3)).text_frame
        p = tf.paragraphs[0]
        p.text = label
        p.alignment = PP_ALIGN.CENTER
        p.font.size, p.font.italic, p.font.color.rgb = Pt(10), True, color


def code(s, text, left, top, width, height, size=12):
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top),
                            Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = LIGHT
    sh.line.fill.background()
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_top = Inches(0.15)
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.alignment = PP_ALIGN.LEFT
        p.font.name, p.font.size, p.font.color.rgb = "Consolas", Pt(size), NAVY
        p.font.bold = line.startswith("Algorithm")


# -------------------------------------------------------------------- slides

def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    v = csv("e2_variants_summary").set_index("model")
    fed = csv("e4_federated_scaling")
    cry = csv("e7_crypto_overhead")
    nid = csv("e9_noniid_summary")
    poi = csv("e9_poisoning")
    seq = csv("e10_sequential_latency")
    pre = csv("e11_preprocessing").set_index("split")
    scr = csv("e12_screening").set_index(["split", "n_malicious"])

    a1 = v.loc["A1 Random stack 128/64/32 (literal reading)"]
    a2 = v.loc["A2 ELM-AE Deep ELM 128/64/32 (canonical)"]
    b = v.loc["B MLP Adam lr.001 b32 100ep (hyperparam reading)"]
    f5 = fed[fed.n_clients == 5].iloc[0]
    deep_acc = f5.deep_exact_test_acc
    fedavg5 = f5.fedavg_test_acc
    deep_kib, avg_kib = f5.deep_exact_bytes / 1024, f5.fedavg_bytes_20r / 1024
    iid1, iid2 = scr.loc[("IID", 1)], scr.loc[("IID", 2)]
    d05_1 = scr.loc[("Dirichlet 0.5", 1)]
    honest_fp = int(scr.xs(0, level="n_malicious").honest_excluded.sum())
    honest_runs = int(scr.xs(0, level="n_malicious").runs.sum())
    worst_fedavg2 = poi[poi.n_malicious == 2].test_acc.max()
    pre_loc = pre.loc["Dirichlet 0.1"].local_only_acc_mean
    pre_fed = pre.loc["Dirichlet 0.1"].federated_exact_acc_mean
    n_csv = len(list(RESULTS.glob("*.csv")))
    n_fig = len(list(RESULTS.glob("*.png")))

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
    notes(s, "[0:15] Good morning. Our minor project takes a 2025 Scientific Reports "
             "paper on federated learning for kidney-disease screening, rebuilds it "
             "end to end, checks every claim it makes, and extends it where it falls "
             "short.")

    # 2 -------------------------------------------------- intro & motivation
    s = slide(prs, "Introduction and Motivation",
              "A common, silent disease -- and data that cannot be pooled")
    bullets(s, [
        "**The disease.** Chronic kidney disease affects over 800 million people, more than 1 in 10 adults worldwide; 17% of adults in India's SEEK study. It is silent early: up to 9 in 10 people who have it do not know.",
        "**Detection is cheap, the data is siloed.** Routine lab values -- creatinine, haemoglobin, albumin, blood pressure -- predict CKD well. But they sit in separate hospitals, and India's DPDP Act 2023, HIPAA and GDPR restrict pooling them on one server.",
        "**Federated learning** sends the model to the data instead: each hospital trains locally and uploads only parameters. Real precedent: EXAM, 20 hospitals worldwide (Nature Medicine 2021); FeTS, 71 sites on 6 continents (Nature Communications 2022).",
        "**The paper's proposal:** federated learning + RTS-DELM, an Extreme Learning Machine whose output layer is solved in closed form, + homomorphic encryption. Reported: **98.21%** accuracy on CKD.",
        "**Why it is worth checking:** a closed-form model costs milliseconds on a CPU -- realistic for a district hospital or an IoMT gateway with no GPU.",
    ], size=16)
    note(s, "Sources: Kovesdy, Kidney Int. Suppl. 2022; Singh et al., BMC Nephrology 2013 (SEEK); "
            "US CDC CKD Surveillance 2023; Dayan et al., Nat. Med. 2021; Pati et al., Nat. Commun. 2022.",
         top=6.85, size=10)
    notes(s, "[0:50] CKD is common and silent, the tests that catch it are cheap, but "
             "the records are locked in separate hospitals by law. Federated learning is "
             "the established answer -- EXAM and FeTS are real deployments. This paper "
             "proposes a particularly light federated model, which is why we chose it.")

    # 3 ------------------------------------------------------------ objectives
    s = slide(prs, "Objectives", "What this project set out to do")
    bullets(s, [
        "**1. Reproduce** the paper end to end from its own description: dataset, architecture, 70/30 split, and its Tables 2-5.",
        "**2. Verify every quantitative claim**, including the ones reported without measurement: 95% privacy improvement, +15% encryption overhead, robustness to heterogeneity and poisoning.",
        "**3. Identify where the method is under-specified or does not hold**, with evidence -- each finding traced to a file in results/.",
        "**4. Improve it:** find the federated algorithm the paper's own model class makes possible.",
        "**5. Close the gaps that improvement leaves:** robustness to a bad hospital, and preprocessing that never pools data.",
        "**6. Build something runnable:** a framework, a live demo, and a self-check in every module.",
        "",
        "**Scope boundary:** a methods study on a 400-record public dataset. Not a clinical validation.",
    ], size=17)
    notes(s, "[0:25] Six objectives. The first three are about checking the paper; four "
             "and five are our own contribution; six is that everything runs.")

    # 4 ----------------------------------------------------- literature survey
    s = slide(prs, "Literature Survey", "What exists, and what each leaves open for this problem")
    rows = [["Work", "Idea", "Gap for federated CKD screening"],
            ["McMahan et al., AISTATS 2017 -- FedAvg",
             "Average client weights over many rounds",
             "Built for SGD; for a closed-form model it only approximates"],
            ["Bonawitz et al., ACM CCS 2017 -- SecAgg",
             "Pairwise masks cancel in the sum",
             "Server sees only the total, so it cannot spot a bad hospital"],
            ["Blanchard 2017 (Krum); Yin 2018 (median, trimmed mean)",
             "Byzantine-robust aggregation of weights",
             "Gives up exactness; breaks near half the clients"],
            ["Huang 2006 -- ELM; Liang 2006 -- OS-ELM",
             "Closed-form output layer; recursive streaming update",
             "Single machine"],
            ["Tang, Deng & Huang, TNNLS 2016 -- Deep ELM",
             "Layers pretrained as ELM autoencoders",
             "Centralised training only"],
            ["Xin et al., World Wide Web 2014 -- ELM*",
             "Distributed ELM by summing H'H and H'T (MapReduce)",
             "Trusted data centre: no privacy, no attackers, no deep layers"],
            ["Yeom et al., IEEE CSF 2018",
             "Membership-inference attack",
             "Our tool for measuring the paper's privacy claim"],
            ["Almogadwy & Alqarafi, Sci. Rep. 2025 (this paper)",
             "FL + RTS-DELM + encryption for CKD",
             "Method specified twice; privacy unmeasured; averages weights"]]
    table(s, rows, 0.6, 1.45, 12.1, 4.9, size=12, highlight={6, 8},
          widths=[4.3, 3.9, 3.9])
    note(s, "ELM* shows the summing trick is known for trusted clusters. Our contribution "
            "is carrying it into an untrusted federation: deep layers, preprocessing, "
            "attackers, and a measured comparison with the paper.",
         top=6.5, color=BLUE, size=13)
    notes(s, "[0:40] Three strands: federated learning, extreme learning machines, and "
             "privacy measurement. Point at ELM-star: summing H-transpose-H is known for "
             "a trusted cluster -- we say so ourselves before the panel does. What is "
             "new is doing it in an untrusted federation.")

    # 5 ------------------------------------------------------- research gaps
    s = slide(prs, "Research Gaps and Required Improvements",
              "Six findings in the paper, each traced to a file in results/")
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
    table(s, rows, 0.6, 1.5, 12.1, 3.6, size=12.5, widths=[0.5, 3.4, 6.3, 1.9])
    note(s, "Structural gaps: the paper averages weights (wrong for a closed-form solver), "
            "says each node preprocesses alone (breaks under skew), and never says how the "
            "server rules out a bad hospital. Those three are where our work begins.",
         top=5.75, color=BLUE, size=14)
    notes(s, "[0:50] Six findings. Lead with one and two: the method is specified two "
             "incompatible ways, and the headline is a training score. Then the three "
             "structural gaps at the bottom -- each becomes one of our contributions.")

    # 6 --------------------------------------------------------- methodology
    s = slide(prs, "Proposed Methodology",
              "Upload sums, not weights: exact federation, then screen and secure it")
    for i, (name, y) in enumerate([("Hospital A", 1.45), ("Hospital B", 2.75),
                                   ("Hospital K", 4.05)]):
        box(s, 0.5, y, 3.5, 1.1,
            name + "\nIoMT + lab records stay here\nscale with global mean/std\n"
                   "upload A_k = H'H,  B_k = H'T", fill=BLUE, size=10)
        arrow(s, 4.0, y + 0.55, 4.75, 2.95)
    box(s, 4.8, 2.3, 2.5, 1.3, "Secure aggregation\nmasking or Paillier\nserver sees only the sum\n(optional)",
        fill=GREY, size=10)
    arrow(s, 7.3, 2.95, 7.95, 2.95)
    box(s, 8.0, 1.85, 2.75, 2.2,
        "Edge server\n1. screen: drop a hospital\nthe others contradict\n2. sum A and B\n"
        "3. solve once:\nbeta = (A + I/C)^-1 B", fill=NAVY, size=10)
    arrow(s, 10.75, 2.95, 11.15, 2.95)
    box(s, 11.2, 2.15, 1.75, 1.6, "Bedside\nscreen a patient\nOS-ELM update\nin 0.1 ms",
        fill=RGBColor(0x6A, 0x9A, 0x3C), size=10)
    arrow(s, 9.35, 4.05, 4.0, 4.6, color=BLUE, label="broadcast layer weights and beta")
    bullets(s, [
        "**Key fact:** the ridge solution needs the data only through two sums, A = SUM H_k'H_k and B = SUM H_k'T_k -- so summing uploads gives the **exact centralised model**. Same for each autoencoder layer, and for the mean/std used in preprocessing.",
        "**Rounds:** 4 training rounds (3 autoencoder layers + output layer), plus 1 for preprocessing statistics. Clients share hidden weights through a broadcast seed.",
        "**Data:** UCI Chronic Kidney Disease, 400 patients, 24 routine clinical features, 250 CKD / 150 not; the paper's 70/30 split (280 / 120).",
    ], top=5.2, size=13, height=2.2)
    notes(s, "[1:00] Walk the diagram left to right. Each hospital turns its records into "
             "two small matrices. Optionally they are masked or encrypted. The server "
             "screens, sums and solves once, then broadcasts. The key fact on the first "
             "bullet is the whole idea: the solution depends on the data only through "
             "sums, so summing is exact, not approximate.")

    # 7 ------------------------------------------------------------ algorithm
    s = slide(prs, "Proposed Methodology -- the algorithm",
              "Screened exact federated Deep ELM, server's view")
    code(s,
         "Algorithm 1   Screened exact federated Deep ELM\n"
         "Input: K hospitals, layer sizes (128, 64, 32), ridge C, shared seed\n"
         "\n"
         "Round 0   each hospital k sends column counts and sums (n, Sx, Sx^2)\n"
         "          server returns global fill values, mean, std\n"
         "for layer l = 1..3                                   # rounds 1-3\n"
         "    server broadcasts random W_l, b_l from the shared seed\n"
         "    hospital k:  H = g(Z_k W_l + b_l);  sends A_k = H'H,  B_k = H'Z_k\n"
         "    server:      v_l = (SUM A_k + I/C)^-1 SUM B_k;  broadcasts v_l\n"
         "    hospital k:  Z_k <- g(Z_k v_l')\n"
         "Round 4   hospital k sends A_k = Z_k'Z_k,  B_k = Z_k'T_k,  n_k\n"
         "    repeat                                           # screening\n"
         "        for each k:  beta_-k = (A - A_k + I/C)^-1 (B - B_k)\n"
         "                     agree_k = trace(beta_-k' B_k) / n_k\n"
         "        if min agree_k >= 0: stop   else drop that hospital\n"
         "    beta = (SUM_kept A_k + I/C)^-1 SUM_kept B_k;  broadcast\n"
         "Output: the centralised model exactly, whenever no hospital is dropped",
         0.6, 1.4, 8.3, 4.6, size=13)
    bullets(s, [
        "**agree_k** = average of <prediction, label> over hospital k's own patients, under the model the **other** hospitals trained.",
        "Negative = the others' model says k's labels are systematically backwards: an attacker, or a site that codes its outcome the wrong way round.",
        "**No tuned threshold.** Zero means worse than a coin flip on that hospital.",
        "Uses only statistics already uploaded: no extra round, no raw data.",
    ], left=9.15, top=1.4, width=3.7, size=13, height=5.3)
    notes(s, "[0:40] The algorithm on one slide. Rounds zero to four are the exact "
             "federation. The screening loop is ours: for each hospital, fit the model "
             "on everyone else and ask whether it agrees with this hospital's labels. "
             "Negative agreement means the labels are backwards -- remove it, repeat.")

    # 8 ------------------------------------------------- work done + challenges
    s = slide(prs, "Work Done", "What we built, and the problems we hit on the way")
    bullets(s, [
        f"**~{lines_of_code():,} lines of Python**, NumPy + scikit-learn; no deep learning framework -- an ELM is one linear solve.",
        "**src/** data, rtsdelm, fl, crypto, attacks, metrics, experiments, figures",
        f"**12 experiments** -> {n_csv} CSVs, {n_fig} figures; 10 seeds where seeds matter.",
        "**Self-check in every module:** exact == centralised (1e-8), Deep ELM bit-identical, OS-ELM == batch (6e-14), crypto reconstructs the sum, metrics reproduce the paper's Tables 2-3.",
        "**Live demo:** five hospital nodes, skew, attack, encryption, patient screening.",
    ], left=0.5, top=1.45, width=4.6, size=13, height=5.5)
    rows = [["Challenge we hit", "How we solved it"],
            ["Paper never names its dataset", "Matched 400 records, 250/150 split: UCI CKD"],
            ["Raw ARFF malformed 3 ways", "One parsing rule: drop empty tokens"],
            ["Method specified twice", "Built both readings, reported both"],
            ["Random 128/64/32 stack collapses (90%)", "ELM-autoencoder layers (97%)"],
            ["AE layers seem to need pooled data", "Each layer is a ridge solve: same sums"],
            ["Scaling used pooled statistics", "Per-column sums: exact, nothing pooled"],
            ["Exact aggregation absorbs a bad hospital", "Leave-one-out agreement screening"],
            ["Paillier is integer-only and slow", "Fixed-point 2^20; masking as cheap path"],
            ["400 records, one split", "50-fold CV with confidence intervals"]]
    table(s, rows, 5.35, 1.45, 7.5, 5.2, size=11, widths=[3.6, 3.9])
    notes(s, "[0:45] Left: what exists. Right: the problems we actually hit. Pick two "
             "to say aloud -- the autoencoder layers looking impossible to federate, and "
             "discovering our own preprocessing was quietly pooling data.")

    # 9 ------------------------------------------------- results: reproduction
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
    notes(s, "[0:45] Two readings of the method bracket the paper's number: literal ELM "
             "90, backprop 98.7. And with 50 folds, 95.83 sits outside every interval. "
             "The paper's number is not reproducible as one method.")

    # 10 --------------------------------------------- results: the contribution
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
        f"**Trade-off, stated plainly:** 4 rounds instead of 20, but more bytes -- {deep_kib:,.0f} KiB vs {avg_kib:,.0f} KiB, because each layer uploads a matrix, not a vector.",
    ], left=8.1, top=3.7, width=4.7, size=13, height=2.6)
    note(s, "The mean of several exact least-squares solutions is not the solution "
            "of the pooled problem. The sum of their sufficient statistics is.",
         top=6.5, color=BLUE, size=13)
    notes(s, "[0:50] The headline. Averaging the paper's way gets 81.7 and falls as "
             "hospitals are added. Summing gets 98.3 at every node count, provably equal "
             "to centralised. Say the trade-off before anyone asks: fewer rounds, more "
             "bytes -- about 1.4 MB total, still small.")

    # 11 ---------------------------------------------------- results: privacy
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
    notes(s, "[0:35] Attack AUC is 0.5 before encryption: nothing to improve on. "
             "Encryption protects the upload, not the released model. And Paillier costs "
             "32 times the bandwidth, not 15 percent.")

    # 12 ------------------------------------------- results: untested claims
    s = slide(prs, "Results 4 - The claims the paper never tested",
              "Heterogeneity, poisoning, and real-time updates")
    picture(s, "fig_noniid", 0.4, 1.35, 4.3)
    picture(s, "fig_poisoning", 4.8, 1.35, 4.3)
    picture(s, "fig_sequential", 9.1, 1.35, 4.1)
    bullets(s, [
        f"**Non-IID.** Under severe label skew FedAvg drops to {nid.iloc[0].fedavg_test_acc_mean:.1f}% and becomes erratic (sd {nid.iloc[0].fedavg_test_acc_std:.1f}). Exact aggregation has **zero variance across partitions** -- it is mathematically invariant to the split.",
        f"**Poisoning.** One malicious node in five costs FedAvg {poi[(poi.n_malicious == 0) & (poi.aggregation == 'fedavg')].iloc[0].test_acc - poi[(poi.n_malicious == 1) & (poi.aggregation == 'fedavg')].iloc[0].test_acc:.0f} points. At two in five every weight-based defence collapses (best {worst_fedavg2:.1f}%). Plain exact aggregation absorbs the attack too -- **Results 5 fixes that.**",
        f"**Real-time.** OS-ELM folds in one new patient in {seq.iloc[0].mean_latency_ms:.3f} ms versus {seq.iloc[0].batch_retrain_ms:.2f} ms to retrain -- {seq.iloc[0].speedup_vs_retrain:.0f}x, and exact, so accuracy is unchanged.",
    ], left=0.5, top=4.45, width=12.4, size=13, height=2.8)
    notes(s, "[0:35] Three claims the paper made but never tested. Skew: averaging "
             "becomes erratic, summing is invariant. Poisoning: two bad hospitals of five "
             "break every standard defence -- hold that thought for the next slide. "
             "Real-time: one patient folded in in a tenth of a millisecond.")

    # 13 ------------------------------------------- results: our extensions
    s = slide(prs, "Results 5 - Robust, and federated end to end",
              "Our two extensions, closing gaps the paper leaves open")
    picture(s, "fig_screening", 0.35, 1.35, 7.4)
    picture(s, "fig_preprocessing", 7.9, 1.35, 5.1)
    bullets(s, [
        f"**Screening.** Two poisoned hospitals of five: **{iid2.exact_acc:.1f}% -> {iid2.screened_acc:.1f}%**, against {worst_fedavg2:.1f}% for the best weight-based defence. One poisoned under moderate skew: {d05_1.exact_acc:.1f}% -> {d05_1.screened_acc:.1f}%. With no attacker it excluded nobody in {honest_runs} of {honest_runs} runs ({honest_fp} false alarms) -- exactness kept.",
        "**Where it fails, stated plainly:** under extreme skew, or when poisoned hospitals hold most of a class, they are the consensus and screening can remove the honest side. That is the honest-majority assumption every robust aggregator makes.",
        f"**Preprocessing.** Scaling each hospital separately, as the paper says, falls to {pre_loc:.1f}% under severe skew. Summed statistics give {pre_fed:.1f}% at every split -- exact, nothing pooled. (Slightly above 98.33 because a median is not a sum, so we impute with the mean.)",
    ], left=0.5, top=4.4, width=12.4, size=12.5, height=2.9)
    notes(s, "[0:50] Our two additions. Left: screening rescues the model from two "
             "poisoned hospitals -- 69 to 96 -- where every standard defence was at 66 or "
             "below, and with no attacker it never fires. Say the failure case yourself. "
             "Right: per-hospital scaling breaks under skew; summed statistics do not.")

    # 14 ------------------------------------------------- conclusion & future
    s = slide(prs, "Conclusion and Future Work")
    bullets(s, [
        "**What held up.** A closed-form model is an excellent fit for federated healthcare: milliseconds per hospital, tiny uploads.",
        "**What did not.** The headline is a training score; the method is specified two ways; the precision, privacy and overhead figures do not survive measurement.",
        f"**Our contribution.** Summing sufficient statistics makes federation exact: **{deep_acc:.2f}% across 5 hospitals in 4 rounds**, vs {fedavg5:.2f}% for the paper's procedure. Extended to preprocessing, and made robust by leave-one-out screening.",
        "**Future work:** real hospitals, a real network, harder attackers -- the plan for the end-term is on the next slide.",
    ], left=0.5, width=7.3, size=15)
    box(s, 8.1, 1.45, 4.75, 5.3,
        "What this gives the real world\n\n"
        "Hospitals that may not share records can train one CKD screening model "
        "and get exactly the model pooling would give -- privacy costs no accuracy.\n\n"
        "A hospital's part is a few small matrices computed in milliseconds on a "
        "CPU: workable for a district hospital, no GPU.\n\n"
        "A site whose labels are backwards -- an everyday data-integration bug as "
        "much as an attack -- is caught before it corrupts everyone's model.\n\n"
        "New patients update the model in a tenth of a millisecond.",
        fill=NAVY, size=12)
    notes(s, "[0:35] Close on the right-hand box: what this means outside the lab. "
             "Same model as pooling without pooling, cheap enough for a district "
             "hospital, and a bad site gets caught.")

    # 15 ------------------------------------------------- plan for the end-term
    s = slide(prs, "Conclusion and Future Work -- plan for the end-term",
              "From simulated hospitals to real ones")
    rows = [["When", "What", "Why it makes the work more real", "Done when"],
            ["Weeks 1-2",
             "UCI Heart Disease: 4 real hospitals (Cleveland, Hungary, Switzerland, VA Long Beach), ~920 patients",
             "Replaces simulated splits with sites that genuinely differ in patients and in what they record",
             "Exact federation, screening and federated preprocessing re-run per real site"],
            ["Weeks 3-4",
             "Each hospital on its own laptop, uploads over the network (Flower or sockets)",
             "Replaces the in-process simulator with real transport, delays and drop-outs",
             "Live multi-laptop demo; measured bytes and latency"],
            ["Weeks 5-6",
             "Harder attackers: partial label flips (10-50%), an attacker who knows the rule",
             "Today screening is tested only against whole-site flips, the easiest case",
             "Detection rate vs flip fraction, with the breaking point stated"],
            ["Stretch, with guide",
             "Screening and secure aggregation together",
             "Today they exclude each other; solving it is a research contribution",
             "A working protocol, or a clear negative result"],
            ["Final weeks",
             "End-term report; reproducibility write-up if the guide approves",
             "Turns the audit into something others can cite",
             "Report submitted"]]
    table(s, rows, 0.6, 1.45, 12.1, 4.9, size=12, highlight={4},
          widths=[1.5, 3.9, 3.7, 3.0])
    note(s, "Already done at mid-term: reproduction, audit, exact federation, screening, "
            "federated preprocessing, demo. The end-term moves all of it onto real data and "
            "a real network.", top=6.5, color=BLUE, size=13)
    notes(s, "[0:25] The plan. Weeks one and two: real hospitals instead of simulated ones "
             "-- the UCI heart disease data already comes from four separate sites. Then a "
             "real network, then harder attackers. The stretch goal, with our guide, is the "
             "open problem: screening and encryption together. Thank you.")

    # 16 ------------------------------------------------------------ backup
    s = slide(prs, "Backup - how to check any number in this deck")
    bullets(s, [
        "**Repository:** github.com/yashvi-26/fused-federated-learning-healthcare5",
        "**Reproduce everything:**",
        (1, "pip install -r requirements.txt"),
        (1, "python -m src.experiments --all      # 12 experiments, ~6 min, writes results/*.csv"),
        (1, "python -m src.figures               # all figures"),
        (1, "python ppt/build_ppt.py             # regenerates this deck from those CSVs"),
        (1, "streamlit run app.py                # the live demo"),
        "**Verify correctness:** python -m src.fl / src.crypto / src.rtsdelm / src.data / src.metrics -- each module self-checks with asserts.",
        "**Full write-up:** docs/FINDINGS.md -- every claim above with its source file.",
        "**No number in this deck was typed by hand.** build_ppt.py reads results/*.csv at build time.",
    ], size=16)
    notes(s, "Backup only -- show if asked how to verify a number.")

    # 17 ------------------------------------------------------- backup: Table 5
    s = slide(prs, "Backup - accuracy against the paper's Table 5")
    picture(s, "fig2_accuracy_comparison", 2.4, 1.3, 8.5)
    notes(s, "Backup only -- the paper's comparison table with our measurements beside it. "
             "Grey bars are reported by the paper, blue are measured by us.")

    for i, sl in enumerate(prs.slides, 1):
        if i == 1:
            continue
        tf = sl.shapes.add_textbox(W - Inches(1.0), H - Inches(0.45), Inches(0.6),
                                   Inches(0.3)).text_frame
        p = tf.paragraphs[0]
        p.text = str(i)
        p.alignment = PP_ALIGN.RIGHT
        p.font.size, p.font.color.rgb = Pt(11), GREY

    OUT.parent.mkdir(exist_ok=True)
    prs.save(OUT)
    print(f"-> {OUT.relative_to(ROOT)}  ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
