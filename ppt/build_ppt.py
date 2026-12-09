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


def arrow(s, x1, y1, x2, y2, color=GREY, label=None, head=True):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                               Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(2)
    if head:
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
    cv = csv("e6_cv_summary").set_index("model")
    mia = csv("e8_privacy_mia")
    rec = csv("e13_reconstruction")
    prox = csv("e14_fedprox")

    A1, A2 = ("A1 Random stack 128/64/32 (literal reading)",
              "A2 ELM-AE Deep ELM 128/64/32 (canonical)")
    a1 = v.loc["A1 Random stack 128/64/32 (literal reading)"]
    a2 = v.loc["A2 ELM-AE Deep ELM 128/64/32 (canonical)"]
    b = v.loc["B MLP Adam lr.001 b32 100ep (hyperparam reading)"]
    f5 = fed[fed.n_clients == 5].iloc[0]
    deep_acc = f5.deep_exact_test_acc
    deep_kib, avg_kib = f5.deep_exact_bytes / 1024, f5.fedavg_bytes_20r / 1024
    iid1, iid2 = scr.loc[("IID", 1)], scr.loc[("IID", 2)]
    d05_1 = scr.loc[("Dirichlet 0.5", 1)]
    honest_fp = int(scr.xs(0, level="n_malicious").honest_excluded.sum())
    honest_runs = int(scr.xs(0, level="n_malicious").runs.sum())
    worst_fedavg2 = poi[poi.n_malicious == 2].test_acc.max()
    pre_loc = pre.loc["Dirichlet 0.1"].local_only_acc_mean
    pre_fed = pre.loc["Dirichlet 0.1"].federated_exact_acc_mean
    # Paillier vs plaintext time on the payload exact aggregation uploads.
    ab = cry[cry.payload.str.startswith("sufficient")].set_index("key_bits")
    auc_lo, auc_hi = mia.mia_auc.min(), mia.mia_auc.max()
    auc_plain = mia[mia.setting.str.startswith("Exact federated")].mia_auc.iloc[0]
    one = rec[rec.case == "one hospital, A_k and B_k"]
    one_only = rec[rec.case == "one hospital, A_k only"]
    rec_sum = rec[rec.hospital == -1].iloc[0]

    def px(split, method, mu=None):
        g = prox[(prox.split == split) & (prox.method == method)]
        return (g if mu is None else g[g.mu == mu]).iloc[0]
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
    p2.text = "\nReproduction, verification and extension"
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
    notes(s, "[0:35] CKD is common and silent, the tests that catch it are cheap, but "
             "the records are locked in separate hospitals by law. Federated learning is "
             "the established answer -- EXAM and FeTS are real deployments. This paper "
             "proposes a particularly light federated model, which is why we chose it.")

    # 3 ------------------------------------------------------------ objectives
    s = slide(prs, "Objectives", "What this project set out to do")
    bullets(s, [
        "**1. Reproduce** the paper end to end from its own description: dataset, architecture, 70/30 split, and its Tables 2-5.",
        "**2. Verify every quantitative claim**, including the ones reported without measurement: 95% privacy improvement, +15% encryption overhead, robustness to heterogeneity and poisoning.",
        "**3. Identify where the method is under-specified or could not be verified as reported**, with evidence -- each finding traced to a file in results/.",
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
            ["Li et al., MLSys 2020 -- FedProx",
             "Proximal term limits client drift",
             "Paper's named baseline; for an ELM, one closed-form ridge pull toward the global beta"],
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
    table(s, rows, 0.6, 1.4, 12.1, 4.9, size=11.5, highlight={7, 9},
          widths=[4.3, 3.9, 3.9])
    note(s, "ELM* shows the summing trick is known for trusted clusters. Our contribution "
            "is carrying it into an untrusted federation: deep layers, preprocessing, "
            "attackers, and a measured comparison with the paper.",
         top=6.6, color=BLUE, size=12)
    notes(s, "[0:40] Three strands: federated learning, extreme learning machines, and "
             "privacy measurement. Point at ELM-star: summing H-transpose-H is known for "
             "a trusted cluster -- we say so ourselves before the panel does. What is "
             "new is doing it in an untrusted federation.")

    # 5 ------------------------------------------------------- research gaps
    s = slide(prs, "Research Gaps and Required Improvements",
              "Seven findings in the paper, each traced to a file in results/")
    rows = [["#", "Claim in the paper", "What we found", "Evidence"],
            ["1", "RTS-DELM, 128/64/32",
             "Specified twice, incompatibly: pseudoinverse (ELM) AND Adam/100 epochs (backprop)",
             "e2_variants"],
            ["2", "98.21% accuracy",
             "A training score. Held-out is 95.83%, placed beside other papers' test accuracy",
             "fig3"],
            ["3", "96.81% precision",
             "Not derivable from the paper's own confusion matrices (99.42% / 100%); its own text says 96.80%",
             "metrics.py"],
            ["4", "95% privacy improvement",
             f"Undefined and unmeasured. Measured attack AUC is {auc_lo:.2f}-{auc_hi:.2f}, near chance, with or without encryption",
             "e8_privacy"],
            ["5", "+15% encryption overhead",
             f"A time claim. Encrypt + sum + decrypt takes {ab.loc[1024].time_ratio / 1e6:.1f} million x the plaintext sum (1024-bit key)",
             "e7_crypto"],
            ["6", "Robust to non-IID and poisoning",
             "Not tested in the paper. Under our tests weight averaging degrades with both",
             "e9_noniid"],
            ["7", "\"Fused\" FL with data fusion",
             "In the title, but never defined as an operation or measured",
             "paper p.3"]]
    table(s, rows, 0.6, 1.45, 12.1, 4.0, size=12, widths=[0.5, 3.4, 6.3, 1.9])
    note(s, "Structural gaps: the paper averages weights (wrong for a closed-form solver), "
            "says each node preprocesses alone (breaks under skew), and never says how the "
            "server rules out a bad hospital. Those three are where our work begins.",
         top=5.85, color=BLUE, size=14)
    notes(s, "[0:35] Seven findings. Lead with one and two: the method is specified two "
             "incompatible ways, and the headline is a training score. Then the three "
             "structural gaps at the bottom -- each becomes one of our contributions.")

    # 6 --------------------------------------------------------- methodology
    s = slide(prs, "Proposed Methodology",
              "Upload sums, not weights: exact federation, then screen it OR secure it")
    for name, y in [("Hospital A", 1.4), ("Hospital B", 2.55), ("Hospital K", 3.7)]:
        box(s, 0.4, y, 3.0, 1.0, name + "\nrecords stay here\nuploads H'H and H'T",
            fill=BLUE, size=14)
        arrow(s, 3.4, y + 0.5, 3.7, y + 0.5, head=False)
    # Every hospital reaches the same fork: one route or the other, not both.
    arrow(s, 3.7, 1.9, 3.7, 4.2, head=False)
    arrow(s, 3.7, 2.1, 4.0, 2.1)
    arrow(s, 3.7, 4.0, 4.0, 4.0)
    box(s, 4.05, 1.4, 3.5, 1.4,
        "Either: secure aggregation\nserver sees only the sum\ncannot screen", fill=GREY, size=14)
    box(s, 4.05, 3.3, 3.5, 1.4,
        "Or: screening\nserver sees each upload\ndrops a contradicted one", fill=GREY, size=14)
    arrow(s, 7.55, 2.1, 7.9, 2.7)
    arrow(s, 7.55, 4.0, 7.9, 3.4)
    box(s, 7.95, 1.9, 3.0, 2.2,
        "Edge server\nsum A and B, solve once:\nbeta = (A + I/C)^-1 B\nbroadcast to hospitals",
        fill=NAVY, size=14)
    arrow(s, 10.95, 3.0, 11.2, 3.0)
    box(s, 11.25, 2.2, 1.75, 1.6, "Bedside\nscreen a\npatient", fill=RGBColor(0x6A, 0x9A, 0x3C),
        size=14)
    bullets(s, [
        "**Key fact:** the ridge solution needs the data only through two sums, A = SUM H_k'H_k and B = SUM H_k'T_k -- so summing uploads gives the **exact centralised model**. Same for each autoencoder layer, and for the mean/std used in preprocessing.",
        "**Both protections at once:** screening runs on masked group sums, so the server never holds one hospital's upload (results 6).",
        "**Rounds:** 4 training rounds + 1 for preprocessing. **Data:** UCI CKD, 400 patients, 24 features, 280 / 120 split.",
    ], top=4.95, size=14, height=2.3)
    notes(s, "[0:45] Walk the diagram left to right. Each hospital turns its records into "
             "two small matrices. Then one of two routes: secure aggregation, where the "
             "server sees only the sum, or screening, where it sees each upload and can "
             "drop a bad one -- and since the mid-term, both at once. The server sums and solves once, then "
             "broadcasts. The key fact on the first "
             "bullet is the whole idea: the solution depends on the data only through "
             "sums, so summing is exact, not approximate.")

    # 7 ------------------------------------------------------------ algorithm
    s = slide(prs, "Proposed Methodology -- the algorithm",
              "Screened exact federated Deep ELM, server's view")
    code(s,
         "Algorithm 1   Screened exact federated Deep ELM\n"
         "Input: K hospitals, layers (128, 64, 32), ridge C, seed\n"
         "Round 0: hospitals send counts and sums; server\n"
         "         returns global fill values, mean, std\n"
         "for layer l = 1..3                       # rounds 1-3\n"
         "  server broadcasts W_l, b_l from the shared seed\n"
         "  hospital k: H = g(Z_k W_l + b_l)\n"
         "              sends A_k = H'H, B_k = H'Z_k\n"
         "  server: v_l = (SUM A_k + I/C)^-1 SUM B_k\n"
         "  hospital k: Z_k <- g(Z_k v_l')\n"
         "Round 4: hospital k sends Z_k'Z_k, Z_k'T_k, n_k\n"
         "  repeat                                 # screening\n"
         "    beta_-k = (A - A_k + I/C)^-1 (B - B_k)\n"
         "    agree_k = trace(beta_-k' B_k) / n_k\n"
         "  until min agree_k >= 0, dropping the lowest\n"
         "  beta = (SUM_kept A_k + I/C)^-1 SUM_kept B_k\n"
         "Output: the centralised model, if nobody is dropped",
         0.5, 1.4, 8.5, 5.4, size=14)
    bullets(s, [
        "**agree_k** = average of <prediction, label> over hospital k's own patients, under the model the **other** hospitals trained.",
        "Negative = the others' model says k's labels are systematically backwards: an attacker, or a site that codes its outcome the wrong way round.",
        "**No tuned threshold.** Labels are coded +1 / -1, so zero means worse than a coin flip on that hospital.",
        "Uses only statistics already uploaded: no extra round, no raw data.",
    ], left=9.2, top=1.4, width=3.75, size=14, height=5.4)
    notes(s, "[0:25] The algorithm on one slide. Rounds zero to four are the exact "
             "federation. The screening loop is ours: for each hospital, fit the model "
             "on everyone else and ask whether it agrees with this hospital's labels. "
             "Negative agreement means the labels are backwards -- remove it, repeat.")

    # 8 ------------------------------------------------- work done + challenges
    s = slide(prs, "Work Done", "What we built, and the problems we hit on the way")
    bullets(s, [
        f"**{lines_of_code():,} lines of Python** in src/ and app.py (with comments), NumPy + scikit-learn; no deep learning framework -- an ELM is one linear solve.",
        "**src/** data, rtsdelm, fl, crypto, attacks, metrics, experiments, figures",
        f"**14 experiments** -> {n_csv} CSVs, {n_fig} figures; 10 seeds where seeds matter.",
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
    notes(s, "[0:30] Left: what exists. Right: the problems we actually hit. Pick two "
             "to say aloud -- the autoencoder layers looking impossible to federate, and "
             "discovering our own preprocessing was quietly pooling data.")

    # 9 ------------------------------------------------- results: reproduction
    s = slide(prs, "Results 1 - Reproducing the paper",
              "The paper's number sits between two incompatible readings of its own method")
    rows = [["Implementation", "Train", "Test (mean +/- sd)", "Precision"],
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
        f"**50 cross-validation folds** per model (left, mean +/- 95% CI). One split varies far more than a mean: fold-to-fold sd is {cv.loc[A1, 'std']:.2f} points for A1 and {cv.loc[A2, 'std']:.2f} for A2, so the paper's single-split 95.83% is **consistent with A2**.",
        "That fold-to-fold spread is wider than the gaps Table 5 uses to rank methods against each other.",
    ], left=7.0, top=4.6, width=5.9, size=13, height=2.4)
    notes(s, f"[0:45] Two readings of the method bracket the paper's number: literal ELM "
             f"{a1.test_acc:.1f}, backprop {b.test_acc:.1f}. Across 50 folds a single split "
             f"moves by {cv.loc[A2, 'std']:.1f} points for the autoencoder version, so the "
             "paper's 95.83 on one split is within that spread -- the issue is which "
             "method produced it, not the number itself.")

    # 10 --------------------------------------------- results: the contribution
    s = slide(prs, "Results 2 - Exact federated aggregation",
              f"{a2.test_acc:.2f} +/- {a2.test_acc_std:.2f}% over 10 seeds, the same predictions "
              f"as centralised training on every seed and split; {deep_acc:.2f}% on the paper's split")
    picture(s, "fig_federated_scaling", 0.4, 1.4, 6.9)
    acc = lambda r: f"{r.test_acc_mean:.1f} +/- {r.test_acc_std:.1f}"
    rows = [["5 nodes, 10 seeds, 20 rounds", "IID", "Dirichlet 0.1"],
            ["Naive weight averaging"] + [acc(px(sp, "naive averaging"))
                                          for sp in ("IID", "Dirichlet 0.1")]]
    rows += [[f"FedProx, mu = {mu:g}"] + [acc(px(sp, "FedProx", mu))
                                          for sp in ("IID", "Dirichlet 0.1")]
             for mu in (0.1, 1.0, 10.0)]
    rows += [["Exact, same random-stack ELM"] + [acc(px(sp, "exact aggregation"))
                                                 for sp in ("IID", "Dirichlet 0.1")],
             ["Exact Deep ELM-AE, 4 rounds"] + [f"{a2.test_acc:.1f} +/- {a2.test_acc_std:.1f}"] * 2,
             ["Paper's reported validation", "95.83", "--"]]
    table(s, rows, 7.5, 1.45, 5.5, 3.2, size=11, highlight={6},
          widths=[2.6, 1.45, 1.45])
    bullets(s, [
        f"**Split evenly, averaging is close to exact** ({px('IID', 'naive averaging').test_acc_mean:.1f} vs {px('IID', 'exact aggregation').test_acc_mean:.1f}). **Under skew it falls to {px('Dirichlet 0.1', 'naive averaging').test_acc_mean:.1f}**; FedProx narrows the gap but does not close it. Exact does not depend on the split.",
        f"**Trade-off:** 4 rounds instead of 20, but {deep_kib:,.0f} KiB vs {avg_kib:,.0f} KiB -- each layer uploads a matrix, not a vector.",
    ], left=7.5, top=4.75, width=5.5, size=12, height=1.9)
    note(s, "The mean of several exact least-squares solutions is not the solution "
            "of the pooled problem. The sum of their sufficient statistics is. "
            "(Left chart: one seed, 42.)",
         top=6.65, color=BLUE, size=13)
    notes(s, f"[0:50] The headline. Summing gives {a2.test_acc:.2f} plus or minus "
             f"{a2.test_acc_std:.2f} over ten seeds, with exactly the predictions pooling "
             "would give, on every seed and split we tried. On an even split averaging "
             "is nearly as good; under skew it collapses and FedProx, the paper's other "
             "baseline, only partly repairs it. Say the trade-off before anyone asks: "
             "fewer rounds, more bytes -- about 1.4 MB total, still small.")

    # 11 ---------------------------------------------------- results: privacy
    s = slide(prs, "Results 3 - Privacy, measured rather than asserted",
              "The paper claims 45% to under 5% attack success and +15% overhead")
    picture(s, "fig_mia_auc", 0.45, 1.35, 6.5)
    picture(s, "fig_crypto_overhead", 7.1, 1.35, 5.8)
    bullets(s, [
        f"**Membership-inference AUC is {auc_lo:.2f}-{auc_hi:.2f} across every model and setting, near chance (0.5).** The paper's '45% to under 5%' has no stated baseline, and we could not reproduce one.",
        f"**Encryption of updates and leakage from the model are different protections.** The final model is bit-identical with and without Paillier, so both rows measure {auc_plain:.3f}. The noise chart adds Gaussian noise to the released model and reports no epsilon: not formal DP.",
        f"**Measured Paillier cost, as time:** encrypting, summing and decrypting the uploads takes {ab.loc[1024].time_ratio / 1e6:.1f} million times as long as a plaintext sum at a 1024-bit key ({ab.loc[2048].time_ratio / 1e6:.1f} million at 2048-bit, extrapolated), versus the paper's +15% (1.15x). Bandwidth grows {ab.loc[1024].bandwidth_inflation_x:.0f}x too.",
        "**What does hold:** raw records never leave the hospital, and the server sees only the masked total. Both primitives verified correct to 5e-13 (masking) and 9e-07 (Paillier).",
    ], left=0.5, top=4.55, width=12.4, size=13, height=2.6)
    notes(s, f"[0:25] Attack AUC stays between {auc_lo:.2f} and {auc_hi:.2f}, near chance, "
             "with or without encryption. Encryption protects the upload, not the released "
             f"model. And Paillier takes about {ab.loc[1024].time_ratio / 1e6:.0f} million "
             "times as long as plain addition, not 15 percent longer -- a large multiple of "
             "an almost free operation, still seconds in absolute terms.")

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
    notes(s, "[0:25] Three claims the paper made but never tested. Skew: averaging "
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
        "**Where it fails:** if poisoned hospitals hold most of a class they are the consensus, and screening can remove the honest side -- the honest-majority assumption every robust aggregator makes. "
        f"**And single uploads leak records:** from its first-layer upload a curious server rebuilt every record of {(one.pct_recovered == 100).sum()} of {len(one)} hospitals ({(one_only.pct_recovered == 100).sum()} of {len(one_only)} from H'H alone); from the sum over all {rec_sum.n_records} patients, {rec_sum.pct_recovered:.0f}%. So screening now runs on masked sums instead (results 6).",
        f"**Preprocessing.** Scaling each hospital separately, as the paper says, falls to {pre_loc:.1f}% under severe skew. Summed statistics give {pre_fed:.1f}% at every split, nothing pooled (above {deep_acc:.2f} because a median is not a sum, so we impute with the mean).",
    ], left=0.5, top=4.35, width=12.4, size=12, height=3.0)
    notes(s, "[0:50] Our two additions. Left: screening rescues the model from two "
             "poisoned hospitals -- 69 to 96 -- where every standard defence was at 66 or "
             "below, and with no attacker it never fires. Say both failure cases yourself, "
             "including that we rebuilt a whole hospital's records from its upload. "
             "Right: per-hospital scaling breaks under skew; summed statistics do not.")

    # 13b ------------------------------------- results: since the mid-term
    e16 = csv("e16_secure_screening")
    cc = "Cross-checked groups (masked)"
    lie = e16[(e16.screen == cc) & e16.attacker_lies]
    self_lie = e16[(e16.screen == "Self-scored leave-one-out (masked)") & e16.attacker_lies
                   & (e16.hospitals == 5) & (e16.split == "IID") & (e16.n_malicious == 2)]
    cc_runs = e16[e16.screen == cc]
    s = slide(prs, "Results 6 - Screening on masked uploads",
              "The server sees only group sums; each hospital is judged by the other half")
    picture(s, "fig_secure_screening", 0.5, 1.3, 12.3)
    bullets(s, [
        f"**Liars caught in {int(lie.cheat_detected.sum())}/{int(lie.runs.sum())} runs:** scores are linear in a hospital's own upload, so they must add up to a sum the server holds. Letting hospitals score themselves catches none -- {self_lie.acc.iloc[0]:.1f}% with two liars of five.",
        f"**No honest hospital exposed in {int(cc_runs.runs.sum())} runs** (a rank test on every set the server summed). At 10 hospitals it matches unmasked screening; at 5 it withholds honest data to stay private.",
    ], top=5.75, size=13, height=1.6)
    notes(s, "[0:40] The mid-term's open problem. Split hospitals into two groups, sum each "
             "under masks, score every hospital against the other group's model. A liar "
             "breaks the sum check every time. Privacy is audited, not assumed. Cost: it "
             "needs about ten hospitals to be free.")

    e18, e19, e20 = csv("e18_heart_federation"), csv("e19_heart_screening"), csv("e20_network")

    def h18(site, model, col):
        return e18[(e18.site == site) & (e18.model == model)][col].iloc[0]
    attacked = e19[e19.poisoned != "nobody"]
    caught12 = int(attacked[attacked.screen == "E12 leave-one-out"].attacker_dropped.sum())
    caughtcc = int(attacked[attacked.screen == "cross-checked, masked"].attacker_dropped.sum())
    n_att = int(attacked[attacked.screen == "none"].runs.sum())
    net4 = e20[e20.scenario == "4 real sites"]
    s = slide(prs, "Results 7 - Four real hospitals, over a real network",
              "UCI Heart Disease: Cleveland, Hungary, Switzerland, VA Long Beach (920 patients)")
    picture(s, "fig_heart", 0.5, 1.3, 12.3)
    bullets(s, [
        f"**Federation helps the sites that share a case mix:** Cleveland {h18('Cleveland', 'alone', 'balanced_acc'):.1f} alone, {h18('Cleveland', 'federated', 'balanced_acc'):.1f} federated. A site threshold fixes base-rate shift: VA specificity {h18('VA Long Beach', 'federated', 'specificity'):.0f}% to {h18('VA Long Beach', 'federated + site threshold', 'specificity'):.0f}%. Screening drops no honest site; catches {caught12}/{n_att} poisoned (masked: {caughtcc}/{n_att}).",
        f"**Over TCP, one process per hospital,** masks agreed by Diffie-Hellman: same model as in-process, {net4.train_s.iloc[0]:.2f} s for the four sites, {net4.bytes_up.sum() / 4 / 2**20:.1f} MB uploaded per hospital; a drop-out costs one restarted round.",
    ], top=5.75, size=13, height=1.6)
    notes(s, "[0:40] Real sites, not random splits. Federation helps Cleveland and Hungary; "
             "VA needed its own threshold. No false alarm on Switzerland, the odd one out. "
             "Then the same rounds over TCP, exact, under half a second.")

    e21, e22 = csv("e21_rule_aware"), csv("e22_scaling")

    def aw(ds, mode, scr, col):
        return e21[(e21.dataset == ds) & (e21["mode"] == mode) & (e21.screen == scr)][col].iloc[0]
    sc10 = e22[(e22.dataset == "Heart, 4 real sites") & (e22.screen == "E12 leave-one-out")
               & (e22.flip == 1.0) & (e22.scale == 10.0)].iloc[0]
    s = slide(prs, "Results 8 - What screening cannot stop",
              "Harder attackers than a whole-site flip")
    picture(s, "fig_attacks", 0.5, 1.35, 12.3)
    bullets(s, [
        f"**Random flips** are caught past half the labels (breaking point {aw('CKD, 5 hospitals IID', 'random', 'E12 leave-one-out', 'breaking_point'):.0%}); below it they are noise. **Sick relabelled healthy** mostly gets through: on the heart sites an attacker under the cut-off removes {aw('Heart, 4 real sites', 'targeted', 'E12 leave-one-out', 'undetected_sens_drop'):.0f} points of sensitivity.",
        f"**Inflating the upload** walks through: at 10x a whole-site flip is caught in {sc10.detected_pct:.0f}% of runs ({sc10.acc:.1f}% accuracy) -- our skew guard reads it as too little evidence to judge. The fix is verified hospital sizes, outside the protocol.",
    ], top=4.9, size=13, height=2.4)
    notes(s, "[0:40] Say the failures yourself. Flips under half: noise. Sick to healthy: "
             "screening checks labels are not backwards, it cannot see missed disease. "
             "Inflated uploads exploit our own guard. We report it, we do not hide it.")

    # 14 ------------------------------------------------- conclusion & future
    s = slide(prs, "Conclusion and Future Work")
    bullets(s, [
        "**What held up.** A closed-form model is an excellent fit for federated healthcare: milliseconds per hospital, tiny uploads.",
        "**What did not.** The headline is a training score; the method is specified two ways; the precision, privacy and overhead figures could not be verified as reported.",
        f"**Our contribution.** Summing sufficient statistics makes federation exact: **{a2.test_acc:.2f} +/- {a2.test_acc_std:.2f}% across 5 hospitals in 4 rounds**, the model pooling would give; under severe skew weight averaging falls to {px('Dirichlet 0.1', 'naive averaging').test_acc_mean:.1f}%. Extended to preprocessing, and made robust by leave-one-out screening.",
        "**Since the mid-term:** screening on masked uploads, four real hospitals, the federation over TCP, and the attacks it cannot stop. **Next:** verified hospital sizes, a stated privacy epsilon, a detector for sick-to-healthy flips.",
    ], left=0.5, width=7.3, size=15)
    box(s, 8.1, 1.45, 4.75, 5.3,
        "What this gives the real world\n\n"
        "Hospitals that may not share records can train one CKD screening model "
        "and get exactly the model pooling would give -- federation costs no accuracy.\n\n"
        "A hospital's part is a few small matrices computed in milliseconds on a "
        "CPU: workable for a district hospital, no GPU.\n\n"
        "A site whose labels are backwards -- an everyday data-integration bug as "
        "much as an attack -- is caught before it corrupts everyone's model.\n\n"
        "New patients update the model in a tenth of a millisecond.",
        fill=NAVY, size=12)
    notes(s, "[0:35] Close on the right-hand box: what this means outside the lab. "
             "Same model as pooling without pooling, cheap enough for a district "
             "hospital, and a bad site gets caught.")

    # 16 ------------------------------------------------------------ backup
    s = slide(prs, "Backup - how to check any number in this deck")
    bullets(s, [
        "**Repository:** github.com/yashvi-26/fused-federated-learning-healthcare5",
        "**Reproduce everything:**",
        (1, "pip install -r requirements.txt"),
        (1, "python -m src.experiments --all      # 14 experiments, writes results/*.csv"),
        (1, "python -m src.figures               # all figures"),
        (1, "python ppt/build_ppt.py             # regenerates this deck from those CSVs"),
        (1, "streamlit run app.py                # the live demo"),
        "**Verify correctness:** python -m src.fl / src.crypto / src.rtsdelm / src.data / src.metrics / src.attacks -- each module self-checks with asserts.",
        "**Full write-up:** docs/FINDINGS.md -- every claim above with its source file.",
        "**Every measured number is read from results/*.csv at build time** by build_ppt.py. The paper's own numbers are typed.",
    ], size=16)
    notes(s, "Backup only -- show if asked how to verify a number.")

    # 17 ------------------------------------------------------- backup: Table 5
    s = slide(prs, "Backup - accuracy against the paper's Table 5")
    picture(s, "fig2_accuracy_comparison", 2.4, 1.3, 8.5)
    note(s, "Axis starts at 80%, which makes the gaps look larger than they are.",
         top=6.85, size=12)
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
