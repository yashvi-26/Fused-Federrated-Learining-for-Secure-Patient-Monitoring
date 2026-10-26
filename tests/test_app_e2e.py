"""End-to-end Playwright tests for the Streamlit demo.

    pytest tests/                      # starts `streamlit run app.py` itself
    APP_URL=https://... pytest tests/  # or point at a deployed copy
"""
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 60_000
expect.set_options(timeout=TIMEOUT)


@pytest.fixture(scope="session")
def app_url():
    if os.environ.get("APP_URL"):
        yield os.environ["APP_URL"]
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless=true",
         f"--server.port={port}", "--browser.gatherUsageStats=false"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            urllib.request.urlopen(url + "/_stcore/health", timeout=1)
            break
        except OSError:
            time.sleep(0.5)
    else:
        proc.kill()
        pytest.fail("streamlit did not start")
    yield url
    proc.kill()


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.fixture
def page(browser, app_url):
    """Fresh session per test, so session_state never leaks between tests."""
    ctx = browser.new_context(viewport={"width": 1600, "height": 1200})
    pg = ctx.new_page()
    pg.set_default_timeout(TIMEOUT)
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(app_url)
    expect(pg.get_by_role("heading", name=re.compile("Fused Federated"))).to_be_visible()
    yield pg
    assert pg.locator('[data-testid="stException"]').count() == 0, \
        pg.locator('[data-testid="stException"]').first.inner_text()
    assert not errors, errors
    ctx.close()


# ------------------------------------------------------------------ helpers

def tab(page, name):
    page.get_by_role("tab", name=name).click()
    return page.get_by_role("tabpanel", name=name)


def set_slider(panel, label, presses, key):
    thumb = panel.locator('[data-testid="stSlider"]').filter(has_text=label) \
                 .get_by_role("slider")
    thumb.focus()
    for _ in range(presses):
        thumb.press(key)
    settle(panel.page)


def settle(page):
    """Wait for the rerun the last interaction triggered to finish."""
    page.wait_for_timeout(300)
    expect(page.locator('[data-testid="stStatusWidget"]')).to_have_count(0, timeout=TIMEOUT)


def click(panel, text):
    panel.get_by_text(text, exact=False).first.click()
    settle(panel.page)


def metric(panel, label):
    m = panel.locator('[data-testid="stMetric"]').filter(has_text=label)
    return m.locator('[data-testid="stMetricValue"]')


def train(panel):
    panel.get_by_role("button", name="Run federated training").click()
    expect(metric(panel, "Validation accuracy")).to_be_visible(timeout=TIMEOUT)
    settle(panel.page)


def hospital_rows(panel):
    # st.dataframe is a canvas grid; its accessible grid exposes the row count.
    grid = panel.locator('[data-testid="stDataFrame"]').first
    return int(grid.locator("table[aria-rowcount]").get_attribute("aria-rowcount")) - 1


# ------------------------------------------------------------- page / tabs

def test_loads_with_three_tabs(page):
    for name in ("Federated round", "Privacy", "Patient screening"):
        expect(page.get_by_role("tab", name=name)).to_be_visible()


# --------------------------------------------------------- federated round

def test_exact_default_matches_centralised(page):
    p = tab(page, "Federated round")
    train(p)
    expect(metric(p, "Validation accuracy")).to_have_text("99.17%")
    expect(metric(p, "Rounds")).to_have_text("4")
    expect(p.get_by_text("reconstructs the centralised model")).to_be_visible()
    expect(p.get_by_text("Screening ran and excluded nobody")).to_be_visible()


def test_naive_averaging_shows_chart_and_warning(page):
    p = tab(page, "Federated round")
    click(p, "Naive weight averaging")
    train(p)
    expect(metric(p, "Rounds")).to_have_text("20")
    expect(p.get_by_text("Weight averaging never recovers")).to_be_visible()
    expect(p.locator('[data-testid="stVegaLiteChart"]')).to_be_visible()
    acc = float(metric(p, "Validation accuracy").inner_text().rstrip("%"))
    assert acc < 99.17


def test_screen_checkbox_disabled_for_naive(page):
    p = tab(page, "Federated round")
    box = p.get_by_role("checkbox", name=re.compile("Screen uploads"))
    expect(box).to_be_enabled()
    click(p, "Naive weight averaging")
    expect(box).to_be_disabled()


@pytest.mark.parametrize("n_nodes", [2, 3, 4, 5])
def test_node_slider_updates_table_and_stays_exact(page, n_nodes):
    p = tab(page, "Federated round")
    set_slider(p, "Hospital nodes", 5 - n_nodes, "ArrowLeft")
    assert hospital_rows(p) == n_nodes
    train(p)
    expect(metric(p, "Validation accuracy")).to_have_text("99.17%")


def test_attack_is_screened_out(page):
    p = tab(page, "Federated round")
    click(p, "uploads flipped labels")
    train(p)
    expect(p.get_by_text("Screening excluded Hospital A")).to_be_visible()


def test_attack_without_screening_warns(page):
    p = tab(page, "Federated round")
    click(p, "uploads flipped labels")
    click(p, "Screen uploads before summing")
    train(p)
    expect(p.get_by_text("went straight into the sum")).to_be_visible()


def test_masked_screening_honest_stays_exact(page):
    p = tab(page, "Federated round")
    click(p, "Mask uploads while screening")
    train(p)
    expect(metric(p, "Validation accuracy")).to_have_text("99.17%")
    expect(p.get_by_text("Masked: the server saw only sums")).to_be_visible()


def test_masked_screening_excludes_attacker(page):
    p = tab(page, "Federated round")
    click(p, "uploads flipped labels")
    click(p, "Mask uploads while screening")
    train(p)
    expect(p.get_by_text("Screening excluded Hospital A")).to_be_visible()
    expect(metric(p, "Validation accuracy")).to_have_text("99.17%")


def test_masked_screening_four_nodes_withholds_partner(page):
    """Groups of 2: dropping A would publish its partner's upload, so C sits out."""
    p = tab(page, "Federated round")
    set_slider(p, "Hospital nodes", 1, "ArrowLeft")
    click(p, "uploads flipped labels")
    click(p, "Mask uploads while screening")
    train(p)
    expect(p.get_by_text("Screening excluded Hospital A")).to_be_visible()
    expect(p.get_by_text("Hospital C left out unblamed")).to_be_visible()


def test_masked_screening_three_nodes_refuses_to_screen(page):
    p = tab(page, "Federated round")
    set_slider(p, "Hospital nodes", 2, "ArrowLeft")
    click(p, "uploads flipped labels")
    click(p, "Mask uploads while screening")
    train(p)
    expect(p.get_by_text("Masked screening needs at least 4 hospitals")).to_be_visible()


def test_two_nodes_attack_screen_on_does_not_say_turn_screening_on(page):
    """Regression: screening needs 3+ hospitals; the old message blamed the user."""
    p = tab(page, "Federated round")
    set_slider(p, "Hospital nodes", 3, "ArrowLeft")
    click(p, "uploads flipped labels")
    train(p)
    expect(p.get_by_text("Screening could not overrule Hospital A")).to_be_visible()
    expect(p.get_by_text("Turn screening on")).to_have_count(0)


@pytest.mark.parametrize("skew_presses", [1, 2])
@pytest.mark.parametrize("n_nodes", [3, 4, 5])
def test_skew_honest_federation_never_loses_hospitals(page, n_nodes, skew_presses):
    """Regression: under label skew screening dropped honest hospitals (98 -> 38%)."""
    p = tab(page, "Federated round")
    set_slider(p, "Hospital nodes", 5 - n_nodes, "ArrowLeft")
    set_slider(p, "Data distribution", skew_presses, "ArrowRight")
    train(p)
    expect(metric(p, "Validation accuracy")).to_have_text("99.17%")
    expect(p.get_by_text("Screening excluded")).to_have_count(0)


def test_results_message_matches_progress_semantics(page):
    """After a naive run, switching back to exact and rerunning replaces the chart."""
    p = tab(page, "Federated round")
    click(p, "Naive weight averaging")
    train(p)
    click(p, "Exact sufficient statistics")
    train(p)
    expect(p.locator('[data-testid="stVegaLiteChart"]')).to_have_count(0)
    expect(metric(p, "Validation accuracy")).to_have_text("99.17%")


# ----------------------------------------------------------------- privacy

@pytest.mark.parametrize("scheme,note", [
    ("Nothing (plaintext)", "server sees every raw update"),
    ("Pairwise additive masking", "masks cancel"),
    ("Paillier homomorphic encryption", "without ever decrypting"),
])
def test_privacy_schemes_are_lossless(page, scheme, note):
    p = tab(page, "Privacy")
    click(p, scheme)
    p.get_by_role("button", name="Aggregate and attack").click()
    expect(p.get_by_text(note)).to_be_visible(timeout=120_000)
    settle(page)
    err = float(metric(p, "Reconstruction error").inner_text())
    assert err < 1e-5
    auc = float(metric(p, "Membership-inference AUC").inner_text())
    assert 0.0 <= auc <= 1.0


def test_privacy_follows_node_count_from_tab1(page):
    p1 = tab(page, "Federated round")
    set_slider(p1, "Hospital nodes", 3, "ArrowLeft")
    p = tab(page, "Privacy")
    p.get_by_role("button", name="Aggregate and attack").click()
    expect(metric(p, "Reconstruction error")).to_be_visible()


# ------------------------------------------------------- patient screening

def test_screen_default_patient(page):
    p = tab(page, "Patient screening")
    p.get_by_role("button", name="Screen patient").click()
    expect(metric(p, "Prediction")).to_have_text(re.compile("^(CKD|Healthy)$"))
    expect(p.get_by_text("model score for CKD")).to_be_visible()


def _fill(p, name, value):
    box = p.get_by_label(name, exact=True)
    box.fill(str(value))
    box.press("Enter")
    settle(p.page)


def test_screen_textbook_ckd_patient(page):
    p = tab(page, "Patient screening")
    for name, v in {"sc": 8.0, "hemo": 7.0, "bu": 150, "sg": 1.005, "al": 4}.items():
        _fill(p, name, v)
    for c in ("htn = yes", "dm = yes", "pe = yes", "ane = yes", "appet = poor"):
        click(p, c)
    p.get_by_role("button", name="Screen patient").click()
    expect(metric(p, "Prediction")).to_have_text("CKD")


def test_screen_textbook_healthy_patient(page):
    p = tab(page, "Patient screening")
    for name, v in {"sc": 0.8, "hemo": 15.5, "bu": 30, "sg": 1.025, "al": 0,
                    "su": 0, "pcv": 46, "rbcc": 5.2}.items():
        _fill(p, name, v)
    p.get_by_role("button", name="Screen patient").click()
    expect(metric(p, "Prediction")).to_have_text("Healthy")


def test_screen_extreme_inputs_do_not_crash(page):
    p = tab(page, "Patient screening")
    for name in ("age", "bgr", "sod", "wbcc"):
        _fill(p, name, 1e6)
    p.get_by_role("button", name="Screen patient").click()
    expect(metric(p, "Prediction")).to_be_visible()


def test_screening_uses_model_trained_in_tab1(page):
    """A poisoned, unscreened global model must reach the bedside tab."""
    p1 = tab(page, "Federated round")
    set_slider(p1, "Hospital nodes", 3, "ArrowLeft")
    click(p1, "uploads flipped labels")
    click(p1, "Screen uploads before summing")
    train(p1)
    poisoned = float(metric(p1, "Validation accuracy").inner_text().rstrip("%"))
    assert poisoned < 70
    p = tab(page, "Patient screening")
    p.get_by_role("button", name="Screen patient").click()
    expect(metric(p, "Prediction")).to_be_visible()


# ------------------------------------------------------- round 2: harder flows

def test_sessions_are_isolated(browser, app_url, page):
    """One user's poisoned model must never reach another user's bedside tab."""
    p1 = tab(page, "Federated round")
    set_slider(p1, "Hospital nodes", 3, "ArrowLeft")
    click(p1, "uploads flipped labels")
    click(p1, "Screen uploads before summing")
    train(p1)
    other = browser.new_context().new_page()
    other.set_default_timeout(TIMEOUT)
    other.goto(app_url)
    p2 = tab(other, "Patient screening")
    for name, v in {"sc": 8.0, "hemo": 7.0, "bu": 150, "sg": 1.005, "al": 4}.items():
        _fill(p2, name, v)
    p2.get_by_role("button", name="Screen patient").click()
    expect(metric(p2, "Prediction")).to_have_text("CKD")
    other.context.close()


def test_training_is_deterministic(page):
    p = tab(page, "Federated round")
    set_slider(p, "Data distribution", 2, "ArrowRight")
    click(p, "uploads flipped labels")
    train(p)
    first = metric(p, "Validation accuracy").inner_text()
    train(p)
    assert metric(p, "Validation accuracy").inner_text() == first


def test_double_click_run_does_not_crash(page):
    p = tab(page, "Federated round")
    p.get_by_role("button", name="Run federated training").dblclick()
    expect(metric(p, "Validation accuracy")).to_have_text("99.17%")
    settle(page)


def test_paillier_2048_bit_key(page):
    p = tab(page, "Privacy")
    click(p, "Paillier homomorphic encryption")
    set_slider(p, "Paillier key size", 1, "ArrowRight")
    p.get_by_role("button", name="Aggregate and attack").click()
    expect(p.get_by_text("without ever decrypting")).to_be_visible(timeout=300_000)
    settle(page)
    assert float(metric(p, "Reconstruction error").inner_text()) < 1e-5


def test_screen_zero_and_negative_inputs(page):
    p = tab(page, "Patient screening")
    for name in ("age", "bp", "sc", "hemo"):
        _fill(p, name, 0)
    _fill(p, "pot", -5)
    p.get_by_role("button", name="Screen patient").click()
    expect(metric(p, "Prediction")).to_have_text(re.compile("^(CKD|Healthy)$"))


def test_full_demo_flow_in_one_session(page):
    """The presentation path: train, attack, screen out, encrypt, screen a patient."""
    p1 = tab(page, "Federated round")
    train(p1)
    click(p1, "uploads flipped labels")
    train(p1)
    expect(p1.get_by_text("Screening excluded Hospital A")).to_be_visible()
    p2 = tab(page, "Privacy")
    click(p2, "Pairwise additive masking")
    p2.get_by_role("button", name="Aggregate and attack").click()
    expect(p2.get_by_text("masks cancel")).to_be_visible()
    settle(page)
    p3 = tab(page, "Patient screening")
    p3.get_by_role("button", name="Screen patient").click()
    expect(metric(p3, "Prediction")).to_be_visible()


# ------------------------------------------------- round 3: state and devices

def test_bedside_names_default_model(page):
    p = tab(page, "Patient screening")
    expect(p.get_by_text("centralised Deep ELM (no federated run yet)")).to_be_visible()


def test_bedside_names_trained_model(page):
    p1 = tab(page, "Federated round")
    set_slider(p1, "Hospital nodes", 1, "ArrowLeft")
    train(p1)
    p = tab(page, "Patient screening")
    expect(p.get_by_text(re.compile("exact sufficient statistics, 4 hospitals.*99.17%"))) \
        .to_be_visible()


def test_bedside_warns_after_poisoned_run(page):
    """Regression: a poisoned global model reached the bedside with no warning."""
    p1 = tab(page, "Federated round")
    set_slider(p1, "Hospital nodes", 3, "ArrowLeft")
    click(p1, "uploads flipped labels")
    click(p1, "Screen uploads before summing")
    train(p1)
    p = tab(page, "Patient screening")
    expect(p.get_by_text("Predictions here are unreliable")).to_be_visible()
    expect(p.get_by_text(re.compile("Hospital A poisoned"))).to_be_visible()


def test_bedside_warning_clears_after_clean_retrain(page):
    p1 = tab(page, "Federated round")
    click(p1, "uploads flipped labels")
    click(p1, "Screen uploads before summing")
    train(p1)
    click(p1, "uploads flipped labels")
    train(p1)
    p = tab(page, "Patient screening")
    expect(p.get_by_text("Predictions here are unreliable")).to_have_count(0)


def test_skewed_attacker_is_still_judged(page):
    """3 hospitals, severe skew: Hospital A holds all 174 CKD cases. Flipped, it
    reports 174 healthy ones, which the others hold plenty of, so it is judged and
    excluded (37.50% unscreened -> 77.50%; nobody else holds CKD cases)."""
    p = tab(page, "Federated round")
    set_slider(p, "Hospital nodes", 2, "ArrowLeft")
    set_slider(p, "Data distribution", 2, "ArrowRight")
    click(p, "uploads flipped labels")
    train(p)
    expect(p.get_by_text("Screening excluded Hospital A")).to_be_visible()
    expect(metric(p, "Validation accuracy")).to_have_text("77.50%")
    expect(p.get_by_text("could not overrule")).to_have_count(0)


def test_reload_resets_session(page):
    p1 = tab(page, "Federated round")
    click(p1, "uploads flipped labels")
    click(p1, "Screen uploads before summing")
    train(p1)
    page.reload()
    expect(page.get_by_role("heading", name=re.compile("Fused Federated"))).to_be_visible()
    p = tab(page, "Patient screening")
    expect(p.get_by_text("no federated run yet")).to_be_visible()


def test_changing_settings_mid_training_does_not_crash(page):
    p = tab(page, "Federated round")
    click(p, "Naive weight averaging")
    p.get_by_role("button", name="Run federated training").click()
    page.wait_for_timeout(200)
    set_slider(p, "Hospital nodes", 2, "ArrowLeft")
    assert hospital_rows(p) == 3
    train(p)
    expect(metric(p, "Rounds")).to_have_text("20")


def test_keyboard_only_training(page):
    p = tab(page, "Federated round")
    p.get_by_role("button", name="Run federated training").focus()
    page.keyboard.press("Enter")
    expect(metric(p, "Validation accuracy")).to_have_text("99.17%")
    settle(page)


def test_phone_viewport_full_flow(browser, app_url):
    ctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True,
                              has_touch=True)
    pg = ctx.new_page()
    pg.set_default_timeout(TIMEOUT)
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(app_url)
    p = tab(pg, "Federated round")
    train(p)
    expect(metric(p, "Validation accuracy")).to_have_text("99.17%")
    p3 = tab(pg, "Patient screening")
    p3.get_by_role("button", name="Screen patient").click()
    expect(metric(p3, "Prediction")).to_be_visible()
    assert pg.locator('[data-testid="stException"]').count() == 0
    assert not errors, errors
    ctx.close()


def test_results_never_show_for_settings_they_were_not_run_with(page):
    """Old metrics must not stay on screen after the inputs change."""
    p = tab(page, "Federated round")
    train(p)
    set_slider(p, "Hospital nodes", 3, "ArrowLeft")
    expect(metric(p, "Validation accuracy")).to_have_count(0)


def test_concurrent_users_get_independent_results(browser, app_url, page):
    """Two sessions train at once with different settings; the shared cache must not mix them."""
    other = browser.new_context(viewport={"width": 1600, "height": 1200}).new_page()
    other.set_default_timeout(TIMEOUT)
    other.goto(app_url)
    pa, pb = tab(page, "Federated round"), tab(other, "Federated round")
    click(pb, "Naive weight averaging")
    pa.get_by_role("button", name="Run federated training").click()
    pb.get_by_role("button", name="Run federated training").click()
    expect(metric(pa, "Rounds")).to_have_text("4")
    expect(metric(pb, "Rounds")).to_have_text("20")
    expect(metric(pa, "Validation accuracy")).to_have_text("99.17%")
    settle(page)
    settle(other)
    other.context.close()
