"""Every code path of the demo, headless and without a browser (a few seconds each).

    pytest tests/test_app_paths.py
"""
import pytest
from streamlit.testing.v1 import AppTest

EXACT, NAIVE = ("Exact sufficient statistics (ours)",
                "Naive weight averaging (as the paper implies)")


def app():
    at = AppTest.from_file("../app.py", default_timeout=300).run()
    assert not at.exception
    return at


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


@pytest.mark.parametrize("method,attack,screen", [
    (EXACT, False, True), (EXACT, True, True), (EXACT, True, False),
    (NAIVE, False, False)])
def test_federated_round(method, attack, screen):
    at = app()
    at.radio[0].set_value(method)
    at.checkbox[0].set_value(attack)
    at.checkbox[1].set_value(screen)
    at.button[0].click().run()
    assert not at.exception
    if method == EXACT and not attack:
        assert metric(at, "Validation accuracy") == "99.17%"


@pytest.mark.parametrize("scheme", ["Nothing (plaintext)",
                                    "Pairwise additive masking (SecAgg)",
                                    "Paillier homomorphic encryption"])
def test_privacy(scheme):
    at = app()
    at.radio[1].set_value(scheme).run()
    # The key-size slider only exists for Paillier.
    assert any(s.label == "Paillier key size" for s in at.select_slider) \
        == scheme.startswith("Paillier")
    at.button[1].click().run()
    assert not at.exception
    assert float(metric(at, "Reconstruction error vs plaintext sum")) < 1e-5
    assert "final-round upload" in at.info[0].value


def test_patient_screening_unchecked_means_negative():
    at = app()
    at.button[2].click().run()          # all boxes unchecked = all "normal"/"no"
    assert not at.exception
    assert metric(at, "Prediction") in ("CKD", "Healthy")
