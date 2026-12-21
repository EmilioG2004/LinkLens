"""Check identity, score parity and bounded offline execution.

AI attribution: OpenAI Codex assisted with these tests.
"""

import json
import platform
import shutil
import socket

import pytest

from src.classifiers import TfidfClassifier
from src.experiments import pilot_benchmark as pilot
from src.services.bootstrap import load_url_predictors


@pytest.mark.skipif(platform.system() not in {"Darwin", "Linux"}, reason="RSS units")
def test_serving_score_matches_direct_reference_offline(monkeypatch):
    def deny_network(*args, **kwargs):
        pytest.fail("Offline scoring attempted network access")

    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    monkeypatch.setattr(socket, "socket", deny_network)
    report = pilot.run_pilot_benchmark(iterations=6)
    direct = TfidfClassifier.load(pilot.CHECKPOINT_DIR / f"{pilot.MODEL}.joblib")
    reference = direct.predict_scores([pilot.REFERENCE_URL])[0]
    assert report["bundle"]["model"] == direct.model_name
    assert report["bundle"]["observed_score"] == pytest.approx(reference, abs=pilot.TOLERANCE)
    timings = report["warm_validation_and_scoring"]
    assert timings["requests"] == 6
    assert 0 <= timings["p50_ms"] <= timings["p95_ms"]
    assert report["dns_comparison"] is None
    assert pilot.REFERENCE_URL not in json.dumps(report, allow_nan=False)

    monkeypatch.setattr(pilot, "REFERENCE_SCORE", reference + 0.01)
    with pytest.raises(ValueError, match="score differs"):
        pilot.run_pilot_benchmark(iterations=1)


def test_benchmark_rejects_actual_loader_fallback(tmp_path):
    for name in ("manifest.json", "majority_baseline.joblib"):
        shutil.copyfile(pilot.CHECKPOINT_DIR / name, tmp_path / name)
    fallback = load_url_predictors(pilot.PROJECT_ROOT, tmp_path, use_pointer=False)
    assert fallback.recommended_model == "majority_baseline"
    with pytest.raises(ValueError, match="fallback is forbidden"):
        pilot._verified_predictor(tmp_path)


@pytest.mark.parametrize("count", [0, 2_001])
def test_benchmark_request_limit(count):
    with pytest.raises(ValueError, match="requests"):
        pilot.run_pilot_benchmark(count)
