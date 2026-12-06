import json

import pytest

import arm_tracking
import gesture_accuracy
import jitter
import latency
from gesturearm import cli
from gesturearm.metrics import gesture_accuracy as acc_fn
from gesturearm.metrics import jitter_px, xcorr_lag_ms
from gesturearm.telemetry import read_log

import numpy as np


@pytest.fixture
def synthetic_log(tmp_path):
    path = tmp_path / "synthetic.jsonl"
    assert cli.main(["--synthetic", "--headless", "--log", str(path), "--snapshot", str(tmp_path / "v.png")]) == 0
    return path


def test_synthetic_headless_run_follows_the_script(synthetic_log, tmp_path):
    meta, recs = read_log(synthetic_log)
    assert meta["mode"] == "simulation" and meta["source"] == "synthetic"
    events = [e for r in recs for e in r["events"]]
    assert events == ["clutch_engaged", "clutch_released", "clutch_engaged", "two_hands_stop"]
    assert recs[-1]["state"] == "stopped"
    assert (tmp_path / "v.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_replay_reproduces_the_same_commands(synthetic_log, tmp_path):
    again = tmp_path / "again.jsonl"
    assert cli.main(["--replay", str(synthetic_log), "--headless", "--log", str(again)]) == 0
    _, a = read_log(synthetic_log)
    _, b = read_log(again)
    # Landmarks are stored rounded to 1e-6, so allow a tiny numerical difference.
    assert len(a) == len(b)
    assert np.allclose([r["command"] for r in a], [r["command"] for r in b], atol=0.01)
    assert [r["state"] for r in a] == [r["state"] for r in b]


def test_real_flag_refuses_replay_and_synthetic(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("real arm must not be constructed")

    monkeypatch.setattr("gesturearm.arms.xarm_real.XArmReal.__init__", boom)
    assert cli.main(["--real", "--synthetic", "--headless"]) == 2


def test_real_flag_without_typed_confirmation_does_nothing(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("real arm must not be constructed")

    monkeypatch.setattr("gesturearm.arms.xarm_real.XArmReal.__init__", boom)
    monkeypatch.setattr("builtins.input", lambda *_: "yes")  # anything but 'move'
    assert cli.main(["--real", "--headless"]) == 1


def test_eval_scripts_run_on_synthetic_fixture(synthetic_log, capsys):
    for mod in (latency, jitter, gesture_accuracy, arm_tracking):
        assert mod.main([str(synthetic_log), "--json"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert "SYNTHETIC" in out["source"]  # never mistaken for a real result


def test_jitter_metric_on_known_noise():
    rng = np.random.default_rng(0)
    xy = 0.5 + rng.normal(0, 0.001, size=(5000, 2))  # 1.28 px x, 0.72 px y
    assert jitter_px(xy, 1280, 720) == pytest.approx(np.hypot(1.28, 0.72), rel=0.05)


def test_xcorr_lag_recovers_a_known_delay():
    t = np.arange(0, 5, 1 / 30)
    a = np.sin(2 * np.pi * 0.7 * t)
    b = np.sin(2 * np.pi * 0.7 * (t - 0.1))  # b lags a by 100 ms
    assert xcorr_lag_ms(t, a, b) == pytest.approx(100, abs=34)


def test_gesture_accuracy_metric():
    recs = [{"t": i / 30, "label": "open", "n_hands": 1, "gesture": "open"} for i in range(9)]
    recs.append({"t": 0.3, "label": "open", "n_hands": 1, "gesture": "fist"})
    recs.append({"t": 0.33, "label": "open", "n_hands": 0, "gesture": "none"})
    m = acc_fn(recs)
    assert m["accuracy"] == pytest.approx(0.9)
    assert m["detection_rate"] == pytest.approx(10 / 11)
