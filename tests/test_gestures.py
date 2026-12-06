import numpy as np

from gesturearm.config import GestureConfig
from gesturearm.gestures import Gesture, GestureClassifier, finger_ratios
from gesturearm.synthetic import make_hand


def classify_n(clf, hand, n):
    g = None
    for _ in range(n):
        g = clf.update(hand)
    return g


def test_open_and_fist_after_confirm_frames():
    clf = GestureClassifier(GestureConfig(confirm_frames=4))
    open_hand = make_hand(curl=0.0)
    assert classify_n(clf, open_hand, 3) == Gesture.NONE   # not yet confirmed
    assert clf.update(open_hand) == Gesture.OPEN
    assert classify_n(clf, make_hand(curl=1.0), 4) == Gesture.FIST


def test_ratio_is_rotation_and_scale_invariant():
    base = finger_ratios(make_hand(curl=0.0))
    for hand in (make_hand(curl=0.0, roll_deg=90), make_hand(curl=0.0, scale=0.2, center=(0.3, 0.7))):
        for k, v in finger_ratios(hand).items():
            assert abs(v - base[k]) < 1e-9


def test_open_detected_when_hand_is_sideways():
    # The 2024 code compared tip.y < pip.y, which fails for a sideways hand.
    clf = GestureClassifier(GestureConfig(confirm_frames=1))
    assert clf.update(make_hand(curl=0.0, roll_deg=90)) == Gesture.OPEN


def test_hysteresis_band_prevents_flicker():
    cfg = GestureConfig(extend_on=1.55, extend_off=1.30, confirm_frames=1)
    clf = GestureClassifier(cfg)
    clf.update(make_hand(curl=0.0))
    assert clf.stable == Gesture.OPEN
    # Curl values whose ratios sit inside the band (~1.35-1.5): a single
    # threshold at 1.42 would flip on every frame; hysteresis keeps OPEN.
    inside = [0.32, 0.37, 0.33, 0.36, 0.34, 0.37]
    for c in inside:
        r = np.mean(list(finger_ratios(make_hand(curl=c)).values()))
        assert cfg.extend_off < r < cfg.extend_on
        assert clf.update(make_hand(curl=c)) == Gesture.OPEN
    # Crossing below extend_off is needed to become a fist.
    assert clf.update(make_hand(curl=1.0)) == Gesture.FIST
    for c in inside:
        assert clf.update(make_hand(curl=c)) == Gesture.FIST


def test_debounce_ignores_short_glitches():
    clf = GestureClassifier(GestureConfig(confirm_frames=4))
    classify_n(clf, make_hand(curl=0.0), 4)
    # Three fist frames are not enough...
    classify_n(clf, make_hand(curl=1.0), 3)
    assert clf.stable == Gesture.OPEN
    # ...and an open frame in between restarts the count.
    clf.update(make_hand(curl=0.0))
    classify_n(clf, make_hand(curl=1.0), 3)
    assert clf.stable == Gesture.OPEN
    clf.update(make_hand(curl=1.0))
    assert clf.stable == Gesture.FIST


def test_no_hand_resets_to_none():
    clf = GestureClassifier(GestureConfig(confirm_frames=1))
    clf.update(make_hand())
    assert clf.update(None) == Gesture.NONE
    assert clf.raw == Gesture.NONE


def test_noisy_open_hand_stays_open():
    rng = np.random.default_rng(3)
    clf = GestureClassifier(GestureConfig())
    out = [clf.update(make_hand(curl=0.0, noise=0.003, rng=rng)) for _ in range(120)]
    assert out[-1] == Gesture.OPEN and out[10:].count(Gesture.OPEN) == len(out[10:])
