"""Tests for standalone CongestionClassifier."""

from src.serving.congestion import CongestionClassifier


def test_congestion_classification_and_unknown_sensor():
    ref = {
        "threshold_version": "v1-test",
        "basis": "dataset-relative, not an official traffic standard",
        "thresholds": {
            "severe_max_ratio": 0.40,
            "high_max_ratio": 0.65,
            "moderate_max_ratio": 0.85,
        },
        "sensor_free_flow_speed": {"s1": 60.0},
    }
    clf = CongestionClassifier(ref)
    assert clf.classify("s1", 58.0)["category"] == "low"
    assert clf.classify("s1", 45.0)["category"] == "moderate"
    assert clf.classify("s1", 30.0)["category"] == "high"
    assert clf.classify("s1", 15.0)["category"] == "severe"
    assert clf.classify("s1", 15.0)["basis"] == "dataset-relative, not an official traffic standard"
    assert clf.classify("s1", 15.0)["threshold_version"] == "v1-test"

    unknown = clf.classify("unknown", 50.0)
    assert unknown["category"] is None
    assert "No training free-flow speed reference" in unknown["reason"]
