
import pytest

from app.engines.handover.ping_pong_detector import (
    PingPongDetector
)


def test_out_of_order_timestamp_is_rejected():

    detector = PingPongDetector()

    detector.record_handover(
        "UE-001", "BS-001", "BS-002", 2000.0
    )

    with pytest.raises(
        ValueError,
        match="chronological"
    ):
        detector.record_handover(
            "UE-001", "BS-002", "BS-001", 1500.0
        )

    history = detector.get_history("UE-001")

    assert len(history) == 1
    assert history[0].timestamp_ms == 2000.0


def test_equal_timestamps_are_allowed():

    detector = PingPongDetector()

    detector.record_handover(
        "UE-001", "BS-001", "BS-002", 2000.0
    )

    detector.record_handover(
        "UE-001", "BS-002", "BS-001", 2000.0
    )

    assert detector.detect("UE-001", 2000.0) is True


def test_different_devices_have_independent_chronology():

    detector = PingPongDetector()

    detector.record_handover(
        "UE-001", "BS-001", "BS-002", 2000.0
    )

    # UE-002 için daha eski timestamp geçerli.
    detector.record_handover(
        "UE-002", "BS-001", "BS-002", 500.0
    )

    assert len(detector.get_history("UE-001")) == 1
    assert len(detector.get_history("UE-002")) == 1


def test_nan_timestamp_is_rejected():

    detector = PingPongDetector()

    with pytest.raises(ValueError):
        detector.record_handover(
            "UE-001", "BS-001", "BS-002", float("nan")
        )


def test_infinite_timestamp_is_rejected():

    detector = PingPongDetector()

    with pytest.raises(ValueError):
        detector.record_handover(
            "UE-001", "BS-001", "BS-002", float("inf")
        )


def test_nan_time_window_is_rejected():

    with pytest.raises(ValueError):
        PingPongDetector(time_window_ms=float("nan"))
