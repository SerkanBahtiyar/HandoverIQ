
import pytest

from app.engines.handover.ping_pong_detector import (
    PingPongDetector
)


def test_ping_pong_time_window_boundary():

    detector = PingPongDetector(time_window_ms=3000.0)

    detector.record_handover(
        "UE-001", "BS-001", "BS-002", 1000.0
    )

    detector.record_handover(
        "UE-001", "BS-002", "BS-001", 4000.0
    )

    # Tam 3000 ms: pencere dahilinde.
    assert detector.detect("UE-001", 4000.0) is True


def test_ping_pong_outside_time_window():

    detector = PingPongDetector(time_window_ms=3000.0)

    detector.record_handover(
        "UE-001", "BS-001", "BS-002", 1000.0
    )

    detector.record_handover(
        "UE-001", "BS-002", "BS-001", 4000.1
    )

    # 3000 ms üzeri: ilk olay temizlenmeli.
    assert detector.detect("UE-001", 4000.1) is False

    assert len(detector.get_history("UE-001")) == 1


def test_ping_pong_device_isolation():

    detector = PingPongDetector()

    detector.record_handover(
        "UE-001", "BS-001", "BS-002", 1000.0
    )

    detector.record_handover(
        "UE-002", "BS-002", "BS-001", 1500.0
    )

    assert detector.detect("UE-001", 1500.0) is False
    assert detector.detect("UE-002", 1500.0) is False


def test_non_reverse_handover_is_not_ping_pong():

    detector = PingPongDetector()

    detector.record_handover(
        "UE-001", "BS-001", "BS-002", 1000.0
    )

    detector.record_handover(
        "UE-001", "BS-002", "BS-003", 2000.0
    )

    assert detector.detect("UE-001", 2000.0) is False


def test_expired_history_is_removed():

    detector = PingPongDetector(time_window_ms=3000.0)

    detector.record_handover(
        "UE-001", "BS-001", "BS-002", 1000.0
    )

    detector.record_handover(
        "UE-001", "BS-003", "BS-004", 5000.0
    )

    history = detector.get_history("UE-001")

    assert len(history) == 1
    assert history[0].source_station_id == "BS-003"


def test_negative_timestamp_is_rejected():

    detector = PingPongDetector()

    with pytest.raises(ValueError):
        detector.record_handover(
            "UE-001", "BS-001", "BS-002", -1.0
        )


def test_same_station_handover_is_rejected():

    detector = PingPongDetector()

    with pytest.raises(ValueError):
        detector.record_handover(
            "UE-001", "BS-001", "BS-001", 1000.0
        )


def test_negative_detection_time_is_rejected():

    detector = PingPongDetector()

    with pytest.raises(ValueError):
        detector.detect("UE-001", -1.0)


def test_invalid_time_window_is_rejected():

    with pytest.raises(ValueError):
        PingPongDetector(time_window_ms=0.0)
