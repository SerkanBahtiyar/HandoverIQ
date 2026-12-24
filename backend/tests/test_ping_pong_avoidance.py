import math
import pytest

from app.engines.handover.ping_pong_detector import (
    PingPongDetector
)


def create_detector():
    detector = PingPongDetector(time_window_ms=3000.0)

    detector.record_handover(
        "UE-001", "BS-001", "BS-002", 1000.0
    )

    return detector


def test_reverse_handover_receives_maximum_penalty():
    detector = create_detector()

    penalty = detector.get_reverse_handover_penalty(
        "UE-001", "BS-002", "BS-001",
        1000.0, 6.0, 1000.0
    )

    assert penalty == pytest.approx(6.0)


def test_penalty_decays_exponentially():
    detector = create_detector()

    penalty = detector.get_reverse_handover_penalty(
        "UE-001", "BS-002", "BS-001",
        2000.0, 6.0, 1000.0
    )

    assert penalty == pytest.approx(6.0 * math.exp(-1.0))


def test_penalty_is_zero_for_non_reverse_target():
    detector = create_detector()

    penalty = detector.get_reverse_handover_penalty(
        "UE-001", "BS-002", "BS-003",
        1500.0, 6.0, 1000.0
    )

    assert penalty == 0.0


def test_penalty_is_zero_without_history():
    detector = PingPongDetector()

    penalty = detector.get_reverse_handover_penalty(
        "UE-001", "BS-002", "BS-001",
        1000.0, 6.0, 1000.0
    )

    assert penalty == 0.0


def test_penalty_is_zero_outside_detection_window():
    detector = create_detector()

    penalty = detector.get_reverse_handover_penalty(
        "UE-001", "BS-002", "BS-001",
        4000.1, 6.0, 1000.0
    )

    assert penalty == 0.0


@pytest.mark.parametrize(
    "max_penalty,decay_time",
    [
        (-1.0, 1000.0),
        (6.0, 0.0),
        (6.0, -100.0),
        (float("inf"), 1000.0),
        (6.0, float("nan")),
    ]
)
def test_invalid_penalty_parameters_are_rejected(
    max_penalty,
    decay_time
):
    detector = create_detector()

    with pytest.raises(ValueError):
        detector.get_reverse_handover_penalty(
            "UE-001", "BS-002", "BS-001",
            1500.0, max_penalty, decay_time
        )


def test_penalty_does_not_mutate_history():
    detector = create_detector()

    history_before = list(detector.get_history("UE-001"))

    detector.get_reverse_handover_penalty(
        "UE-001", "BS-002", "BS-001",
        1500.0, 6.0, 1000.0
    )

    assert detector.get_history("UE-001") == history_before


from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters
from app.engines.handover.handover_engine import HandoverEngine


def create_avoidance_engine(enabled=True):
    parameters = HandoverParameters(
        hysteresis_db=3.0,
        ping_pong_avoidance_enabled=enabled,
        ping_pong_max_penalty_db=6.0,
        ping_pong_decay_time_ms=1000.0
    )

    engine = HandoverEngine(parameters=parameters)

    engine.ping_pong_detector.record_handover(
        "UE-001", "BS-001", "BS-002", 1000.0
    )

    engine.simulation_time_ms["UE-001"] = 1000.0

    return engine


def test_avoidance_rejects_weak_reverse_handover():
    engine = create_avoidance_engine()

    device = MobileDevice(id="UE-001", x=100.0, y=0.0)
    source = BaseStation(id="BS-002", x=500.0, y=0.0)
    reverse_target = BaseStation(id="BS-001", x=0.0, y=0.0)

    result = engine._apply_ping_pong_avoidance(
        device=device,
        source_station=source,
        eligible_candidates=[(reverse_target, -80.0)],
        source_rsrp_dbm=-85.0
    )

    assert result == []


def test_avoidance_allows_strong_reverse_handover():
    engine = create_avoidance_engine()

    device = MobileDevice(id="UE-001", x=100.0, y=0.0)
    source = BaseStation(id="BS-002", x=500.0, y=0.0)
    reverse_target = BaseStation(id="BS-001", x=0.0, y=0.0)

    result = engine._apply_ping_pong_avoidance(
        device=device,
        source_station=source,
        eligible_candidates=[(reverse_target, -75.0)],
        source_rsrp_dbm=-85.0
    )

    assert len(result) == 1
    assert result[0][0].id == "BS-001"


def test_disabled_avoidance_preserves_reverse_candidate():
    engine = create_avoidance_engine(enabled=False)

    device = MobileDevice(id="UE-001", x=100.0, y=0.0)
    source = BaseStation(id="BS-002", x=500.0, y=0.0)
    reverse_target = BaseStation(id="BS-001", x=0.0, y=0.0)

    result = engine._apply_ping_pong_avoidance(
        device=device,
        source_station=source,
        eligible_candidates=[(reverse_target, -80.0)],
        source_rsrp_dbm=-85.0
    )

    assert len(result) == 1
    assert result[0][0].id == "BS-001"
