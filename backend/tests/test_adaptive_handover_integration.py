
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.engines.handover.handover_engine import HandoverEngine
from app.models.handover import (
    HandoverDecision,
    HandoverParameters,
    HandoverStatus,
)


def create_device(group_name="normal"):
    return SimpleNamespace(
        id="UE-001",
        group_name=group_name,
    )


def create_station(
    station_id,
    active_users=20,
    max_capacity=100,
):
    return SimpleNamespace(
        id=station_id,
        active_users=active_users,
        max_capacity=max_capacity,
    )


def create_decision():
    return HandoverDecision(
        device_id="UE-001",
        source_station_id="BS-001",
        target_station_id="BS-002",
        source_rsrp_dbm=-85.0,
        target_rsrp_dbm=-70.0,
        reason="Test handover",
    )


def create_engine(adaptive_enabled=True):
    return HandoverEngine(
        parameters=HandoverParameters(
            time_to_trigger_ms=0
        ),
        adaptive_enabled=adaptive_enabled,
        min_group_samples=5,
    )


def test_adaptive_disabled_preserves_initial_weights():
    engine = create_engine(adaptive_enabled=False)

    device = create_device()
    source = create_station("BS-001")
    candidates = [create_station("BS-002")]

    result = engine._update_adaptive_weights(
        device=device,
        source_station=source,
        candidate_stations=candidates,
    )

    assert result is None

    assert engine.load_aware_algorithm.signal_weight == pytest.approx(0.7)
    assert engine.load_aware_algorithm.capacity_weight == pytest.approx(0.3)
    assert engine.load_aware_algorithm.fairness_weight == pytest.approx(0.0)


def test_adaptive_weights_update_after_group_history_is_available():
    engine = create_engine(adaptive_enabled=True)

    # Beş örnek, grup performansını güvenilir kabul etmek için yeterli.
    for _ in range(5):
        engine.adaptive_controller.record_performance(
            group_name="normal",
            best_possible_rsrp_dbm=-65.0,
            assigned_rsrp_dbm=-80.0,
        )

    device = create_device("normal")

    source = create_station(
        "BS-001",
        active_users=95,
        max_capacity=100,
    )

    candidates = [
        create_station(
            "BS-002",
            active_users=95,
            max_capacity=100,
        ),
        create_station(
            "BS-003",
            active_users=90,
            max_capacity=100,
        ),
    ]

    group_loss = engine._update_adaptive_weights(
        device=device,
        source_station=source,
        candidate_stations=candidates,
    )

    assert group_loss == pytest.approx(15.0)

    weights = engine.load_aware_algorithm

    assert weights.signal_weight < 0.7
    assert weights.capacity_weight > 0.2
    assert weights.fairness_weight > 0.1

    assert (
        weights.signal_weight
        + weights.capacity_weight
        + weights.fairness_weight
    ) == pytest.approx(1.0)


def test_successful_handover_records_group_performance():
    engine = create_engine(adaptive_enabled=True)

    device = create_device("normal")
    decision = create_decision()

    source = create_station("BS-001")
    target = create_station("BS-002")

    engine.evaluate = Mock(return_value=decision)

    engine.threshold_algorithm.get_eligible_candidates = Mock(
        return_value=[
            (target, -70.0),
            (create_station("BS-003"), -75.0),
        ]
    )

    engine.ping_pong_detector.record_handover = Mock()
    engine.ping_pong_detector.detect = Mock(return_value=False)

    engine.performance_analyzer.record_handover = Mock()

    network_engine = Mock()

    result = engine.process(
        network_engine=network_engine,
        device=device,
        source_station=source,
        candidate_stations=[target],
        source_rsrp_dbm=-85.0,
        candidate_rsrp_values={"BS-002": -70.0},
        time_step_ms=50.0,
    )

    assert result is decision
    assert result.status == HandoverStatus.SUCCESS

    network_engine.handover_device.assert_called_once_with(
        device_id="UE-001",
        target_station_id="BS-002",
    )

    performance = (
        engine.adaptive_controller
        .get_group_performance("normal")
    )

    assert performance.sample_count == 1
    assert performance.mean_signal_loss_db == pytest.approx(0.0)
    assert performance.latest_signal_loss_db == pytest.approx(0.0)


def test_failed_handover_does_not_record_group_performance():
    engine = create_engine(adaptive_enabled=True)

    device = create_device("normal")
    decision = create_decision()

    source = create_station("BS-001")
    target = create_station("BS-002")

    engine.evaluate = Mock(return_value=decision)

    network_engine = Mock()

    network_engine.handover_device.side_effect = ValueError(
        "Target station unavailable"
    )

    engine.performance_analyzer.record_handover = Mock()

    result = engine.process(
        network_engine=network_engine,
        device=device,
        source_station=source,
        candidate_stations=[target],
        source_rsrp_dbm=-85.0,
        candidate_rsrp_values={"BS-002": -70.0},
        time_step_ms=50.0,
    )

    assert result.status == HandoverStatus.FAILED

    assert (
        engine.adaptive_controller
        .get_group_sample_counts()
        == {}
    )

    assert "Target station unavailable" in result.reason


def test_adaptive_performance_report_contains_expected_metrics():
    engine = create_engine(adaptive_enabled=True)

    engine.adaptive_controller.record_performance(
        group_name="normal",
        best_possible_rsrp_dbm=-65.0,
        assigned_rsrp_dbm=-72.0,
    )

    report = engine.get_adaptive_performance_report()

    assert report["adaptive_enabled"] is True

    assert report["weights"]["signal"] == pytest.approx(0.7)
    assert report["weights"]["capacity"] == pytest.approx(0.2)
    assert report["weights"]["fairness"] == pytest.approx(0.1)

    assert report["group_sample_counts"]["normal"] == 1

    assert (
        report["group_performance"]["normal"]
        ["mean_signal_loss_db"]
        == pytest.approx(7.0)
    )


def test_group_fairness_weight_activates_after_minimum_samples():
    engine = create_engine(adaptive_enabled=True)

    device = create_device("normal")
    source = create_station("BS-001")
    candidates = [create_station("BS-002")]

    # Dört örnek henüz yeterli değil.
    for _ in range(4):
        engine.adaptive_controller.record_performance(
            group_name="normal",
            best_possible_rsrp_dbm=-65.0,
            assigned_rsrp_dbm=-80.0,
        )

    engine._update_adaptive_weights(
        device=device,
        source_station=source,
        candidate_stations=candidates,
    )

    assert engine.load_aware_algorithm.fairness_weight == pytest.approx(0.1)

    # Beşinci örnekten sonra grup geçmişi kullanılabilir.
    engine.adaptive_controller.record_performance(
        group_name="normal",
        best_possible_rsrp_dbm=-65.0,
        assigned_rsrp_dbm=-80.0,
    )

    engine._update_adaptive_weights(
        device=device,
        source_station=source,
        candidate_stations=candidates,
    )

    assert engine.load_aware_algorithm.fairness_weight > 0.1
