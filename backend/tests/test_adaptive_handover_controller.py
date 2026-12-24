
import pytest

from app.engines.handover.adaptive_handover_controller import (
    AdaptiveHandoverController,
)
from app.engines.handover.adaptive_weight_engine import (
    AdaptiveWeights,
)
from app.engines.handover.group_performance_tracker import (
    GroupPerformance,
)


@pytest.fixture
def controller():
    return AdaptiveHandoverController()


def test_controller_uses_base_weights_without_performance_data(
    controller,
):
    weights = controller.calculate_weights(
        station_utilizations=[0.40, 0.40, 0.40, 0.40]
    )

    assert isinstance(weights, AdaptiveWeights)
    assert weights.signal == pytest.approx(0.70)
    assert weights.capacity == pytest.approx(0.20)
    assert weights.fairness == pytest.approx(0.10)


def test_controller_records_group_performance(controller):
    result = controller.record_performance(
        group_name="high_signal_need",
        best_possible_rsrp_dbm=-70.0,
        assigned_rsrp_dbm=-76.0,
    )

    assert isinstance(result, GroupPerformance)
    assert result.group_name == "high_signal_need"
    assert result.sample_count == 1
    assert result.mean_signal_loss_db == pytest.approx(6.0)


def test_controller_uses_group_losses_after_minimum_samples(
    controller,
):
    for _ in range(5):
        controller.record_performance(
            group_name="high_signal_need",
            best_possible_rsrp_dbm=-70.0,
            assigned_rsrp_dbm=-82.0,
        )

    weights = controller.calculate_weights(
        station_utilizations=[0.40, 0.40, 0.40, 0.40]
    )

    assert weights.fairness > 0.10
    assert weights.signal < 0.70


def test_controller_ignores_groups_with_insufficient_samples(
    controller,
):
    for _ in range(4):
        controller.record_performance(
            group_name="normal",
            best_possible_rsrp_dbm=-70.0,
            assigned_rsrp_dbm=-82.0,
        )

    weights = controller.calculate_weights(
        station_utilizations=[0.40, 0.40, 0.40, 0.40]
    )

    assert weights.signal == pytest.approx(0.70)
    assert weights.capacity == pytest.approx(0.20)
    assert weights.fairness == pytest.approx(0.10)


def test_high_network_load_increases_capacity_weight(
    controller,
):
    weights = controller.calculate_weights(
        station_utilizations=[0.95, 0.95, 0.95, 0.95]
    )

    assert weights.capacity > 0.20


def test_high_group_loss_increases_fairness_weight(
    controller,
):
    for _ in range(5):
        controller.record_performance(
            group_name="limited_signal",
            best_possible_rsrp_dbm=-70.0,
            assigned_rsrp_dbm=-82.0,
        )

    weights = controller.calculate_weights(
        station_utilizations=[0.40, 0.40, 0.40, 0.40]
    )

    assert weights.fairness == pytest.approx(0.30)


def test_combined_network_load_and_group_loss_adjust_weights(
    controller,
):
    for _ in range(5):
        controller.record_performance(
            group_name="high_signal_need",
            best_possible_rsrp_dbm=-70.0,
            assigned_rsrp_dbm=-82.0,
        )

    weights = controller.calculate_weights(
        station_utilizations=[0.95, 0.90, 0.92, 0.88]
    )

    assert weights.capacity > 0.20
    assert weights.fairness > 0.10
    assert sum(
        (
            weights.signal,
            weights.capacity,
            weights.fairness,
        )
    ) == pytest.approx(1.0)


def test_controller_can_track_multiple_groups(controller):
    for _ in range(5):
        controller.record_performance(
            "normal",
            -70.0,
            -74.0,
        )

        controller.record_performance(
            "limited_signal",
            -70.0,
            -82.0,
        )

    weights = controller.calculate_weights(
        station_utilizations=[0.40, 0.40, 0.40, 0.40]
    )

    assert weights.fairness > 0.10


def test_controller_can_reset_performance_data(controller):
    for _ in range(5):
        controller.record_performance(
            "limited_signal",
            -70.0,
            -82.0,
        )

    controller.reset_performance()

    weights = controller.calculate_weights(
        station_utilizations=[0.40, 0.40, 0.40, 0.40]
    )

    assert weights.signal == pytest.approx(0.70)
    assert weights.capacity == pytest.approx(0.20)
    assert weights.fairness == pytest.approx(0.10)
