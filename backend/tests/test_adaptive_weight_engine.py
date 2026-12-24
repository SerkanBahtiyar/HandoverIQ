
import pytest

from app.engines.handover.adaptive_weight_engine import (
    AdaptiveWeightEngine,
)


@pytest.fixture
def engine():
    return AdaptiveWeightEngine()


def assert_valid_weights(weights):
    assert weights.signal >= 0.0
    assert weights.capacity >= 0.0
    assert weights.fairness >= 0.0

    assert (
        weights.signal
        + weights.capacity
        + weights.fairness
    ) == pytest.approx(1.0)


def test_balanced_network_produces_base_weights(engine):
    weights = engine.calculate_weights(
        station_utilizations=[
            0.40, 0.40, 0.40,
            0.40, 0.40, 0.40,
        ],
        group_signal_losses={
            "high_signal_need": 2.0,
            "normal": 1.5,
            "limited_signal": 1.0,
        },
    )

    assert weights.signal == pytest.approx(0.70)
    assert weights.capacity == pytest.approx(0.20)
    assert weights.fairness == pytest.approx(0.10)

    assert_valid_weights(weights)


def test_high_network_load_increases_capacity_weight(engine):
    weights = engine.calculate_weights(
        station_utilizations=[
            0.95, 0.92, 0.90,
            0.88, 0.91, 0.94,
        ],
        group_signal_losses={
            "high_signal_need": 2.0,
            "normal": 2.0,
            "limited_signal": 2.0,
        },
    )

    assert weights.capacity > 0.20
    assert weights.signal < 0.70
    assert weights.fairness == pytest.approx(0.10)

    assert_valid_weights(weights)


def test_imbalanced_network_increases_capacity_weight(engine):
    balanced = engine.calculate_weights(
        station_utilizations=[
            0.50, 0.50, 0.50,
            0.50, 0.50, 0.50,
        ],
        group_signal_losses={
            "group_a": 2.0,
        },
    )

    imbalanced = engine.calculate_weights(
        station_utilizations=[
            0.95, 0.20, 0.20,
            0.20, 0.20, 0.20,
        ],
        group_signal_losses={
            "group_a": 2.0,
        },
    )

    assert (
        imbalanced.capacity
        > balanced.capacity
    )

    assert_valid_weights(imbalanced)


def test_high_group_signal_loss_increases_fairness_weight(engine):
    weights = engine.calculate_weights(
        station_utilizations=[
            0.40, 0.40, 0.40,
            0.40, 0.40, 0.40,
        ],
        group_signal_losses={
            "high_signal_need": 12.0,
            "normal": 2.0,
            "limited_signal": 1.0,
        },
    )

    assert weights.fairness > 0.10
    assert weights.signal < 0.70
    assert weights.capacity == pytest.approx(0.20)

    assert_valid_weights(weights)


def test_fairness_pressure_is_zero_below_warning_threshold(engine):
    weights = engine.calculate_weights(
        station_utilizations=[0.40, 0.40, 0.40],
        group_signal_losses={
            "group_a": 2.99,
            "group_b": 1.0,
        },
    )

    assert weights.fairness == pytest.approx(0.10)


def test_fairness_pressure_reaches_maximum(engine):
    weights = engine.calculate_weights(
        station_utilizations=[0.40, 0.40, 0.40],
        group_signal_losses={
            "group_a": 12.0,
            "group_b": 2.0,
        },
    )

    assert weights.fairness == pytest.approx(0.30)
    assert weights.signal == pytest.approx(0.50)
    assert weights.capacity == pytest.approx(0.20)


def test_combined_load_and_fairness_pressure(engine):
    weights = engine.calculate_weights(
        station_utilizations=[
            0.95, 0.92, 0.90,
            0.88, 0.91, 0.94,
        ],
        group_signal_losses={
            "high_signal_need": 12.0,
            "normal": 3.0,
            "limited_signal": 2.0,
        },
    )

    assert weights.signal < 0.50
    assert weights.capacity > 0.20
    assert weights.fairness > 0.10

    assert_valid_weights(weights)


def test_empty_metrics_return_base_weights(engine):
    weights = engine.calculate_weights(
        station_utilizations=[],
        group_signal_losses={},
    )

    assert weights.signal == pytest.approx(0.70)
    assert weights.capacity == pytest.approx(0.20)
    assert weights.fairness == pytest.approx(0.10)


@pytest.mark.parametrize(
    "utilizations",
    [
        [-0.1, 0.5],
        [0.5, 1.1],
        [float("nan"), 0.5],
        [float("inf"), 0.5],
    ],
)
def test_invalid_station_utilization_is_rejected(
    engine,
    utilizations,
):
    with pytest.raises(ValueError):
        engine.calculate_weights(
            station_utilizations=utilizations,
            group_signal_losses={
                "group_a": 2.0,
            },
        )


@pytest.mark.parametrize(
    "losses",
    [
        {"group_a": -1.0},
        {"group_a": float("nan")},
        {"group_a": float("inf")},
        {"": 2.0},
    ],
)
def test_invalid_group_signal_loss_is_rejected(
    engine,
    losses,
):
    with pytest.raises(ValueError):
        engine.calculate_weights(
            station_utilizations=[0.5, 0.5],
            group_signal_losses=losses,
        )


def test_weights_remain_valid_under_extreme_conditions(engine):
    weights = engine.calculate_weights(
        station_utilizations=[
            1.0, 1.0, 1.0,
            1.0, 1.0, 1.0,
        ],
        group_signal_losses={
            "group_a": 100.0,
            "group_b": 50.0,
        },
    )

    assert weights.signal >= 0.0
    assert weights.capacity > 0.20
    assert weights.fairness > 0.10

    assert_valid_weights(weights)


def test_higher_load_never_reduces_capacity_weight(engine):
    low_load = engine.calculate_weights(
        station_utilizations=[0.30, 0.30, 0.30],
        group_signal_losses={"group_a": 2.0},
    )

    medium_load = engine.calculate_weights(
        station_utilizations=[0.65, 0.65, 0.65],
        group_signal_losses={"group_a": 2.0},
    )

    high_load = engine.calculate_weights(
        station_utilizations=[0.95, 0.95, 0.95],
        group_signal_losses={"group_a": 2.0},
    )

    assert (
        low_load.capacity
        <= medium_load.capacity
        <= high_load.capacity
    )


def test_higher_group_loss_never_reduces_fairness_weight(engine):
    low_loss = engine.calculate_weights(
        station_utilizations=[0.40, 0.40],
        group_signal_losses={"group_a": 2.0},
    )

    medium_loss = engine.calculate_weights(
        station_utilizations=[0.40, 0.40],
        group_signal_losses={"group_a": 7.0},
    )

    high_loss = engine.calculate_weights(
        station_utilizations=[0.40, 0.40],
        group_signal_losses={"group_a": 12.0},
    )

    assert (
        low_loss.fairness
        <= medium_loss.fairness
        <= high_loss.fairness
    )
