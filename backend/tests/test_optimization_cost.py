import pytest

from app.models.base_station import BaseStation
from app.engines.network.optimization_cost import OptimizationCost


def create_stations(capacity=100):
    return [
        BaseStation(
            id="BS-001",
            x=0,
            y=0,
            max_capacity=capacity
        ),
        BaseStation(
            id="BS-002",
            x=100,
            y=0,
            max_capacity=capacity
        ),
    ]


def test_high_uniform_utilization_has_nonzero_cost():
    cost = OptimizationCost()
    stations = create_stations()

    result = cost.calculate_load_cost(
        stations,
        {"BS-001": 95, "BS-002": 95}
    )

    assert result > 0


def test_low_uniform_utilization_has_lower_cost():
    cost = OptimizationCost()
    stations = create_stations()

    low_cost = cost.calculate_load_cost(
        stations,
        {"BS-001": 20, "BS-002": 20}
    )

    high_cost = cost.calculate_load_cost(
        stations,
        {"BS-001": 95, "BS-002": 95}
    )

    assert low_cost < high_cost


def test_imbalanced_distribution_has_higher_cost():
    cost = OptimizationCost()
    stations = create_stations()

    balanced_cost = cost.calculate_load_cost(
        stations,
        {"BS-001": 50, "BS-002": 50}
    )

    imbalanced_cost = cost.calculate_load_cost(
        stations,
        {"BS-001": 100, "BS-002": 0}
    )

    assert imbalanced_cost > balanced_cost


def test_capacity_exceedance_is_rejected():
    cost = OptimizationCost()
    stations = create_stations()

    with pytest.raises(ValueError):
        cost.calculate_load_cost(
            stations,
            {"BS-001": 101, "BS-002": 50}
        )


def test_load_cost_stays_within_zero_and_one():
    cost = OptimizationCost()
    stations = create_stations()

    result = cost.calculate_load_cost(
        stations,
        {"BS-001": 100, "BS-002": 0}
    )

    assert 0.0 <= result <= 1.0


def test_single_station_still_has_utilization_cost():
    cost = OptimizationCost()

    station = BaseStation(
        id="BS-001",
        x=0,
        y=0,
        max_capacity=100
    )

    result = cost.calculate_load_cost(
        [station],
        {"BS-001": 50}
    )

    assert result > 0