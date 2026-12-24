
import pytest

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.engines.network.optimization_cost import OptimizationCost
from app.engines.network.multi_user_optimizer import MultiUserOptimizer


@pytest.fixture
def network_scenario():
    stations = [
        BaseStation(
            id="BS-001",
            x=0,
            y=0,
            max_capacity=4,
            active_users=3
        ),
        BaseStation(
            id="BS-002",
            x=100,
            y=0,
            max_capacity=4,
            active_users=0
        ),
        BaseStation(
            id="BS-003",
            x=200,
            y=0,
            max_capacity=4,
            active_users=0
        )
    ]

    devices = [
        MobileDevice(
            id="UE-001",
            x=10,
            y=0,
            connected_station_id="BS-001"
        ),
        MobileDevice(
            id="UE-002",
            x=20,
            y=0,
            connected_station_id="BS-001"
        ),
        MobileDevice(
            id="UE-003",
            x=30,
            y=0,
            connected_station_id="BS-001"
        )
    ]

    signals = {
        "UE-001": {
            "BS-001": -70.0,
            "BS-002": -80.0,
            "BS-003": -90.0
        },
        "UE-002": {
            "BS-001": -75.0,
            "BS-002": -70.0,
            "BS-003": -85.0
        },
        "UE-003": {
            "BS-001": -80.0,
            "BS-002": -85.0,
            "BS-003": -70.0
        }
    }

    return stations, devices, signals


def test_load_balancing_optimization(network_scenario):
    stations, devices, signals = network_scenario

    cost = OptimizationCost(
        load_weight=0.80,
        signal_weight=0.15,
        handover_weight=0.05
    )

    optimizer = MultiUserOptimizer(cost_function=cost)

    result = optimizer.optimize(devices, stations, signals)

    assert result["optimization"]["status"] == "improved"

    assert result["after"]["user_counts"] == {
        "BS-001": 1,
        "BS-002": 1,
        "BS-003": 1
    }

    assert result["after"]["cost"]["total_cost"] < (
        result["before"]["cost"]["total_cost"]
    )


def test_handover_cost_preserves_connections(network_scenario):
    stations, devices, signals = network_scenario

    optimizer = MultiUserOptimizer()

    result = optimizer.optimize(devices, stations, signals)

    assert result["after"]["cost"]["total_cost"] <= (
        result["before"]["cost"]["total_cost"]
    )

    if result["optimization"]["status"] == "unchanged":
        assert all(
            not assignment["handover_required"]
            for assignment in result["assignments"]
        )
    else:
        assert result["optimization"]["status"] == "improved"

        assert any(
            assignment["handover_required"]
            for assignment in result["assignments"]
        )


def test_capacity_constraints(network_scenario):
    stations, devices, signals = network_scenario

    # Only BS-001 can accept the three devices.
    stations[1].max_capacity = 1
    stations[2].max_capacity = 1

    optimizer = MultiUserOptimizer()

    result = optimizer.optimize(devices, stations, signals)

    assert result["after"]["user_counts"]["BS-001"] == 3

    assert result["after"]["user_counts"]["BS-002"] <= 1

    assert result["after"]["user_counts"]["BS-003"] <= 1


def test_no_eligible_station(network_scenario):
    stations, devices, signals = network_scenario

    for device_signals in signals.values():
        for station_id in device_signals:
            device_signals[station_id] = -130.0

    optimizer = MultiUserOptimizer()

    with pytest.raises(ValueError, match="No eligible station"):
        optimizer.optimize(devices, stations, signals)


def test_empty_device_list(network_scenario):
    stations, _, signals = network_scenario

    optimizer = MultiUserOptimizer()

    with pytest.raises(ValueError, match="At least one device"):
        optimizer.optimize([], stations, signals)


def test_maximum_device_limit(network_scenario):
    stations, devices, signals = network_scenario

    optimizer = MultiUserOptimizer(max_devices=2)

    with pytest.raises(ValueError, match="Maximum supported device"):
        optimizer.optimize(devices, stations, signals)
