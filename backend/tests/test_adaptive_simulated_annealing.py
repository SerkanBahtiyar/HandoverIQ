
from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice

from app.engines.network.optimization_cost import OptimizationCost
from app.engines.network.adaptive_simulated_annealing import (
    AdaptiveSimulatedAnnealing
)


def test_adaptive_simulated_annealing():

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
            x=500,
            y=0,
            max_capacity=4,
            active_users=0
        ),
        BaseStation(
            id="BS-003",
            x=1000,
            y=0,
            max_capacity=4,
            active_users=0
        )
    ]

    devices = [
        MobileDevice(
            id="UE-001",
            x=0,
            y=0,
            connected_station_id="BS-001"
        ),
        MobileDevice(
            id="UE-002",
            x=0,
            y=0,
            connected_station_id="BS-001"
        ),
        MobileDevice(
            id="UE-003",
            x=0,
            y=0,
            connected_station_id="BS-001"
        )
    ]

    signal_values = {
        "UE-001": {
            "BS-001": -70,
            "BS-002": -80,
            "BS-003": -90
        },
        "UE-002": {
            "BS-001": -75,
            "BS-002": -70,
            "BS-003": -85
        },
        "UE-003": {
            "BS-001": -80,
            "BS-002": -85,
            "BS-003": -70
        }
    }

    cost_function = OptimizationCost(
        load_weight=0.80,
        signal_weight=0.15,
        handover_weight=0.05
    )

    optimizer = AdaptiveSimulatedAnnealing(
        initial_temperature=2.0,
        minimum_temperature=0.01,
        cooling_rate=0.90,
        iterations_per_temperature=25,
        adaptation_factor=0.10,
        random_seed=42,
        cost_function=cost_function
    )

    result = optimizer.optimize(
        devices=devices,
        stations=stations,
        signal_values=signal_values
    )

    print("\nAdaptive Optimization Result:")
    print(result)

    assert result["optimization"]["status"] in {
        "improved",
        "unchanged"
    }

    assert result["after"]["cost"]["total_cost"] <= (
        result["before"]["cost"]["total_cost"]
    )

    assert len(result["assignments"]) == 3

    assert sum(
        result["after"]["user_counts"].values()
    ) == 3

    assert result["optimization"]["temperature_levels"] > 0

    assert all(
        count <= station.max_capacity
        for station in stations
        for count in [
            result["after"]["user_counts"][station.id]
        ]
    )
