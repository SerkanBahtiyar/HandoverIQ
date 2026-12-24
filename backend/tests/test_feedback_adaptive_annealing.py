
from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice

from app.engines.network.optimization_cost import OptimizationCost
from app.engines.network.feedback_adaptive_annealing import (
    FeedbackAdaptiveAnnealing
)


def test_feedback_adaptive_annealing():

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
            id=f"UE-00{i}",
            x=0,
            y=0,
            connected_station_id="BS-001"
        )
        for i in range(1, 4)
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

    optimizer = FeedbackAdaptiveAnnealing(
        initial_temperature=2.0,
        minimum_temperature=0.01,
        cooling_rate=0.90,
        iterations_per_temperature=25,
        target_acceptance_rate=0.25,
        adaptation_strength=0.5,
        random_seed=42,
        cost_function=cost_function
    )

    result = optimizer.optimize(
        devices=devices,
        stations=stations,
        signal_values=signal_values
    )

    print("\nFeedback Adaptive Optimization Result:")
    print(result)

    optimization = result["optimization"]

    assert optimization["status"] in {
        "improved",
        "unchanged"
    }

    assert (
        result["after"]["cost"]["total_cost"]
        <= result["before"]["cost"]["total_cost"]
    )

    assert len(result["assignments"]) == 3

    assert optimization["temperature_levels"] > 0

    assert (
        len(optimization["temperature_history"])
        == len(optimization["acceptance_history"])
    )

    assert all(
        0.01 <= temperature <= 2.0
        for temperature in optimization["temperature_history"]
    )

    assert all(
        rate is None or 0 <= rate <= 1
        for rate in optimization["acceptance_history"]
    )

    assert sum(
        result["after"]["user_counts"].values()
    ) == 3

    assert all(
        count <= station.max_capacity
        for station in stations
        for count in [
            result["after"]["user_counts"][station.id]
        ]
    )


def test_feedback_adaptive_annealing_terminates_when_no_worse_moves_are_accepted():

    stations = [
        BaseStation(
            id="BS-001",
            x=0,
            y=0,
            max_capacity=2,
            active_users=1
        ),
        BaseStation(
            id="BS-002",
            x=500,
            y=0,
            max_capacity=2,
            active_users=0
        )
    ]

    devices = [
        MobileDevice(
            id="UE-001",
            x=0,
            y=0,
            connected_station_id="BS-001"
        )
    ]

    signal_values = {
        "UE-001": {
            "BS-001": -70,
            "BS-002": -75
        }
    }

    optimizer = FeedbackAdaptiveAnnealing(
        initial_temperature=2.0,
        minimum_temperature=0.01,
        cooling_rate=0.90,
        iterations_per_temperature=1,
        target_acceptance_rate=0.25,
        adaptation_strength=0.5,
        random_seed=42
    )

    # Initial assignment has zero cost.
    # Every alternative assignment has a higher cost.
    def controlled_cost(stations, devices, assignments, signal_values):

        if assignments["UE-001"] == "BS-001":
            return 0.0, {"total_cost": 0.0}

        return 1.0, {"total_cost": 1.0}

    optimizer.calculate_cost = controlled_cost

    # Reject every worse candidate.
    optimizer.random.random = lambda: 1.0

    result = optimizer.optimize(
        devices=devices,
        stations=stations,
        signal_values=signal_values
    )

    optimization = result["optimization"]

    temperature_history = optimization["temperature_history"]
    acceptance_history = optimization["acceptance_history"]

    assert optimization["status"] == "unchanged"

    assert optimization["proposed_worse_moves"] > 0

    assert optimization["accepted_worse_moves"] == 0

    assert all(
        rate == 0.0
        for rate in acceptance_history
    )

    assert len(temperature_history) > 0

    assert len(temperature_history) < 100

    assert all(
        temperature_history[i] > temperature_history[i + 1]
        for i in range(len(temperature_history) - 1)
    )

    assert all(
        0.01 <= temperature <= 2.0
        for temperature in temperature_history
    )

    assert temperature_history[-1] > 0.01

    assert result["assignments"][0]["recommended_station_id"] == "BS-001"
