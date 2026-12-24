
from time import perf_counter

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice

from app.engines.network.optimization_cost import OptimizationCost
from app.engines.network.simulated_annealing_optimizer import (
    SimulatedAnnealingOptimizer
)
from app.engines.network.adaptive_simulated_annealing import (
    AdaptiveSimulatedAnnealing
)


def create_scenario():
    stations = [
        BaseStation(
            id="BS-001", x=0, y=0,
            max_capacity=4, active_users=3
        ),
        BaseStation(
            id="BS-002", x=500, y=0,
            max_capacity=4, active_users=0
        ),
        BaseStation(
            id="BS-003", x=1000, y=0,
            max_capacity=4, active_users=0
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

    return stations, devices, signal_values


def test_adaptive_vs_classic_comparison():

    results = {}

    for name, optimizer_class in [
        ("classic", SimulatedAnnealingOptimizer),
        ("adaptive", AdaptiveSimulatedAnnealing)
    ]:

        stations, devices, signals = create_scenario()

        optimizer = optimizer_class(
            initial_temperature=2.0,
            minimum_temperature=0.01,
            cooling_rate=0.90,
            iterations_per_temperature=25,
            random_seed=42,
            cost_function=OptimizationCost(
                load_weight=0.80,
                signal_weight=0.15,
                handover_weight=0.05
            )
        )

        start = perf_counter()

        result = optimizer.optimize(
            devices=devices,
            stations=stations,
            signal_values=signals
        )

        elapsed_ms = (perf_counter() - start) * 1000

        results[name] = {
            "cost": result["after"]["cost"]["total_cost"],
            "cost_reduction": result["optimization"]["cost_reduction"],
            "evaluated_moves": result["optimization"]["evaluated_moves"],
            "accepted_moves": result["optimization"]["accepted_moves"],
            "execution_time_ms": round(elapsed_ms, 3)
        }

    print("\nOptimizer Comparison:")
    print(results)

    assert results["classic"]["cost"] >= 0
    assert results["adaptive"]["cost"] >= 0

    assert results["classic"]["cost"] <= 0.1375
    assert results["adaptive"]["cost"] <= 0.1375


