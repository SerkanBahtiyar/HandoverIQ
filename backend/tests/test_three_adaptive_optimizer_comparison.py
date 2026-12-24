
import time
from statistics import mean

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice

from app.engines.network.optimization_cost import OptimizationCost
from app.engines.network.simulated_annealing_optimizer import (
    SimulatedAnnealingOptimizer
)
from app.engines.network.adaptive_simulated_annealing import (
    AdaptiveSimulatedAnnealing
)
from app.engines.network.feedback_adaptive_annealing import (
    FeedbackAdaptiveAnnealing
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
            "BS-001": -70, "BS-002": -80, "BS-003": -90
        },
        "UE-002": {
            "BS-001": -75, "BS-002": -70, "BS-003": -85
        },
        "UE-003": {
            "BS-001": -80, "BS-002": -85, "BS-003": -70
        }
    }

    return devices, stations, signal_values


def create_cost_function():
    return OptimizationCost(
        load_weight=0.80,
        signal_weight=0.15,
        handover_weight=0.05
    )


def test_three_adaptive_optimizer_comparison():

    algorithms = {
        "Classic SA": [],
        "Adaptive SA": [],
        "Feedback Adaptive SA": []
    }

    for seed in range(10):

        for name in algorithms:

            devices, stations, signals = create_scenario()
            cost_function = create_cost_function()

            if name == "Classic SA":
                optimizer = SimulatedAnnealingOptimizer(
                    initial_temperature=2.0,
                    minimum_temperature=0.01,
                    cooling_rate=0.90,
                    iterations_per_temperature=25,
                    random_seed=seed,
                    cost_function=cost_function
                )

            elif name == "Adaptive SA":
                optimizer = AdaptiveSimulatedAnnealing(
                    initial_temperature=2.0,
                    minimum_temperature=0.01,
                    cooling_rate=0.90,
                    iterations_per_temperature=25,
                    adaptation_factor=0.10,
                    random_seed=seed,
                    cost_function=cost_function
                )

            else:
                optimizer = FeedbackAdaptiveAnnealing(
                    initial_temperature=2.0,
                    minimum_temperature=0.01,
                    cooling_rate=0.90,
                    iterations_per_temperature=25,
                    target_acceptance_rate=0.25,
                    adaptation_strength=0.5,
                    random_seed=seed,
                    cost_function=cost_function
                )

            start = time.perf_counter()

            result = optimizer.optimize(
                devices=devices,
                stations=stations,
                signal_values=signals
            )

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            algorithms[name].append({
                "final_cost": result["after"]["cost"]["total_cost"],
                "cost_reduction": result["optimization"]["cost_reduction"],
                "evaluated_moves": result["optimization"]["evaluated_moves"],
                "elapsed_ms": elapsed_ms
            })

    print("\nTHREE OPTIMIZER COMPARISON")
    print("=" * 75)

    for name, results in algorithms.items():

        print(f"\n{name}")
        print("-" * 50)

        print("Average final cost:",
              round(mean(r["final_cost"] for r in results), 6))

        print("Average cost reduction:",
              round(mean(r["cost_reduction"] for r in results), 6))

        print("Average evaluated moves:",
              round(mean(r["evaluated_moves"] for r in results), 2))

        print("Average execution time (ms):",
              round(mean(r["elapsed_ms"] for r in results), 3))

        print("Best final cost:",
              min(r["final_cost"] for r in results))

        print("Worst final cost:",
              max(r["final_cost"] for r in results))

    assert all(
        r["final_cost"] <= 0.1375
        for results in algorithms.values()
        for r in results
    )
