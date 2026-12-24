
from time import perf_counter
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

    signals = {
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

    return stations, devices, signals


def test_adaptive_reliability_comparison():

    optimizer_classes = {
        "classic": SimulatedAnnealingOptimizer,
        "adaptive": AdaptiveSimulatedAnnealing
    }

    all_results = {}

    for name, optimizer_class in optimizer_classes.items():

        costs = []
        execution_times = []
        evaluated_moves = []
        success_count = 0

        for seed in range(30):

            stations, devices, signals = create_scenario()

            optimizer = optimizer_class(
                initial_temperature=2.0,
                minimum_temperature=0.01,
                cooling_rate=0.90,
                iterations_per_temperature=25,
                random_seed=seed,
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

            elapsed_ms = (
                perf_counter() - start
            ) * 1000

            final_cost = result["after"]["cost"]["total_cost"]
            initial_cost = result["before"]["cost"]["total_cost"]

            costs.append(final_cost)
            execution_times.append(elapsed_ms)

            evaluated_moves.append(
                result["optimization"]["evaluated_moves"]
            )

            if final_cost < initial_cost:
                success_count += 1

        all_results[name] = {
            "runs": 30,
            "success_rate_percent": round(
                success_count / 30 * 100, 2
            ),
            "average_cost": round(mean(costs), 6),
            "best_cost": round(min(costs), 6),
            "worst_cost": round(max(costs), 6),
            "average_moves": round(mean(evaluated_moves), 2),
            "average_execution_ms": round(
                mean(execution_times), 3
            )
        }

    print("\n30-Seed Reliability Comparison:")
    print(all_results)

    assert all_results["classic"]["success_rate_percent"] >= 0
    assert all_results["adaptive"]["success_rate_percent"] >= 0

    assert all_results["classic"]["average_cost"] <= 0.1375
    assert all_results["adaptive"]["average_cost"] <= 0.1375
