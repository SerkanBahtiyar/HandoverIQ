
import random
from math import isfinite
from statistics import mean, stdev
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
from app.engines.network.feedback_adaptive_annealing import (
    FeedbackAdaptiveAnnealing
)


DEVICE_COUNTS = [10, 30, 50, 100]
SCENARIOS = ["balanced", "concentrated", "two_hotspots"]
SEEDS = range(20)


def create_cost_function():
    return OptimizationCost(
        load_weight=0.80,
        signal_weight=0.15,
        handover_weight=0.05
    )


def create_scenario(device_count, scenario_name, seed):

    rng = random.Random(seed)
    station_count = 5

    stations = [
        BaseStation(
            id=f"BS-{i:03d}",
            x=i * 500,
            y=0,
            max_capacity=device_count,
            active_users=0
        )
        for i in range(station_count)
    ]

    devices = []
    signals = {}

    for i in range(device_count):

        device_id = f"UE-{i:03d}"

        if scenario_name == "balanced":
            initial_station = i % station_count
            preferred_station = (i * 2 + seed) % station_count

        elif scenario_name == "concentrated":
            initial_station = (
                0 if i < int(device_count * 0.8)
                else 1 + (i % 4)
            )
            preferred_station = (i + seed) % station_count

        else:  # two_hotspots
            initial_station = i % 2
            preferred_station = (i + seed) % 2

        station_id = f"BS-{initial_station:03d}"

        devices.append(
            MobileDevice(
                id=device_id,
                x=float(i * 10),
                y=0.0,
                connected_station_id=station_id
            )
        )

        stations[initial_station].active_users += 1

        signals[device_id] = {}

        for station_index in range(station_count):

            distance_difference = abs(
                preferred_station - station_index
            )

            signal_noise = rng.uniform(-2.0, 2.0)

            rsrp = (
                -68
                - distance_difference * 7
                + signal_noise
            )

            signals[device_id][
                f"BS-{station_index:03d}"
            ] = round(rsrp, 2)

    return stations, devices, signals


def create_optimizer(algorithm, seed):

    common_parameters = {
        "minimum_signal_dbm": -110.0,
        "initial_temperature": 2.0,
        "minimum_temperature": 0.01,
        "cooling_rate": 0.90,
        "iterations_per_temperature": 25,
        "random_seed": seed,
        "cost_function": create_cost_function()
    }

    if algorithm == "CLASSIC_SA":
        return SimulatedAnnealingOptimizer(
            **common_parameters
        )

    if algorithm == "ADAPTIVE_SA":
        return AdaptiveSimulatedAnnealing(
            **common_parameters,
            adaptation_factor=0.10
        )

    if algorithm == "FC_ASA":
        return FeedbackAdaptiveAnnealing(
            **common_parameters,
            target_acceptance_rate=0.35,
            adaptation_strength=0.25
        )

    raise ValueError(f"Unknown algorithm: {algorithm}")


def extract_move_count(result):

    optimization = result.get("optimization", result)

    return optimization.get(
        "evaluated_moves",
        result.get("evaluated_moves", 0)
    )


def test_annealing_scenario_validation():

    algorithms = [
        "CLASSIC_SA",
        "ADAPTIVE_SA",
        "FC_ASA"
    ]

    all_results = []

    for scenario_name in SCENARIOS:

        for device_count in DEVICE_COUNTS:

            print("\n" + "=" * 75)
            print(
                f"SCENARIO: {scenario_name.upper()} | "
                f"DEVICES: {device_count}"
            )
            print("=" * 75)

            for algorithm in algorithms:

                initial_costs = []
                final_costs = []
                cost_reductions = []
                execution_times = []
                evaluated_moves = []

                success_count = 0

                for seed in SEEDS:

                    stations, devices, signals = create_scenario(
                        device_count,
                        scenario_name,
                        seed
                    )

                    optimizer = create_optimizer(
                        algorithm,
                        seed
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

                    initial_cost = (
                        result["before"]["cost"]["total_cost"]
                    )

                    final_cost = (
                        result["after"]["cost"]["total_cost"]
                    )

                    assert isfinite(initial_cost)
                    assert isfinite(final_cost)

                    reduction = initial_cost - final_cost

                    initial_costs.append(initial_cost)
                    final_costs.append(final_cost)
                    cost_reductions.append(reduction)

                    execution_times.append(elapsed_ms)

                    evaluated_moves.append(
                        extract_move_count(result)
                    )

                    if reduction > 1e-12:
                        success_count += 1

                metrics = {
                    "scenario": scenario_name,
                    "device_count": device_count,
                    "algorithm": algorithm,

                    "success_rate_percent": round(
                        success_count / len(SEEDS) * 100,
                        2
                    ),

                    "average_initial_cost": round(
                        mean(initial_costs), 6
                    ),

                    "average_final_cost": round(
                        mean(final_costs), 6
                    ),

                    "average_cost_reduction": round(
                        mean(cost_reductions), 6
                    ),

                    "improvement_rate_percent": round(
                        sum(
                            1 for reduction in cost_reductions
                            if reduction > 1e-12
                        ) / len(cost_reductions) * 100,
                        2
                    ),

                    "cost_std_dev": round(
                        stdev(final_costs), 6
                    ),

                    "best_cost": round(
                        min(final_costs), 6
                    ),

                    "worst_cost": round(
                        max(final_costs), 6
                    ),

                    "average_moves": round(
                        mean(evaluated_moves), 2
                    ),

                    "average_execution_ms": round(
                        mean(execution_times), 3
                    )
                }

                all_results.append(metrics)

                print(f"\nAlgorithm: {algorithm}")

                for key, value in metrics.items():

                    if key not in ("scenario", "algorithm"):
                        print(f"{key}: {value}")

    expected_configurations = (
        len(SCENARIOS)
        * len(DEVICE_COUNTS)
        * len(algorithms)
    )

    assert len(all_results) == expected_configurations

    print("\n" + "=" * 75)
    print("SCENARIO VALIDATION COMPLETED")
    print(
        f"Total algorithm configurations: "
        f"{len(all_results)}"
    )
    print(
        f"Total optimization runs: "
        f"{len(all_results) * len(SEEDS)}"
    )
    print("=" * 75)
