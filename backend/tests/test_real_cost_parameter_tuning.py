
from time import perf_counter

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice

from app.engines.network.optimization_cost import OptimizationCost
from app.engines.network.simulated_annealing_optimizer import (
    SimulatedAnnealingOptimizer
)


def create_scenario():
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


def test_real_cost_parameter_tuning():
    configurations = [
        {
            "name": "low_temperature",
            "initial_temperature": 0.5,
            "cooling_rate": 0.90,
            "minimum_temperature": 0.01,
            "iterations_per_temperature": 100
        },
        {
            "name": "medium_temperature",
            "initial_temperature": 2.0,
            "cooling_rate": 0.90,
            "minimum_temperature": 0.01,
            "iterations_per_temperature": 100
        },
        {
            "name": "high_temperature",
            "initial_temperature": 10.0,
            "cooling_rate": 0.90,
            "minimum_temperature": 0.01,
            "iterations_per_temperature": 100
        },
        {
            "name": "slow_cooling",
            "initial_temperature": 2.0,
            "cooling_rate": 0.95,
            "minimum_temperature": 0.01,
            "iterations_per_temperature": 100
        },
        {
            "name": "fast_cooling",
            "initial_temperature": 2.0,
            "cooling_rate": 0.80,
            "minimum_temperature": 0.01,
            "iterations_per_temperature": 100
        },
        {
            "name": "fewer_iterations",
            "initial_temperature": 2.0,
            "cooling_rate": 0.90,
            "minimum_temperature": 0.01,
            "iterations_per_temperature": 25
        }
    ]

    seeds = range(10)

    cost_function = OptimizationCost(
        load_weight=0.80,
        signal_weight=0.15,
        handover_weight=0.05
    )

    print("\nREAL OPTIMIZATION COST PARAMETER TEST")

    print(
        f"{'Configuration':<22}"
        f"{'Success':<12}"
        f"{'Avg Cost':<12}"
        f"{'Avg Time':<14}"
        f"{'Avg Moves':<12}"
    )

    for config in configurations:
        successful_runs = 0
        total_time = 0.0
        total_moves = 0
        total_final_cost = 0.0
        total_cost_reduction = 0.0

        for seed in seeds:
            stations, devices, signals = create_scenario()

            optimizer = SimulatedAnnealingOptimizer(
                initial_temperature=config["initial_temperature"],
                cooling_rate=config["cooling_rate"],
                minimum_temperature=config["minimum_temperature"],
                iterations_per_temperature=config[
                    "iterations_per_temperature"
                ],
                random_seed=seed,
                cost_function=cost_function
            )

            start_time = perf_counter()

            result = optimizer.optimize(
                devices,
                stations,
                signals
            )

            elapsed_ms = (
                perf_counter() - start_time
            ) * 1000

            before_cost = (
                result["before"]["cost"]["total_cost"]
            )

            after_cost = (
                result["after"]["cost"]["total_cost"]
            )

            total_time += elapsed_ms
            total_moves += result["optimization"]["evaluated_moves"]
            total_final_cost += after_cost
            total_cost_reduction += before_cost - after_cost

            if after_cost < before_cost:
                successful_runs += 1

        run_count = len(seeds)

        success_rate = successful_runs / run_count * 100
        average_cost = total_final_cost / run_count
        average_time = total_time / run_count
        average_moves = total_moves / run_count
        average_reduction = total_cost_reduction / run_count

        print(
            f"{config['name']:<22}"
            f"{success_rate:>6.1f}%     "
            f"{average_cost:>8.6f}   "
            f"{average_time:>9.3f} ms "
            f"{average_moves:>8.1f}"
        )

        print(
            f"  Average cost reduction: {average_reduction:.6f}"
        )

    print("\nReal cost parameter comparison completed.")
