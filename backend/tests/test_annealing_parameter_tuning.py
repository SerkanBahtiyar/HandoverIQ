
from time import perf_counter

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice

from app.engines.network.simulated_annealing_optimizer import (
    SimulatedAnnealingOptimizer
)


class LocalOptimumTrapCost:
    def calculate_total_cost(
        self,
        stations,
        user_counts,
        devices,
        assignments,
        rsrp_values
    ):
        assigned_stations = set(assignments.values())

        if assigned_stations == {"BS-001"}:
            total_cost = 0.1
        elif assigned_stations == {"BS-002"}:
            total_cost = 0.0
        else:
            total_cost = 1.0

        return {
            "total_cost": total_cost,
            "components": {"trap_cost": total_cost},
            "weights": {"trap_cost": 1.0}
        }


def create_scenario():
    stations = [
        BaseStation(
            id="BS-001",
            x=0,
            y=0,
            max_capacity=3,
            active_users=3
        ),
        BaseStation(
            id="BS-002",
            x=100,
            y=0,
            max_capacity=3,
            active_users=0
        )
    ]

    devices = [
        MobileDevice(
            id=f"UE-{i:03}",
            x=i * 10,
            y=0,
            connected_station_id="BS-001"
        )
        for i in range(1, 4)
    ]

    signals = {
        device.id: {
            "BS-001": -75.0,
            "BS-002": -80.0
        }
        for device in devices
    }

    return stations, devices, signals


def test_annealing_parameter_tuning():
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

    print("\nANNEALING PARAMETER TUNING")

    print(
        f"{'Configuration':<22}"
        f"{'Success':<12}"
        f"{'Avg Time (ms)':<16}"
        f"{'Avg Moves':<12}"
    )

    for config in configurations:
        successful_runs = 0
        total_time = 0.0
        total_moves = 0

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
                cost_function=LocalOptimumTrapCost()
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

            total_time += elapsed_ms

            total_moves += result["optimization"]["evaluated_moves"]

            if result["after"]["cost"]["total_cost"] == 0.0:
                successful_runs += 1

        average_time = total_time / len(seeds)
        average_moves = total_moves / len(seeds)
        success_rate = successful_runs / len(seeds) * 100

        print(
            f"{config['name']:<22}"
            f"{success_rate:>6.1f}%     "
            f"{average_time:>9.3f}       "
            f"{average_moves:>8.1f}"
        )

    print("\nParameter comparison completed.")
