
import random
import time
from statistics import mean

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice

from app.engines.network.optimization_cost import OptimizationCost
from app.engines.network.local_search_optimizer import LocalSearchOptimizer
from app.engines.network.swap_local_search_optimizer import (
    SwapLocalSearchOptimizer
)


DEVICE_COUNTS = [10, 30, 50, 100]
SEEDS = range(20)


def create_balanced_scenario(device_count, seed):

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
        initial_station = i % station_count
        preferred_station = (i * 2 + seed) % station_count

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

            difference = abs(
                preferred_station - station_index
            )

            noise = rng.uniform(-2.0, 2.0)

            rsrp = -68 - difference * 7 + noise

            signals[device_id][
                f"BS-{station_index:03d}"
            ] = round(rsrp, 2)

    return stations, devices, signals


def run_optimizer(optimizer_class, device_count, seed, cost_function):

    stations, devices, signals = create_balanced_scenario(
        device_count,
        seed
    )

    optimizer = optimizer_class(
        minimum_signal_dbm=-110.0,
        max_iterations=100,
        cost_function=cost_function
    )

    start_time = time.perf_counter()

    result = optimizer.optimize(
        devices=devices,
        stations=stations,
        signal_values=signals
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    before_cost = result["before"]["cost"]["total_cost"]
    after_cost = result["after"]["cost"]["total_cost"]

    return {
        "initial_cost": before_cost,
        "final_cost": after_cost,
        "reduction": before_cost - after_cost,
        "accepted_moves": result["optimization"]["accepted_moves"],
        "evaluated_moves": result["optimization"]["evaluated_moves"],
        "elapsed_ms": elapsed_ms
    }


def summarize_results(results):

    return {
        "average_initial_cost": mean(
            item["initial_cost"] for item in results
        ),
        "average_final_cost": mean(
            item["final_cost"] for item in results
        ),
        "average_reduction": mean(
            item["reduction"] for item in results
        ),
        "improvement_rate": (
            sum(
                item["reduction"] > 1e-12
                for item in results
            )
            / len(results)
            * 100
        ),
        "average_accepted_moves": mean(
            item["accepted_moves"] for item in results
        ),
        "average_evaluated_moves": mean(
            item["evaluated_moves"] for item in results
        ),
        "average_time_ms": mean(
            item["elapsed_ms"] for item in results
        )
    }


def test_local_search_vs_swap_local_search():

    cost_function = OptimizationCost(
        load_weight=0.80,
        signal_weight=0.15,
        handover_weight=0.05
    )

    print("\n" + "=" * 100)
    print("LOCAL SEARCH VS SWAP LOCAL SEARCH")
    print("=" * 100)

    for device_count in DEVICE_COUNTS:

        local_results = []
        swap_results = []

        print(f"\nDEVICE COUNT: {device_count}")
        print("-" * 100)

        for seed in SEEDS:

            local_result = run_optimizer(
                LocalSearchOptimizer,
                device_count,
                seed,
                cost_function
            )

            swap_result = run_optimizer(
                SwapLocalSearchOptimizer,
                device_count,
                seed,
                cost_function
            )

            local_results.append(local_result)
            swap_results.append(swap_result)

            assert (
                local_result["final_cost"]
                <= local_result["initial_cost"] + 1e-12
            )

            assert (
                swap_result["final_cost"]
                <= swap_result["initial_cost"] + 1e-12
            )

        local_summary = summarize_results(local_results)
        swap_summary = summarize_results(swap_results)

        print("\nLOCAL SEARCH")
        for key, value in local_summary.items():
            print(f"{key}: {value:.6f}")

        print("\nSWAP LOCAL SEARCH")
        for key, value in swap_summary.items():
            print(f"{key}: {value:.6f}")

        print("\nCOMPARISON")

        print(
            "Final cost difference (Swap - Local):",
            round(
                swap_summary["average_final_cost"]
                - local_summary["average_final_cost"],
                6
            )
        )

        print(
            "Time difference (Swap - Local) ms:",
            round(
                swap_summary["average_time_ms"]
                - local_summary["average_time_ms"],
                3
            )
        )

        print(
            "Local improvement rate:",
            round(local_summary["improvement_rate"], 2),
            "%"
        )

        print(
            "Swap improvement rate:",
            round(swap_summary["improvement_rate"], 2),
            "%"
        )

    print("\n" + "=" * 100)
    print("COMPARISON COMPLETED")
    print("=" * 100)
