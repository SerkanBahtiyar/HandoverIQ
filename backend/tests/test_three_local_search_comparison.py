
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
from app.engines.network.hybrid_local_search_optimizer import (
    HybridLocalSearchOptimizer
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


def run_optimizer(
    optimizer_class,
    device_count,
    seed,
    cost_function
):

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

    elapsed_ms = (
        time.perf_counter() - start_time
    ) * 1000

    before_cost = result["before"]["cost"]["total_cost"]
    after_cost = result["after"]["cost"]["total_cost"]

    optimization = result["optimization"]

    if optimizer_class == LocalSearchOptimizer:

        accepted_moves = optimization["accepted_moves"]
        evaluated_moves = optimization["evaluated_moves"]

    elif optimizer_class == SwapLocalSearchOptimizer:

        accepted_moves = optimization["accepted_moves"]
        evaluated_moves = optimization["evaluated_moves"]

    else:

        accepted_moves = (
            optimization["accepted_single_moves"]
            + optimization["accepted_swaps"]
        )

        evaluated_moves = (
            optimization["evaluated_single_moves"]
            + optimization["evaluated_swaps"]
        )

    return {
        "initial_cost": before_cost,
        "final_cost": after_cost,
        "reduction": before_cost - after_cost,
        "accepted_moves": accepted_moves,
        "evaluated_moves": evaluated_moves,
        "elapsed_ms": elapsed_ms,
        "details": optimization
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


def print_summary(name, summary):

    print(f"\n{name}")

    for key, value in summary.items():
        print(f"{key}: {value:.6f}")


def test_three_local_search_algorithms():

    cost_function = OptimizationCost(
        load_weight=0.80,
        signal_weight=0.15,
        handover_weight=0.05
    )

    algorithms = {
        "LOCAL SEARCH": LocalSearchOptimizer,
        "SWAP LOCAL SEARCH": SwapLocalSearchOptimizer,
        "HYBRID LOCAL SEARCH": HybridLocalSearchOptimizer
    }

    print("\n" + "=" * 100)
    print("THREE LOCAL SEARCH ALGORITHMS COMPARISON")
    print("=" * 100)

    for device_count in DEVICE_COUNTS:

        all_results = {
            name: []
            for name in algorithms
        }

        print(f"\nDEVICE COUNT: {device_count}")
        print("-" * 100)

        for seed in SEEDS:

            for name, optimizer_class in algorithms.items():

                result = run_optimizer(
                    optimizer_class=optimizer_class,
                    device_count=device_count,
                    seed=seed,
                    cost_function=cost_function
                )

                all_results[name].append(result)

                assert (
                    result["final_cost"]
                    <= result["initial_cost"] + 1e-12
                ), (
                    f"{name} increased cost "
                    f"for {device_count} devices, seed {seed}"
                )

        summaries = {}

        for name, results in all_results.items():

            summary = summarize_results(results)
            summaries[name] = summary

            print_summary(name, summary)

        print("\nFINAL COST RANKING")

        ranking = sorted(
            summaries.items(),
            key=lambda item: item[1]["average_final_cost"]
        )

        for rank, (name, summary) in enumerate(ranking, start=1):

            print(
                f"{rank}. {name}: "
                f"{summary['average_final_cost']:.6f}"
            )

        print("\nRUNTIME COMPARISON")

        for name, summary in summaries.items():

            print(
                f"{name}: "
                f"{summary['average_time_ms']:.3f} ms"
            )

        print("\nIMPROVEMENT RATE COMPARISON")

        for name, summary in summaries.items():

            print(
                f"{name}: "
                f"{summary['improvement_rate']:.2f}%"
            )

    print("\n" + "=" * 100)
    print("THREE ALGORITHM COMPARISON COMPLETED")
    print("=" * 100)
