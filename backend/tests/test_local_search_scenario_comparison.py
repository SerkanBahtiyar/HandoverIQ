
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
SEEDS = range(10)

SCENARIOS = [
    "balanced",
    "concentrated",
    "two_hotspots"
]

ALGORITHMS = {
    "LOCAL SEARCH": LocalSearchOptimizer,
    "SWAP LOCAL SEARCH": SwapLocalSearchOptimizer,
    "HYBRID LOCAL SEARCH": HybridLocalSearchOptimizer
}


def create_scenario(device_count, seed, scenario_name):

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

            concentrated_limit = int(device_count * 0.80)

            if i < concentrated_limit:
                initial_station = 0
            else:
                initial_station = 1 + (i % (station_count - 1))

            preferred_station = (i + seed) % station_count

        elif scenario_name == "two_hotspots":

            initial_station = i % 2
            preferred_station = (i + seed) % 2

        else:
            raise ValueError(
                f"Unknown scenario: {scenario_name}"
            )

        connected_station_id = (
            f"BS-{initial_station:03d}"
        )

        devices.append(
            MobileDevice(
                id=device_id,
                x=float(i * 10),
                y=0.0,
                connected_station_id=connected_station_id
            )
        )

        stations[initial_station].active_users += 1

        signals[device_id] = {}

        for station_index in range(station_count):

            difference = abs(
                preferred_station - station_index
            )

            if scenario_name == "two_hotspots":
                # İki yoğunluk merkezinin dışındaki
                # istasyonlarda sinyal daha zayıf.
                rsrp = -68 - difference * 7

            else:
                rsrp = -68 - difference * 7

            noise = rng.uniform(-2.0, 2.0)

            signals[device_id][
                f"BS-{station_index:03d}"
            ] = round(rsrp + noise, 2)

    return stations, devices, signals


def run_optimizer(
    optimizer_class,
    device_count,
    seed,
    scenario_name,
    cost_function
):

    stations, devices, signals = create_scenario(
        device_count=device_count,
        seed=seed,
        scenario_name=scenario_name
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
        "elapsed_ms": elapsed_ms
    }


def summarize(results):

    return {
        "average_initial_cost": mean(
            r["initial_cost"] for r in results
        ),
        "average_final_cost": mean(
            r["final_cost"] for r in results
        ),
        "average_reduction": mean(
            r["reduction"] for r in results
        ),
        "improvement_rate": (
            sum(r["reduction"] > 1e-12 for r in results)
            / len(results)
            * 100
        ),
        "average_accepted_moves": mean(
            r["accepted_moves"] for r in results
        ),
        "average_evaluated_moves": mean(
            r["evaluated_moves"] for r in results
        ),
        "average_time_ms": mean(
            r["elapsed_ms"] for r in results
        )
    }


def print_summary(name, summary):

    print(f"\n{name}")

    for key, value in summary.items():
        print(f"{key}: {value:.6f}")


def test_local_search_scenario_comparison():

    cost_function = OptimizationCost(
        load_weight=0.80,
        signal_weight=0.15,
        handover_weight=0.05
    )

    print("\n" + "=" * 100)
    print("LOCAL SEARCH ALGORITHMS - SCENARIO COMPARISON")
    print("=" * 100)

    for scenario_name in SCENARIOS:

        print("\n" + "#" * 100)
        print(f"SCENARIO: {scenario_name.upper()}")
        print("#" * 100)

        for device_count in DEVICE_COUNTS:

            all_results = {
                name: []
                for name in ALGORITHMS
            }

            print(
                f"\nDEVICE COUNT: {device_count}"
            )
            print("-" * 100)

            for seed in SEEDS:

                for name, optimizer_class in ALGORITHMS.items():

                    result = run_optimizer(
                        optimizer_class=optimizer_class,
                        device_count=device_count,
                        seed=seed,
                        scenario_name=scenario_name,
                        cost_function=cost_function
                    )

                    all_results[name].append(result)

                    assert (
                        result["final_cost"]
                        <= result["initial_cost"] + 1e-12
                    ), (
                        f"{name} increased cost: "
                        f"scenario={scenario_name}, "
                        f"devices={device_count}, seed={seed}"
                    )

            summaries = {}

            for name, results in all_results.items():

                summary = summarize(results)
                summaries[name] = summary

                print_summary(name, summary)

            print("\nFINAL COST RANKING")

            ranking = sorted(
                summaries.items(),
                key=lambda item: (
                    item[1]["average_final_cost"]
                )
            )

            for rank, (name, summary) in enumerate(
                ranking,
                start=1
            ):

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

            print("\nIMPROVEMENT RATE")

            for name, summary in summaries.items():

                print(
                    f"{name}: "
                    f"{summary['improvement_rate']:.2f}%"
                )

    print("\n" + "=" * 100)
    print("SCENARIO COMPARISON COMPLETED")
    print("=" * 100)
