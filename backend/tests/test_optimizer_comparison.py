
from time import perf_counter

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice

from app.engines.network.optimization_cost import OptimizationCost
from app.engines.network.multi_user_optimizer import MultiUserOptimizer
from app.engines.network.local_search_optimizer import LocalSearchOptimizer


def create_scenario(device_count: int, station_count: int = 5):
    stations = [
        BaseStation(
            id=f"BS-{i:03}",
            x=i * 100,
            y=0,
            max_capacity=device_count,
            active_users=0
        )
        for i in range(station_count)
    ]

    devices = [
        MobileDevice(
            id=f"UE-{i:03}",
            x=i * 10,
            y=0,
            connected_station_id="BS-000"
        )
        for i in range(device_count)
    ]

    stations[0].active_users = device_count

    signals = {}

    for device_index, device in enumerate(devices):
        signals[device.id] = {}

        for station_index, station in enumerate(stations):
            signals[device.id][station.id] = (
                -70.0 - abs(device_index - station_index) * 5
            )

    return stations, devices, signals


def measure_algorithm(optimizer, devices, stations, signals, algorithm_name):
    start_time = perf_counter()

    result = optimizer.optimize(
        devices,
        stations,
        signals
    )

    elapsed_ms = (perf_counter() - start_time) * 1000

    if algorithm_name == "exhaustive":
        evaluated = result["optimization"]["evaluated_combinations"]
    else:
        evaluated = result["optimization"]["evaluated_moves"]

    return {
        "algorithm": algorithm_name,
        "elapsed_ms": round(elapsed_ms, 3),
        "evaluated_candidates": evaluated,
        "total_cost": result["after"]["cost"]["total_cost"],
        "status": result["optimization"]["status"]
    }


def test_optimizer_comparison():
    scenario_sizes = [3, 5, 7]

    print("\nALGORITHM COMPARISON RESULTS")

    for device_count in scenario_sizes:
        stations, devices, signals = create_scenario(device_count)

        cost = OptimizationCost(
            load_weight=0.80,
            signal_weight=0.15,
            handover_weight=0.05
        )

        exhaustive = MultiUserOptimizer(
            max_devices=10,
            cost_function=cost
        )

        local_search = LocalSearchOptimizer(
            cost_function=cost
        )

        exhaustive_result = measure_algorithm(
            exhaustive,
            devices,
            stations,
            signals,
            "exhaustive"
        )

        local_result = measure_algorithm(
            local_search,
            devices,
            stations,
            signals,
            "local_search"
        )

        print(f"\nDEVICE COUNT: {device_count}")

        for result in [exhaustive_result, local_result]:
            print(
                f"{result['algorithm']} | "
                f"Time: {result['elapsed_ms']} ms | "
                f"Candidates: {result['evaluated_candidates']} | "
                f"Cost: {result['total_cost']} | "
                f"Status: {result['status']}"
            )

        print(
            "Cost difference:",
            round(
                abs(
                    exhaustive_result["total_cost"]
                    - local_result["total_cost"]
                ),
                6
            )
        )

        assert (
            local_result["total_cost"]
            <= exhaustive_result["total_cost"] + 1e-6
        )
