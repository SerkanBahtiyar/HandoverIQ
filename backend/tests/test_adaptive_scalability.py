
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


def create_scenario(device_count, station_count=5):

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

    devices = [
        MobileDevice(
            id=f"UE-{i:03d}",
            x=0,
            y=0,
            connected_station_id="BS-000"
        )
        for i in range(device_count)
    ]

    stations[0].active_users = device_count

    signals = {}

    for device_index in range(device_count):

        preferred_station = device_index % station_count

        signals[f"UE-{device_index:03d}"] = {
            f"BS-{station_index:03d}": (
                -70 - abs(
                    preferred_station - station_index
                ) * 5
            )
            for station_index in range(station_count)
        }

    return stations, devices, signals


def run_optimizer(optimizer_class, device_count, seed):

    stations, devices, signals = create_scenario(
        device_count=device_count,
        station_count=5
    )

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

    elapsed_ms = (perf_counter() - start) * 1000

    return {
        "cost": result["after"]["cost"]["total_cost"],
        "cost_reduction": result["optimization"]["cost_reduction"],
        "evaluated_moves": result["optimization"]["evaluated_moves"],
        "accepted_moves": result["optimization"]["accepted_moves"],
        "execution_time_ms": elapsed_ms
    }


def test_adaptive_scalability():

    device_counts = [5, 10, 20, 30, 50]

    optimizer_classes = {
        "classic": SimulatedAnnealingOptimizer,
        "adaptive": AdaptiveSimulatedAnnealing
    }

    print("\nAdaptive Simulated Annealing Scalability")

    for device_count in device_counts:

        print(f"\nDevice count: {device_count}")

        for name, optimizer_class in optimizer_classes.items():

            results = [
                run_optimizer(
                    optimizer_class,
                    device_count,
                    seed
                )
                for seed in range(5)
            ]

            summary = {
                "average_cost": round(
                    mean(r["cost"] for r in results), 6
                ),
                "average_cost_reduction": round(
                    mean(r["cost_reduction"] for r in results), 6
                ),
                "average_moves": round(
                    mean(r["evaluated_moves"] for r in results), 2
                ),
                "average_accepted_moves": round(
                    mean(r["accepted_moves"] for r in results), 2
                ),
                "average_execution_ms": round(
                    mean(r["execution_time_ms"] for r in results), 3
                )
            }

            print(name, summary)

            assert all(
                r["cost"] >= 0
                for r in results
            )

            assert all(
                r["cost_reduction"] >= 0
                for r in results
            )
