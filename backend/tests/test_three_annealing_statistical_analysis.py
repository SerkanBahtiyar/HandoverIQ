
from time import perf_counter
from statistics import mean, stdev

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


DEVICE_COUNTS = [10, 20, 30, 50, 100]
SEEDS = range(30)
STATION_COUNT = 5


def create_scenario(device_count):

    stations = [
        BaseStation(
            id=f"BS-{i:03d}",
            x=i * 500,
            y=0,
            max_capacity=device_count,
            active_users=0
        )
        for i in range(STATION_COUNT)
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

        preferred_station = device_index % STATION_COUNT

        device_id = f"UE-{device_index:03d}"

        signals[device_id] = {}

        for station_index in range(STATION_COUNT):

            distance_difference = abs(
                preferred_station - station_index
            )

            signals[device_id][
                f"BS-{station_index:03d}"
            ] = -70 - distance_difference * 5

    return stations, devices, signals


def create_cost_function():

    return OptimizationCost(
        load_weight=0.80,
        signal_weight=0.15,
        handover_weight=0.05
    )


def create_optimizer(name, optimizer_class, seed):

    parameters = {
        "initial_temperature": 2.0,
        "minimum_temperature": 0.01,
        "cooling_rate": 0.90,
        "iterations_per_temperature": 25,
        "random_seed": seed,
        "cost_function": create_cost_function()
    }

    if name == "feedback_adaptive_sa":
        parameters.update({
            "target_acceptance_rate": 0.25,
            "adaptation_strength": 0.5
        })

    return optimizer_class(**parameters)


def test_three_annealing_statistical_analysis():

    optimizer_classes = {
        "classic_sa": SimulatedAnnealingOptimizer,
        "adaptive_sa": AdaptiveSimulatedAnnealing,
        "feedback_adaptive_sa": FeedbackAdaptiveAnnealing
    }

    all_results = {}

    for device_count in DEVICE_COUNTS:

        print(f"\n{'=' * 70}")
        print(f"STATISTICAL ANALYSIS - {device_count} DEVICES")
        print(f"{'=' * 70}")

        all_results[device_count] = {}

        for name, optimizer_class in optimizer_classes.items():

            costs = []
            reductions = []
            execution_times = []
            evaluated_moves = []
            success_count = 0

            for seed in SEEDS:

                stations, devices, signals = create_scenario(
                    device_count
                )

                optimizer = create_optimizer(
                    name,
                    optimizer_class,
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

                costs.append(final_cost)
                reductions.append(initial_cost - final_cost)
                execution_times.append(elapsed_ms)

                evaluated_moves.append(
                    result["optimization"]["evaluated_moves"]
                )

                if final_cost < initial_cost:
                    success_count += 1

            metrics = {
                "runs": len(SEEDS),
                "success_rate_percent": round(
                    success_count / len(SEEDS) * 100, 2
                ),
                "average_cost": round(mean(costs), 6),
                "cost_std_dev": round(
                    stdev(costs), 6
                ),
                "best_cost": round(min(costs), 6),
                "worst_cost": round(max(costs), 6),
                "average_reduction": round(
                    mean(reductions), 6
                ),
                "average_moves": round(
                    mean(evaluated_moves), 2
                ),
                "moves_std_dev": round(
                    stdev(evaluated_moves), 2
                ),
                "average_execution_ms": round(
                    mean(execution_times), 3
                ),
                "execution_std_dev_ms": round(
                    stdev(execution_times), 3
                )
            }

            all_results[device_count][name] = metrics

            print(f"\n{name.upper()}")

            for metric, value in metrics.items():
                print(f"{metric}: {value}")

    print("\nSTATISTICAL ANALYSIS COMPLETED")

    for device_count in DEVICE_COUNTS:

        for metrics in all_results[device_count].values():

            assert metrics["runs"] == 30
            assert metrics["success_rate_percent"] >= 0
            assert metrics["average_cost"] <= 0.1375
            assert metrics["average_execution_ms"] > 0


