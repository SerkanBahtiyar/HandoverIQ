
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
from app.engines.network.feedback_adaptive_annealing import (
    FeedbackAdaptiveAnnealing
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


def create_cost_function():

    return OptimizationCost(
        load_weight=0.80,
        signal_weight=0.15,
        handover_weight=0.05
    )


def test_three_annealing_reliability():

    optimizer_classes = {
        "classic_sa": SimulatedAnnealingOptimizer,
        "adaptive_sa": AdaptiveSimulatedAnnealing,
        "feedback_adaptive_sa": FeedbackAdaptiveAnnealing
    }

    all_results = {}

    for name, optimizer_class in optimizer_classes.items():

        costs = []
        reductions = []
        execution_times = []
        evaluated_moves = []
        success_count = 0

        for seed in range(30):

            stations, devices, signals = create_scenario()

            optimizer_parameters = {
                "initial_temperature": 2.0,
                "minimum_temperature": 0.01,
                "cooling_rate": 0.90,
                "iterations_per_temperature": 25,
                "random_seed": seed,
                "cost_function": create_cost_function()
            }

            if name == "feedback_adaptive_sa":
                optimizer_parameters.update({
                    "target_acceptance_rate": 0.25,
                    "adaptation_strength": 0.5
                })

            optimizer = optimizer_class(
                **optimizer_parameters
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

            optimization = result["optimization"]

            costs.append(final_cost)
            reductions.append(initial_cost - final_cost)
            execution_times.append(elapsed_ms)

            evaluated_moves.append(
                optimization["evaluated_moves"]
            )

            if final_cost < initial_cost:
                success_count += 1

        all_results[name] = {
            "runs": 30,
            "success_rate_percent": round(
                success_count / 30 * 100, 2
            ),
            "average_final_cost": round(mean(costs), 6),
            "average_cost_reduction": round(
                mean(reductions), 6
            ),
            "best_final_cost": round(min(costs), 6),
            "worst_final_cost": round(max(costs), 6),
            "average_evaluated_moves": round(
                mean(evaluated_moves), 2
            ),
            "average_execution_ms": round(
                mean(execution_times), 3
            )
        }

    print("\nTHREE ANNEALING ALGORITHMS - 30 SEEDS")
    print("=" * 65)

    for name, metrics in all_results.items():

        print(f"\n{name.upper()}")

        for metric, value in metrics.items():
            print(f"{metric}: {value}")

    assert len(all_results) == 3

    for metrics in all_results.values():
        assert metrics["runs"] == 30
        assert metrics["success_rate_percent"] >= 0
        assert metrics["average_final_cost"] <= 0.1375
        assert metrics["average_execution_ms"] > 0
        assert metrics["average_evaluated_moves"] > 0
