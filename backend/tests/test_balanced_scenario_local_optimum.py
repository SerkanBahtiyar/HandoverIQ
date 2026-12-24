
import random
from statistics import mean

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice

from app.engines.network.optimization_cost import OptimizationCost
from app.engines.network.local_search_optimizer import LocalSearchOptimizer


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
            difference = abs(preferred_station - station_index)
            noise = rng.uniform(-2.0, 2.0)
            rsrp = -68 - difference * 7 + noise

            signals[device_id][
                f"BS-{station_index:03d}"
            ] = round(rsrp, 2)

    return stations, devices, signals


def test_balanced_scenario_local_optimum():

    cost_function = OptimizationCost(
        load_weight=0.80,
        signal_weight=0.15,
        handover_weight=0.05
    )

    print("\n" + "=" * 80)
    print("BALANCED SCENARIO - LOCAL OPTIMUM ANALYSIS")
    print("=" * 80)

    for device_count in DEVICE_COUNTS:

        initial_costs = []
        final_costs = []
        cost_reductions = []

        evaluated_moves = []
        accepted_moves = []

        local_optimum_count = 0
        improvement_count = 0

        print(f"\nDEVICE COUNT: {device_count}")
        print("-" * 80)

        for seed in SEEDS:

            stations, devices, signals = create_balanced_scenario(
                device_count,
                seed
            )

            optimizer = LocalSearchOptimizer(
                minimum_signal_dbm=-110.0,
                max_iterations=100,
                cost_function=cost_function
            )

            result = optimizer.optimize(
                devices=devices,
                stations=stations,
                signal_values=signals
            )

            before_cost = result["before"]["cost"]["total_cost"]
            after_cost = result["after"]["cost"]["total_cost"]

            optimization_details = result["optimization"]

            run_evaluated_moves = optimization_details["evaluated_moves"]
            run_accepted_moves = optimization_details["accepted_moves"]

            reduction = before_cost - after_cost

            initial_costs.append(before_cost)
            final_costs.append(after_cost)
            cost_reductions.append(reduction)

            evaluated_moves.append(run_evaluated_moves)
            accepted_moves.append(run_accepted_moves)

            if run_accepted_moves == 0:
                local_optimum_count += 1

            if reduction > 1e-12:
                improvement_count += 1

        print(
            "Average initial cost:",
            round(mean(initial_costs), 6)
        )

        print(
            "Average final cost:",
            round(mean(final_costs), 6)
        )

        print(
            "Average cost reduction:",
            round(mean(cost_reductions), 6)
        )

        print(
            "Average evaluated moves:",
            round(mean(evaluated_moves), 2)
        )

        print(
            "Average accepted moves:",
            round(mean(accepted_moves), 2)
        )

        print(
            "Runs with zero accepted moves:",
            f"{local_optimum_count}/{len(SEEDS)}"
        )

        print(
            "Zero-acceptance rate:",
            round(
                local_optimum_count / len(SEEDS) * 100,
                2
            ),
            "%"
        )

        print(
            "Runs with cost improvement:",
            f"{improvement_count}/{len(SEEDS)}"
        )

        print(
            "Cost improvement rate:",
            round(
                improvement_count / len(SEEDS) * 100,
                2
            ),
            "%"
        )

        assert all(
            final <= initial + 1e-12
            for initial, final in zip(initial_costs, final_costs)
        )

    print("\n" + "=" * 80)
    print("LOCAL OPTIMUM ANALYSIS COMPLETED")
    print("=" * 80)
