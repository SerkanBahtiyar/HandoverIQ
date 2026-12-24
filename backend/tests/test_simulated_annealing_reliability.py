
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


def test_simulated_annealing_reliability():
    seeds = list(range(30))

    successful_runs = 0
    failed_runs = 0

    results = []

    print("\nSIMULATED ANNEALING RELIABILITY TEST")

    for seed in seeds:
        stations, devices, signals = create_scenario()

        optimizer = SimulatedAnnealingOptimizer(
            initial_temperature=2.0,
            cooling_rate=0.90,
            minimum_temperature=0.01,
            iterations_per_temperature=100,
            random_seed=seed,
            cost_function=LocalOptimumTrapCost()
        )

        result = optimizer.optimize(
            devices,
            stations,
            signals
        )

        final_cost = result["after"]["cost"]["total_cost"]

        success = final_cost == 0.0

        if success:
            successful_runs += 1
        else:
            failed_runs += 1

        results.append(final_cost)

        print(
            f"Seed: {seed:02d} | "
            f"Final cost: {final_cost:.3f} | "
            f"Success: {success}"
        )

    success_rate = (
        successful_runs / len(seeds)
    ) * 100

    print("\nRELIABILITY SUMMARY")
    print("Total runs:", len(seeds))
    print("Successful runs:", successful_runs)
    print("Failed runs:", failed_runs)
    print(f"Success rate: {success_rate:.2f}%")
    print("Best cost:", min(results))
    print("Worst cost:", max(results))

    assert successful_runs + failed_runs == len(seeds)
    assert 0 <= success_rate <= 100
    assert min(results) == 0.0
