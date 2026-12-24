
from time import perf_counter

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice

from app.engines.network.local_search_optimizer import LocalSearchOptimizer
from app.engines.network.optimization_cost import OptimizationCost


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

    # All devices initially connected to the first station.
    stations[0].active_users = device_count

    signals = {}

    for device_index, device in enumerate(devices):
        signals[device.id] = {}

        # Each device has a preferred station.
        preferred_station = device_index % station_count

        for station_index, station in enumerate(stations):
            distance = abs(preferred_station - station_index)

            signals[device.id][station.id] = (
                -70.0 - distance * 5
            )

    return stations, devices, signals


def test_local_search_scalability():
    scenario_sizes = [10, 20, 30]

    cost = OptimizationCost(
        load_weight=0.80,
        signal_weight=0.15,
        handover_weight=0.05
    )

    optimizer = LocalSearchOptimizer(
        max_iterations=100,
        cost_function=cost
    )

    print("\nLOCAL SEARCH SCALABILITY RESULTS")

    for device_count in scenario_sizes:
        stations, devices, signals = create_scenario(device_count)

        start_time = perf_counter()

        result = optimizer.optimize(
            devices,
            stations,
            signals
        )

        elapsed_ms = (perf_counter() - start_time) * 1000

        before_cost = result["before"]["cost"]["total_cost"]
        after_cost = result["after"]["cost"]["total_cost"]

        print(f"\nDEVICES: {device_count}")
        print(f"Execution time: {elapsed_ms:.3f} ms")

        print(
            "Evaluated moves:",
            result["optimization"]["evaluated_moves"]
        )

        print(
            "Accepted moves:",
            result["optimization"]["accepted_moves"]
        )

        print(f"Before cost: {before_cost}")
        print(f"After cost: {after_cost}")

        print(
            "Cost reduction:",
            result["optimization"]["cost_reduction"]
        )

        print(
            "Final user counts:",
            result["after"]["user_counts"]
        )

        # Verify that optimization improved the result.
        assert after_cost < before_cost

        # Verify that all devices are assigned.
        assert len(result["assignments"]) == device_count

        # Verify that total user count is preserved.
        assert sum(
            result["after"]["user_counts"].values()
        ) == device_count

        # Verify station capacity constraints.
        assert all(
            result["after"]["user_counts"][station.id]
            <= station.max_capacity
            for station in stations
        )

        # Verify that no device is assigned to an unknown station.
        assert all(
            assignment["recommended_station_id"]
            in {station.id for station in stations}
            for assignment in result["assignments"]
        )

        assert result["optimization"]["status"] == "improved"

    print("\nAll scalability scenarios passed.")
