
from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice

from app.engines.network.local_search_optimizer import LocalSearchOptimizer
from app.engines.network.simulated_annealing_optimizer import (
    SimulatedAnnealingOptimizer
)


class LocalOptimumTrapCost:
    """
    Artificial non-convex objective function.

    All devices at BS-001: cost 0.1
    Mixed assignments: cost 1.0
    All devices at BS-002: cost 0.0
    """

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
            "components": {
                "trap_cost": total_cost
            },
            "weights": {
                "trap_cost": 1.0
            }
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


def test_local_optimum_escape():
    stations, devices, signals = create_scenario()

    cost_function = LocalOptimumTrapCost()

    local_search = LocalSearchOptimizer(
        cost_function=cost_function
    )

    simulated_annealing = SimulatedAnnealingOptimizer(
        initial_temperature=2.0,
        cooling_rate=0.90,
        minimum_temperature=0.01,
        iterations_per_temperature=100,
        random_seed=42,
        cost_function=cost_function
    )

    local_result = local_search.optimize(
        devices,
        stations,
        signals
    )

    annealing_result = simulated_annealing.optimize(
        devices,
        stations,
        signals
    )

    local_cost = local_result["after"]["cost"]["total_cost"]

    annealing_cost = (
        annealing_result["after"]["cost"]["total_cost"]
    )

    print("\nLOCAL OPTIMUM ESCAPE TEST")

    print("\nLOCAL SEARCH")
    print("Final cost:", local_cost)
    print("Assignments:", local_result["assignments"])
    print("Optimization:", local_result["optimization"])

    print("\nSIMULATED ANNEALING")
    print("Final cost:", annealing_cost)
    print("Assignments:", annealing_result["assignments"])
    print("Optimization:", annealing_result["optimization"])

    print("\nCOMPARISON")
    print("Local Search cost:", local_cost)
    print("Simulated Annealing cost:", annealing_cost)

    assert local_cost == 0.1
    assert annealing_cost == 0.0

    assert all(
        assignment["recommended_station_id"] == "BS-002"
        for assignment in annealing_result["assignments"]
    )

    print("\nSimulated Annealing escaped the local optimum.")
