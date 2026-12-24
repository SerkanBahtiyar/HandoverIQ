
from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice

from app.engines.network.optimization_cost import OptimizationCost
from app.engines.network.hybrid_local_search_optimizer import (
    HybridLocalSearchOptimizer
)


def test_hybrid_local_search_uses_both_neighborhoods():

    stations = [
        BaseStation(
            id="BS-001",
            x=0,
            y=0,
            max_capacity=2,
            active_users=1
        ),
        BaseStation(
            id="BS-002",
            x=500,
            y=0,
            max_capacity=2,
            active_users=1
        )
    ]

    devices = [
        MobileDevice(
            id="UE-001",
            x=0,
            y=0,
            connected_station_id="BS-001"
        ),
        MobileDevice(
            id="UE-002",
            x=500,
            y=0,
            connected_station_id="BS-002"
        )
    ]

    signals = {
        "UE-001": {
            "BS-001": -90.0,
            "BS-002": -70.0
        },
        "UE-002": {
            "BS-001": -70.0,
            "BS-002": -90.0
        }
    }

    cost_function = OptimizationCost(
        load_weight=0.80,
        signal_weight=0.18,
        handover_weight=0.02
    )

    optimizer = HybridLocalSearchOptimizer(
        minimum_signal_dbm=-110.0,
        max_iterations=100,
        cost_function=cost_function
    )

    result = optimizer.optimize(
        devices=devices,
        stations=stations,
        signal_values=signals
    )

    print("\n" + "=" * 75)
    print("HYBRID LOCAL SEARCH TEST")
    print("=" * 75)

    print("Before:", result["before"])
    print("After:", result["after"])
    print("Optimization:", result["optimization"])
    print("Assignments:", result["assignments"])

    before_cost = result["before"]["cost"]["total_cost"]
    after_cost = result["after"]["cost"]["total_cost"]

    optimization = result["optimization"]

    assert after_cost < before_cost

    assert optimization["accepted_swaps"] > 0

    assert optimization["evaluated_swaps"] > 0

    assert (
        result["assignments"][0]["recommended_station_id"]
        == "BS-002"
    )

    assert (
        result["assignments"][1]["recommended_station_id"]
        == "BS-001"
    )

    assert result["after"]["user_counts"] == {
        "BS-001": 1,
        "BS-002": 1
    }

    print("\nHYBRID LOCAL SEARCH TEST PASSED")
