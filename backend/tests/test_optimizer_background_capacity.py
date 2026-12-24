
from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice

from app.engines.network.optimization_cost import OptimizationCost
from app.engines.network.multi_user_optimizer import MultiUserOptimizer
from app.engines.network.local_search_optimizer import LocalSearchOptimizer
from app.engines.network.simulated_annealing_optimizer import (
    SimulatedAnnealingOptimizer
)
from app.engines.network.adaptive_simulated_annealing import (
    AdaptiveSimulatedAnnealing
)
from app.engines.network.feedback_adaptive_annealing import (
    FeedbackAdaptiveAnnealing
)
from app.engines.network.hybrid_local_search_optimizer import (
    HybridLocalSearchOptimizer
)
from app.engines.network.swap_local_search_optimizer import (
    SwapLocalSearchOptimizer
)


def create_scenario():

    stations = [
        BaseStation(
            id="BS-001",
            x=0,
            y=0,
            max_capacity=6,
            active_users=5
        ),
        BaseStation(
            id="BS-002",
            x=500,
            y=0,
            max_capacity=5,
            active_users=2
        ),
        BaseStation(
            id="BS-003",
            x=1000,
            y=0,
            max_capacity=5,
            active_users=1
        )
    ]

    devices = [
        MobileDevice(
            id=f"UE-00{i}",
            x=i * 10,
            y=0,
            connected_station_id="BS-001"
        )
        for i in range(1, 4)
    ]

    signal_values = {
        "UE-001": {
            "BS-001": -90.0,
            "BS-002": -70.0,
            "BS-003": -85.0
        },
        "UE-002": {
            "BS-001": -85.0,
            "BS-002": -80.0,
            "BS-003": -70.0
        },
        "UE-003": {
            "BS-001": -80.0,
            "BS-002": -75.0,
            "BS-003": -70.0
        }
    }

    return stations, devices, signal_values


def create_optimizers(cost_function):

    return {
        "multi_user": MultiUserOptimizer(
            max_devices=10,
            cost_function=cost_function
        ),

        "local_search": LocalSearchOptimizer(
            max_iterations=20,
            cost_function=cost_function
        ),

        "simulated_annealing": SimulatedAnnealingOptimizer(
            initial_temperature=2.0,
            minimum_temperature=0.5,
            cooling_rate=0.5,
            iterations_per_temperature=5,
            random_seed=42,
            cost_function=cost_function
        ),

        "adaptive_simulated_annealing": AdaptiveSimulatedAnnealing(
            initial_temperature=2.0,
            minimum_temperature=0.5,
            cooling_rate=0.5,
            iterations_per_temperature=5,
            adaptation_factor=0.1,
            random_seed=42,
            cost_function=cost_function
        ),

        "feedback_adaptive_annealing": FeedbackAdaptiveAnnealing(
            initial_temperature=2.0,
            minimum_temperature=0.5,
            cooling_rate=0.5,
            iterations_per_temperature=5,
            target_acceptance_rate=0.25,
            adaptation_strength=0.5,
            random_seed=42,
            cost_function=cost_function
        ),

        "hybrid_local_search": HybridLocalSearchOptimizer(
            max_iterations=20,
            cost_function=cost_function
        ),

        "swap_local_search": SwapLocalSearchOptimizer(
            max_iterations=20,
            cost_function=cost_function
        )
    }


def test_all_optimizers_preserve_background_users():

    cost_function = OptimizationCost(
        load_weight=0.80,
        signal_weight=0.15,
        handover_weight=0.05
    )

    optimizers = create_optimizers(cost_function)

    for name, optimizer in optimizers.items():

        stations, devices, signal_values = create_scenario()

        original_active_users = {
            station.id: station.active_users
            for station in stations
        }

        optimized_source_counts = {
            station.id: 0
            for station in stations
        }

        for device in devices:
            optimized_source_counts[
                device.connected_station_id
            ] += 1

        background_users = {
            station.id: (
                station.active_users
                - optimized_source_counts[station.id]
            )
            for station in stations
        }

        result = optimizer.optimize(
            devices=devices,
            stations=stations,
            signal_values=signal_values
        )

        # Before counts must include all existing users.
        assert result["before"]["user_counts"] == original_active_users, (
            f"{name}: incorrect initial user counts"
        )

        # Count optimized assignments independently.
        assigned_counts = {
            station.id: 0
            for station in stations
        }

        for assignment in result["assignments"]:
            assigned_counts[
                assignment["recommended_station_id"]
            ] += 1

        expected_counts = {
            station.id: (
                background_users[station.id]
                + assigned_counts[station.id]
            )
            for station in stations
        }

        actual_counts = result["after"]["user_counts"]

        # Background users must remain in their original stations.
        assert actual_counts == expected_counts, (
            f"{name}: background users were not preserved. "
            f"Expected {expected_counts}, got {actual_counts}"
        )

        # No station may exceed its capacity.
        for station in stations:
            assert 0 <= actual_counts[station.id] <= station.max_capacity, (
                f"{name}: capacity violation at {station.id}"
            )

        # Optimizers must not mutate the original station models.
        assert {
            station.id: station.active_users
            for station in stations
        } == original_active_users, (
            f"{name}: original station data was modified"
        )

        print(f"{name}: PASSED")
