
from app.engines.handover.adaptive_weight_engine import (
    AdaptiveWeightEngine,
    AdaptiveWeights,
)
from app.engines.handover.group_performance_tracker import (
    GroupPerformance,
    GroupPerformanceTracker,
)


class AdaptiveHandoverController:
    """
    Coordinates group performance tracking and adaptive
    handover weight calculation.

    Responsibilities:
    - Collect group-level signal loss observations.
    - Filter groups with insufficient observations.
    - Calculate adaptive signal, capacity and fairness weights.
    - Reset collected performance observations.
    """

    def __init__(
        self,
        min_group_samples: int = 5,
    ):

        self.performance_tracker = GroupPerformanceTracker(
            min_samples=min_group_samples
        )

        self.weight_engine = AdaptiveWeightEngine()

    def record_performance(
        self,
        group_name: str,
        best_possible_rsrp_dbm: float,
        assigned_rsrp_dbm: float,
    ) -> GroupPerformance:
        """
        Record a device group's signal quality observation.
        """

        return self.performance_tracker.record(
            group_name=group_name,
            best_possible_rsrp_dbm=best_possible_rsrp_dbm,
            assigned_rsrp_dbm=assigned_rsrp_dbm,
        )

    def calculate_weights(
        self,
        station_utilizations: list[float],
    ) -> AdaptiveWeights:
        """
        Calculate adaptive weights using network load
        and sufficiently sampled group performance data.
        """

        group_signal_losses = (
            self.performance_tracker.get_group_signal_losses()
        )

        return self.weight_engine.calculate_weights(
            station_utilizations=station_utilizations,
            group_signal_losses=group_signal_losses,
        )

    def get_group_performance(
        self,
        group_name: str,
    ) -> GroupPerformance:
        """
        Return performance statistics for a device group.
        """

        return self.performance_tracker.get_group_performance(
            group_name
        )

    def get_all_group_performance(
        self,
    ) -> dict[str, GroupPerformance]:
        """
        Return a snapshot of all tracked device groups.
        """

        return self.performance_tracker.get_all_performance()

    def get_group_sample_counts(self) -> dict[str, int]:
        """
        Return the number of observations collected per group.
        """

        return self.performance_tracker.get_sample_counts()

    def reset_performance(
        self,
        group_name: str | None = None,
    ) -> None:
        """
        Reset one group or all collected performance data.
        """

        self.performance_tracker.reset(group_name)
