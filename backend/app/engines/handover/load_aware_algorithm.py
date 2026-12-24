
from math import isfinite

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import (
    HandoverDecision,
    HandoverType,
)


class LoadAwareHandoverAlgorithm:
    """
    Selects the most suitable target base station using:
    - Signal strength
    - Available capacity
    - Group fairness

    Backward compatible with the original two-weight configuration.
    """

    def __init__(
        self,
        signal_weight: float = 0.7,
        capacity_weight: float = 0.3,
        fairness_weight: float = 0.0,
        min_signal_dbm: float = -120.0,
        max_signal_dbm: float = -60.0
    ):
        self.min_signal_dbm = min_signal_dbm
        self.max_signal_dbm = max_signal_dbm

        if (
            not isfinite(min_signal_dbm)
            or not isfinite(max_signal_dbm)
            or min_signal_dbm >= max_signal_dbm
        ):
            raise ValueError("Invalid signal normalization range.")

        self.update_weights(
            signal_weight,
            capacity_weight,
            fairness_weight
        )

    def update_weights(
        self,
        signal_weight: float,
        capacity_weight: float,
        fairness_weight: float = 0.0
    ) -> None:
        """
        Update normalized decision weights dynamically.
        """

        weights = (
            signal_weight,
            capacity_weight,
            fairness_weight,
        )

        if any(
            not isinstance(weight, (int, float))
            or isinstance(weight, bool)
            or not isfinite(weight)
            for weight in weights
        ):
            raise ValueError("Weights must be finite numbers.")

        if any(weight < 0 for weight in weights):
            raise ValueError("Weights cannot be negative.")

        total_weight = sum(weights)

        if total_weight == 0:
            raise ValueError("At least one weight must be positive.")

        self.signal_weight = signal_weight / total_weight
        self.capacity_weight = capacity_weight / total_weight
        self.fairness_weight = fairness_weight / total_weight

    def normalize_signal(self, rsrp_dbm: float) -> float:
        """
        Normalize RSRP into the range [0, 1].
        """

        normalized = (
            (rsrp_dbm - self.min_signal_dbm)
            / (self.max_signal_dbm - self.min_signal_dbm)
        )

        return max(0.0, min(1.0, normalized))

    def calculate_capacity_score(
        self,
        station: BaseStation
    ) -> float:
        """
        Calculate the available capacity ratio.
        """

        if station.max_capacity <= 0:
            return 0.0

        available_capacity = (
            station.max_capacity - station.active_users
        )

        return max(
            0.0,
            min(1.0, available_capacity / station.max_capacity)
        )

    def calculate_fairness_score(
        self,
        group_signal_loss_db: float | None,
        signal_score: float
    ) -> float:
        """
        Give disadvantaged groups additional priority
        when evaluating candidates with better signal quality.

        A higher historical group signal loss increases the
        importance of candidate signal quality.
        """

        if group_signal_loss_db is None:
            return 0.0

        if (
            not isinstance(group_signal_loss_db, (int, float))
            or isinstance(group_signal_loss_db, bool)
            or not isfinite(group_signal_loss_db)
            or group_signal_loss_db < 0
        ):
            raise ValueError(
                "Group signal loss must be a finite non-negative number."
            )

        group_priority = max(
            0.0,
            min(1.0, group_signal_loss_db / 12.0)
        )

        return signal_score * group_priority

    def calculate_score(
        self,
        station: BaseStation,
        rsrp_dbm: float,
        group_signal_loss_db: float | None = None
    ) -> float:
        """
        Calculate the weighted score of a candidate station.
        """

        signal_score = self.normalize_signal(rsrp_dbm)

        capacity_score = self.calculate_capacity_score(
            station
        )

        fairness_score = self.calculate_fairness_score(
            group_signal_loss_db,
            signal_score
        )

        return (
            self.signal_weight * signal_score
            + self.capacity_weight * capacity_score
            + self.fairness_weight * fairness_score
        )

    def evaluate(
        self,
        device: MobileDevice,
        source_station: BaseStation,
        candidate_stations: list[BaseStation],
        candidate_rsrp_values: dict[str, float],
        group_signal_loss_db: float | None = None
    ) -> HandoverDecision | None:
        """
        Evaluate eligible candidates and select the highest-scoring station.
        """

        eligible_candidates = []

        for station in candidate_stations:

            if station.id == source_station.id:
                continue

            if station.active_users >= station.max_capacity:
                continue

            target_rsrp = candidate_rsrp_values.get(
                station.id
            )

            if target_rsrp is None:
                continue

            score = self.calculate_score(
                station=station,
                rsrp_dbm=target_rsrp,
                group_signal_loss_db=group_signal_loss_db
            )

            eligible_candidates.append(
                (station, target_rsrp, score)
            )

        if not eligible_candidates:
            return None

        target_station, target_rsrp, best_score = max(
            eligible_candidates,
            key=lambda item: item[2]
        )

        return HandoverDecision(
            device_id=device.id,
            source_station_id=source_station.id,
            target_station_id=target_station.id,
            handover_type=HandoverType.INTRA_FREQUENCY,
            source_rsrp_dbm=candidate_rsrp_values.get(
                source_station.id,
                -120.0
            ),
            target_rsrp_dbm=target_rsrp,
            reason=(
                f"Load-aware algorithm selected "
                f"{target_station.id}. "
                f"Combined score: {best_score:.4f}. "
                f"Signal weight: {self.signal_weight:.2f}, "
                f"capacity weight: {self.capacity_weight:.2f}, "
                f"fairness weight: {self.fairness_weight:.2f}."
            )
        )
