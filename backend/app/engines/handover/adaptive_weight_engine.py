
from dataclasses import dataclass
from math import isfinite
from statistics import pstdev
from typing import Mapping, Sequence


@dataclass(frozen=True)
class AdaptiveWeights:
    signal: float
    capacity: float
    fairness: float

    def __post_init__(self):
        values = (
            self.signal,
            self.capacity,
            self.fairness,
        )

        if any(not isfinite(value) for value in values):
            raise ValueError("Weights must be finite.")

        if any(value < 0.0 for value in values):
            raise ValueError("Weights cannot be negative.")

        if abs(sum(values) - 1.0) > 1e-9:
            raise ValueError("Weights must sum to 1.0.")


class AdaptiveWeightEngine:
    """
    Calculates adaptive handover optimization weights.

    Objectives:
    - Signal quality
    - Base station capacity balance
    - Group-level signal fairness

    This class does not perform handover decisions.
    It only calculates the weights used by a future
    adaptive handover algorithm.
    """

    BASE_SIGNAL_WEIGHT = 0.70
    BASE_CAPACITY_WEIGHT = 0.20
    BASE_FAIRNESS_WEIGHT = 0.10

    # Load pressure parameters
    LOAD_WARNING_THRESHOLD = 0.65
    LOAD_IMBALANCE_SCALE = 0.25

    # Group signal-loss parameters
    FAIRNESS_WARNING_THRESHOLD_DB = 3.0
    FAIRNESS_CRITICAL_THRESHOLD_DB = 12.0

    # Maximum weight transferred from signal priority
    MAX_CAPACITY_TRANSFER = 0.20
    MAX_FAIRNESS_TRANSFER = 0.20

    def calculate_weights(
        self,
        station_utilizations: Sequence[float],
        group_signal_losses: Mapping[str, float],
    ) -> AdaptiveWeights:
        """
        Calculate adaptive weights from current network metrics.

        Args:
            station_utilizations:
                Utilization ratios between 0.0 and 1.0.

            group_signal_losses:
                Mean signal loss in dB for each device group.

        Returns:
            AdaptiveWeights containing normalized weights.
        """

        self._validate_inputs(
            station_utilizations,
            group_signal_losses,
        )

        load_pressure = self._calculate_load_pressure(
            station_utilizations
        )

        fairness_pressure = self._calculate_fairness_pressure(
            group_signal_losses
        )

        capacity_transfer = (
            self.MAX_CAPACITY_TRANSFER * load_pressure
        )

        fairness_transfer = (
            self.MAX_FAIRNESS_TRANSFER * fairness_pressure
        )

        signal_weight = (
            self.BASE_SIGNAL_WEIGHT
            - capacity_transfer
            - fairness_transfer
        )

        capacity_weight = (
            self.BASE_CAPACITY_WEIGHT
            + capacity_transfer
        )

        fairness_weight = (
            self.BASE_FAIRNESS_WEIGHT
            + fairness_transfer
        )

        return self._normalize_weights(
            signal_weight,
            capacity_weight,
            fairness_weight,
        )

    def _calculate_load_pressure(
        self,
        station_utilizations: Sequence[float],
    ) -> float:
        """
        Measure network load pressure using:

        - Maximum station utilization
        - Standard deviation of station utilization
        """

        if not station_utilizations:
            return 0.0

        maximum_utilization = max(
            station_utilizations
        )

        utilization_std = pstdev(
            station_utilizations
        )

        overload_pressure = self._clamp(
            (
                maximum_utilization
                - self.LOAD_WARNING_THRESHOLD
            )
            / (1.0 - self.LOAD_WARNING_THRESHOLD)
        )

        imbalance_pressure = self._clamp(
            utilization_std
            / self.LOAD_IMBALANCE_SCALE
        )

        return (
            0.60 * overload_pressure
            + 0.40 * imbalance_pressure
        )

    def _calculate_fairness_pressure(
        self,
        group_signal_losses: Mapping[str, float],
    ) -> float:
        """
        Calculate fairness pressure from the worst
        group's mean signal loss.
        """

        if not group_signal_losses:
            return 0.0

        worst_group_loss = max(
            group_signal_losses.values()
        )

        return self._clamp(
            (
                worst_group_loss
                - self.FAIRNESS_WARNING_THRESHOLD_DB
            )
            / (
                self.FAIRNESS_CRITICAL_THRESHOLD_DB
                - self.FAIRNESS_WARNING_THRESHOLD_DB
            )
        )

    def _normalize_weights(
        self,
        signal_weight: float,
        capacity_weight: float,
        fairness_weight: float,
    ) -> AdaptiveWeights:

        total = (
            signal_weight
            + capacity_weight
            + fairness_weight
        )

        if total <= 0.0:
            raise ValueError(
                "Total weight must be greater than zero."
            )

        return AdaptiveWeights(
            signal=signal_weight / total,
            capacity=capacity_weight / total,
            fairness=fairness_weight / total,
        )

    @staticmethod
    def _clamp(value: float) -> float:
        return max(0.0, min(1.0, value))

    @staticmethod
    def _validate_inputs(
        station_utilizations: Sequence[float],
        group_signal_losses: Mapping[str, float],
    ) -> None:

        if not isinstance(station_utilizations, Sequence):
            raise TypeError(
                "station_utilizations must be a sequence."
            )

        if not isinstance(group_signal_losses, Mapping):
            raise TypeError(
                "group_signal_losses must be a mapping."
            )

        for utilization in station_utilizations:

            if not isfinite(utilization):
                raise ValueError(
                    "Station utilization must be finite."
                )

            if not 0.0 <= utilization <= 1.0:
                raise ValueError(
                    "Station utilization must be between 0 and 1."
                )

        for group_name, signal_loss in group_signal_losses.items():

            if not isinstance(group_name, str) or not group_name:
                raise ValueError(
                    "Group names must be non-empty strings."
                )

            if not isfinite(signal_loss):
                raise ValueError(
                    "Group signal loss must be finite."
                )

            if signal_loss < 0.0:
                raise ValueError(
                    "Group signal loss cannot be negative."
                )
