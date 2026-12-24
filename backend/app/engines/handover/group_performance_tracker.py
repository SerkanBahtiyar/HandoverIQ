
from dataclasses import dataclass
from math import isfinite
from typing import Dict


@dataclass(frozen=True)
class GroupPerformance:
    group_name: str
    sample_count: int
    mean_signal_loss_db: float
    max_signal_loss_db: float
    latest_signal_loss_db: float


class GroupPerformanceTracker:
    """
    Tracks signal quality loss for device groups.

    Signal loss:
        best_possible_rsrp - assigned_rsrp

    Uses incremental mean calculation to avoid storing
    every individual observation.
    """

    DEFAULT_MIN_SAMPLES = 5

    def __init__(self, min_samples: int = DEFAULT_MIN_SAMPLES):

        if (
            not isinstance(min_samples, int)
            or isinstance(min_samples, bool)
            or min_samples < 1
        ):
            raise ValueError(
                "min_samples must be a positive integer."
            )

        self.min_samples = min_samples
        self._groups: Dict[str, dict] = {}

    def record(
        self,
        group_name: str,
        best_possible_rsrp_dbm: float,
        assigned_rsrp_dbm: float,
    ) -> GroupPerformance:

        self._validate_group_name(group_name)

        self._validate_signal(
            best_possible_rsrp_dbm,
            "best_possible_rsrp_dbm",
        )

        self._validate_signal(
            assigned_rsrp_dbm,
            "assigned_rsrp_dbm",
        )

        if assigned_rsrp_dbm > best_possible_rsrp_dbm + 1e-9:
            raise ValueError(
                "Assigned RSRP cannot exceed best possible RSRP."
            )

        signal_loss = max(
            0.0,
            best_possible_rsrp_dbm - assigned_rsrp_dbm,
        )

        if group_name not in self._groups:
            self._groups[group_name] = {
                "sample_count": 0,
                "mean_signal_loss_db": 0.0,
                "max_signal_loss_db": 0.0,
                "latest_signal_loss_db": 0.0,
            }

        stats = self._groups[group_name]

        new_count = stats["sample_count"] + 1
        previous_mean = stats["mean_signal_loss_db"]

        new_mean = (
            previous_mean
            + (signal_loss - previous_mean) / new_count
        )

        stats["sample_count"] = new_count
        stats["mean_signal_loss_db"] = new_mean

        stats["max_signal_loss_db"] = max(
            stats["max_signal_loss_db"],
            signal_loss,
        )

        stats["latest_signal_loss_db"] = signal_loss

        return self.get_group_performance(group_name)

    def get_group_performance(
        self,
        group_name: str,
    ) -> GroupPerformance:

        self._validate_group_name(group_name)

        if group_name not in self._groups:
            raise KeyError(
                f"Unknown device group: {group_name}"
            )

        stats = self._groups[group_name]

        return GroupPerformance(
            group_name=group_name,
            sample_count=stats["sample_count"],
            mean_signal_loss_db=stats["mean_signal_loss_db"],
            max_signal_loss_db=stats["max_signal_loss_db"],
            latest_signal_loss_db=stats["latest_signal_loss_db"],
        )

    def get_group_signal_losses(
        self,
        min_samples: int | None = None,
    ) -> Dict[str, float]:

        required_samples = (
            self.min_samples
            if min_samples is None
            else min_samples
        )

        if (
            not isinstance(required_samples, int)
            or isinstance(required_samples, bool)
            or required_samples < 1
        ):
            raise ValueError(
                "min_samples must be a positive integer."
            )

        return {
            group_name: stats["mean_signal_loss_db"]
            for group_name, stats in self._groups.items()
            if stats["sample_count"] >= required_samples
        }

    def get_all_performance(
        self,
    ) -> Dict[str, GroupPerformance]:

        return {
            group_name: self.get_group_performance(group_name)
            for group_name in self._groups
        }

    def get_sample_counts(self) -> Dict[str, int]:

        return {
            group_name: stats["sample_count"]
            for group_name, stats in self._groups.items()
        }

    def reset(self, group_name: str | None = None) -> None:

        if group_name is None:
            self._groups.clear()
            return

        self._validate_group_name(group_name)
        self._groups.pop(group_name, None)

    @staticmethod
    def _validate_group_name(group_name: str) -> None:

        if (
            not isinstance(group_name, str)
            or not group_name.strip()
        ):
            raise ValueError(
                "group_name must be a non-empty string."
            )

    @staticmethod
    def _validate_signal(
        value: float,
        field_name: str,
    ) -> None:

        if isinstance(value, bool):
            raise TypeError(
                f"{field_name} must be numeric, not boolean."
            )

        if not isinstance(value, (int, float)):
            raise TypeError(
                f"{field_name} must be numeric."
            )

        if not isfinite(value):
            raise ValueError(
                f"{field_name} must be a finite number."
            )
