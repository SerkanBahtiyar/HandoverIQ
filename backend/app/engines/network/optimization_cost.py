from math import isfinite
from statistics import mean, pvariance

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice


class OptimizationCost:
    """
    Calculates a weighted optimization cost based on:
    - Network utilization and load imbalance
    - Signal quality
    - Handover count
    """

    def __init__(
        self,
        load_weight: float = 0.50,
        signal_weight: float = 0.30,
        handover_weight: float = 0.20,
        min_signal_dbm: float = -120.0,
        max_signal_dbm: float = -60.0
    ):
        weights = [
            load_weight,
            signal_weight,
            handover_weight
        ]

        if any(not isfinite(w) or w < 0 for w in weights):
            raise ValueError("Weights must be finite and non-negative.")

        total_weight = sum(weights)

        if total_weight <= 0:
            raise ValueError("At least one weight must be positive.")

        if (
            not isfinite(min_signal_dbm)
            or not isfinite(max_signal_dbm)
            or min_signal_dbm >= max_signal_dbm
        ):
            raise ValueError("Invalid signal normalization range.")

        self.load_weight = load_weight / total_weight
        self.signal_weight = signal_weight / total_weight
        self.handover_weight = handover_weight / total_weight

        self.min_signal_dbm = min_signal_dbm
        self.max_signal_dbm = max_signal_dbm

    def calculate_load_cost(
        self,
        stations: list[BaseStation],
        user_counts: dict[str, int]
    ) -> float:

        if not stations:
            raise ValueError("At least one station is required.")

        loads = []

        for station in stations:
            if station.max_capacity <= 0:
                raise ValueError(
                    f"Invalid capacity for {station.id}."
                )

            count = user_counts.get(station.id)

            if (
                count is None
                or not isinstance(count, (int, float))
                or not isfinite(count)
                or count < 0
            ):
                raise ValueError(
                    f"Invalid user count for {station.id}."
                )

            if count > station.max_capacity:
                raise ValueError(
                    f"Capacity exceeded at {station.id}."
                )

            loads.append(
                count / station.max_capacity
            )

        utilization_penalty = mean(
            load ** 2 for load in loads
        )

        imbalance_penalty = min(
            1.0,
            4.0 * pvariance(loads)
        )

        return (
            0.70 * utilization_penalty
            + 0.30 * imbalance_penalty
        )

    def calculate_signal_cost(self, rsrp_values: list[float]) -> float:
        if not rsrp_values:
            raise ValueError("At least one signal value is required.")

        costs = []

        for rsrp in rsrp_values:
            if not isfinite(rsrp):
                raise ValueError("Signal values must be finite.")

            normalized = (
                (rsrp - self.min_signal_dbm)
                / (self.max_signal_dbm - self.min_signal_dbm)
            )

            quality = max(0.0, min(1.0, normalized))
            costs.append(1.0 - quality)

        return sum(costs) / len(costs)

    def calculate_handover_cost(
        self,
        devices: list[MobileDevice],
        assignments: dict[str, str]
    ) -> float:

        if not devices:
            raise ValueError("At least one device is required.")

        if set(assignments) != {device.id for device in devices}:
            raise ValueError(
                "Every device must have exactly one assignment."
            )

        handovers = sum(
            device.connected_station_id != assignments[device.id]
            for device in devices
        )

        return handovers / len(devices)

    def calculate_total_cost(
        self,
        stations: list[BaseStation],
        user_counts: dict[str, int],
        devices: list[MobileDevice],
        assignments: dict[str, str],
        rsrp_values: list[float]
    ) -> dict:

        load_cost = self.calculate_load_cost(
            stations,
            user_counts
        )

        signal_cost = self.calculate_signal_cost(
            rsrp_values
        )

        handover_cost = self.calculate_handover_cost(
            devices,
            assignments
        )

        total_cost = (
            self.load_weight * load_cost
            + self.signal_weight * signal_cost
            + self.handover_weight * handover_cost
        )

        return {
            "total_cost": round(total_cost, 6),
            "components": {
                "load_cost": round(load_cost, 6),
                "signal_cost": round(signal_cost, 6),
                "handover_cost": round(handover_cost, 6)
            },
            "weights": {
                "load_weight": self.load_weight,
                "signal_weight": self.signal_weight,
                "handover_weight": self.handover_weight
            }
        }