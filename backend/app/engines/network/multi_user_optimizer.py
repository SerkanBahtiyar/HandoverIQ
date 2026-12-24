
from itertools import product

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.engines.network.optimization_cost import OptimizationCost


class MultiUserOptimizer:
    """
    Finds an optimal user-to-base-station assignment
    by minimizing a weighted network cost function.
    """

    def __init__(
        self,
        minimum_signal_dbm: float = -110.0,
        max_devices: int = 10,
        cost_function: OptimizationCost | None = None
    ):
        if max_devices <= 0:
            raise ValueError("Maximum device count must be positive.")

        self.minimum_signal_dbm = minimum_signal_dbm
        self.max_devices = max_devices
        self.cost_function = cost_function or OptimizationCost()

    def calculate_user_counts(
        self,
        stations: list[BaseStation],
        devices: list[MobileDevice],
        assignments: dict[str, str]
    ) -> dict[str, int]:

        counts = {
            station.id: station.active_users
            for station in stations
        }

        # Remove the devices being optimized from their old stations.
        for device in devices:
            counts[device.connected_station_id] -= 1

        # Add them to their new assigned stations.
        for station_id in assignments.values():
            counts[station_id] += 1

        return counts

    def optimize(
        self,
        devices: list[MobileDevice],
        stations: list[BaseStation],
        signal_values: dict[str, dict[str, float]]
    ) -> dict:

        if not devices:
            raise ValueError("At least one device is required.")

        if len(devices) > self.max_devices:
            raise ValueError(
                f"Maximum supported device count is {self.max_devices}."
            )

        if not stations:
            raise ValueError("At least one base station is required.")

        station_ids = [station.id for station in stations]
        device_ids = [device.id for device in devices]

        if len(station_ids) != len(set(station_ids)):
            raise ValueError("Station IDs must be unique.")

        if len(device_ids) != len(set(device_ids)):
            raise ValueError("Device IDs must be unique.")

        station_map = {
            station.id: station
            for station in stations
        }

        for station in stations:
            if station.max_capacity <= 0:
                raise ValueError(
                    f"Invalid capacity for {station.id}."
                )

            if station.active_users > station.max_capacity:
                raise ValueError(
                    f"Active users exceed capacity at {station.id}."
                )

        # Validate current device connections.
        current_counts = {
            station.id: 0
            for station in stations
        }

        for device in devices:
            if device.connected_station_id not in station_map:
                raise ValueError(
                    f"Unknown source station for device {device.id}."
                )

            current_counts[device.connected_station_id] += 1

        for station in stations:
            if current_counts[station.id] > station.active_users:
                raise ValueError(
                    f"Device count exceeds recorded users at {station.id}."
                )

        # Validate signal information and build eligible candidates.
        eligible_stations = []

        for device in devices:
            device_signals = signal_values.get(device.id, {})
            eligible = []

            for station in stations:
                signal = device_signals.get(station.id)

                if signal is None:
                    continue

                if not isinstance(signal, (int, float)) or not __import__("math").isfinite(signal):
                    raise ValueError(
                        f"Invalid signal value for {device.id} at {station.id}."
                    )

                if signal >= self.minimum_signal_dbm:
                    eligible.append(station.id)

            if not eligible:
                raise ValueError(
                    f"No eligible station found for device {device.id}."
                )

            eligible_stations.append(eligible)

        # Calculate the cost of the current network assignment.
        current_assignments = {
            device.id: device.connected_station_id
            for device in devices
        }

        current_user_counts = {
            station.id: station.active_users
            for station in stations
        }

        current_signals = [
            signal_values[device.id][device.connected_station_id]
            for device in devices
        ]

        before_cost = self.cost_function.calculate_total_cost(
            stations=stations,
            user_counts=current_user_counts,
            devices=devices,
            assignments=current_assignments,
            rsrp_values=current_signals
        )

        best_assignment = None
        best_cost = float("inf")
        best_cost_details = None
        best_user_counts = None
        best_signals = None

        evaluated_combinations = 0
        valid_combinations = 0

        # Exhaustively evaluate every eligible assignment.
        for assignment_tuple in product(*eligible_stations):
            evaluated_combinations += 1

            assignments = {
                device.id: station_id
                for device, station_id in zip(devices, assignment_tuple)
            }

            user_counts = self.calculate_user_counts(
                stations,
                devices,
                assignments
            )

            # Enforce station capacity constraints.
            if any(
                user_counts[station.id] > station.max_capacity
                or user_counts[station.id] < 0
                for station in stations
            ):
                continue

            valid_combinations += 1

            assigned_signals = [
                signal_values[device.id][assignments[device.id]]
                for device in devices
            ]

            cost_details = self.cost_function.calculate_total_cost(
                stations=stations,
                user_counts=user_counts,
                devices=devices,
                assignments=assignments,
                rsrp_values=assigned_signals
            )

            total_cost = cost_details["total_cost"]

            if total_cost < best_cost:
                best_cost = total_cost
                best_assignment = assignments
                best_cost_details = cost_details
                best_user_counts = user_counts
                best_signals = assigned_signals

        if best_assignment is None:
            raise ValueError(
                "No valid assignment satisfies capacity constraints."
            )

        assignments_result = []

        for device in devices:
            target_id = best_assignment[device.id]

            assignments_result.append({
                "device_id": device.id,
                "current_station_id": device.connected_station_id,
                "recommended_station_id": target_id,
                "target_rsrp_dbm": signal_values[device.id][target_id],
                "handover_required": (
                    device.connected_station_id != target_id
                )
            })

        return {
            "assignments": assignments_result,
            "before": {
                "user_counts": current_user_counts,
                "cost": before_cost
            },
            "after": {
                "user_counts": best_user_counts,
                "cost": best_cost_details
            },
            "optimization": {
                "status": (
                    "improved"
                    if best_cost < before_cost["total_cost"]
                    else "unchanged"
                    if best_cost == before_cost["total_cost"]
                    else "worsened"
                ),
                "cost_reduction": round(
                    before_cost["total_cost"] - best_cost,
                    6
                ),
                "evaluated_combinations": evaluated_combinations,
                "valid_combinations": valid_combinations
            }
        }
