
from math import isfinite

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.engines.network.optimization_cost import OptimizationCost


class LocalSearchOptimizer:
    """
    Optimizes device-to-station assignments using
    best-improvement local search.

    Unlike exhaustive search, it evaluates only
    neighboring assignments at each iteration.
    """

    def __init__(
        self,
        minimum_signal_dbm: float = -110.0,
        max_iterations: int = 100,
        cost_function: OptimizationCost | None = None
    ):
        if not isfinite(minimum_signal_dbm):
            raise ValueError("Minimum signal must be finite.")

        if max_iterations <= 0:
            raise ValueError("Maximum iterations must be positive.")

        self.minimum_signal_dbm = minimum_signal_dbm
        self.max_iterations = max_iterations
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

        for device in devices:
            counts[device.connected_station_id] -= 1

        for station_id in assignments.values():
            counts[station_id] += 1

        return counts

    def calculate_cost(
        self,
        stations: list[BaseStation],
        devices: list[MobileDevice],
        assignments: dict[str, str],
        signal_values: dict[str, dict[str, float]]
    ) -> tuple[float, dict]:

        user_counts = self.calculate_user_counts(
            stations,
            devices,
            assignments
        )

        signals = [
            signal_values[device.id][assignments[device.id]]
            for device in devices
        ]

        details = self.cost_function.calculate_total_cost(
            stations=stations,
            user_counts=user_counts,
            devices=devices,
            assignments=assignments,
            rsrp_values=signals
        )

        return details["total_cost"], details

    def optimize(
        self,
        devices: list[MobileDevice],
        stations: list[BaseStation],
        signal_values: dict[str, dict[str, float]]
    ) -> dict:

        if not devices:
            raise ValueError("At least one device is required.")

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

        current_counts = {
            station.id: 0
            for station in stations
        }

        for device in devices:
            if device.connected_station_id not in station_map:
                raise ValueError(
                    f"Unknown source station for {device.id}."
                )

            current_counts[device.connected_station_id] += 1

        for station in stations:
            if current_counts[station.id] > station.active_users:
                raise ValueError(
                    f"Device count exceeds recorded users at {station.id}."
                )

        eligible_stations = {}

        for device in devices:
            device_signals = signal_values.get(device.id, {})
            eligible = []

            for station in stations:
                signal = device_signals.get(station.id)

                if signal is None:
                    continue

                if not isinstance(signal, (int, float)) or not isfinite(signal):
                    raise ValueError(
                        f"Invalid signal for {device.id} at {station.id}."
                    )

                if signal >= self.minimum_signal_dbm:
                    eligible.append(station.id)

            if not eligible:
                raise ValueError(
                    f"No eligible station found for device {device.id}."
                )

            eligible_stations[device.id] = eligible

        # Start from the current valid assignment.
        assignments = {
            device.id: device.connected_station_id
            for device in devices
        }

        initial_counts = self.calculate_user_counts(
            stations,
            devices,
            assignments
        )

        if any(
            initial_counts[station.id] > station.max_capacity
            or initial_counts[station.id] < 0
            for station in stations
        ):
            raise ValueError("Initial assignment violates capacity constraints.")

        before_cost, before_details = self.calculate_cost(
            stations,
            devices,
            assignments,
            signal_values
        )

        current_cost = before_cost
        current_details = before_details

        evaluated_moves = 0
        accepted_moves = 0

        # Best-improvement local search.
        for _ in range(self.max_iterations):
            best_move = None
            best_move_cost = current_cost
            best_move_details = None

            for device in devices:
                current_station_id = assignments[device.id]

                for target_station_id in eligible_stations[device.id]:
                    if target_station_id == current_station_id:
                        continue

                    candidate_assignments = assignments.copy()
                    candidate_assignments[device.id] = target_station_id

                    candidate_counts = self.calculate_user_counts(
                        stations,
                        devices,
                        candidate_assignments
                    )

                    if any(
                        candidate_counts[station.id] > station.max_capacity
                        or candidate_counts[station.id] < 0
                        for station in stations
                    ):
                        continue

                    evaluated_moves += 1

                    candidate_cost, candidate_details = self.calculate_cost(
                        stations,
                        devices,
                        candidate_assignments,
                        signal_values
                    )

                    if candidate_cost < best_move_cost - 1e-12:
                        best_move = candidate_assignments
                        best_move_cost = candidate_cost
                        best_move_details = candidate_details

            if best_move is None:
                break

            assignments = best_move
            current_cost = best_move_cost
            current_details = best_move_details
            accepted_moves += 1

        final_counts = self.calculate_user_counts(
            stations,
            devices,
            assignments
        )

        assignment_results = []

        for device in devices:
            target_id = assignments[device.id]

            assignment_results.append({
                "device_id": device.id,
                "current_station_id": device.connected_station_id,
                "recommended_station_id": target_id,
                "target_rsrp_dbm": signal_values[device.id][target_id],
                "handover_required": (
                    device.connected_station_id != target_id
                )
            })

        return {
            "assignments": assignment_results,
            "before": {
                "user_counts": {
                    station.id: station.active_users
                    for station in stations
                },
                "cost": before_details
            },
            "after": {
                "user_counts": final_counts,
                "cost": current_details
            },
            "optimization": {
                "status": (
                    "improved"
                    if current_cost < before_cost - 1e-12
                    else "unchanged"
                ),
                "cost_reduction": round(
                    before_cost - current_cost,
                    6
                ),
                "evaluated_moves": evaluated_moves,
                "accepted_moves": accepted_moves
            }
        }
