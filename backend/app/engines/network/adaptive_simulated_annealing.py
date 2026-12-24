
from math import exp, isfinite
from random import Random

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice

from app.engines.network.optimization_cost import OptimizationCost


class AdaptiveSimulatedAnnealing:
    """
    Adaptive Simulated Annealing optimizer.

    Cooling behavior adapts according to:
    - Improvement ratio
    - Accepted worse-move ratio
    - Search stagnation
    """

    def __init__(
        self,
        minimum_signal_dbm: float = -110.0,
        initial_temperature: float = 100.0,
        minimum_temperature: float = 0.001,
        cooling_rate: float = 0.95,
        iterations_per_temperature: int = 100,
        adaptation_factor: float = 0.10,
        random_seed: int | None = None,
        cost_function: OptimizationCost | None = None
    ):
        if not isfinite(minimum_signal_dbm):
            raise ValueError("Minimum signal must be finite.")

        if not isfinite(initial_temperature) or initial_temperature <= 0:
            raise ValueError("Initial temperature must be positive.")

        if not isfinite(minimum_temperature) or minimum_temperature <= 0:
            raise ValueError("Minimum temperature must be positive.")

        if minimum_temperature >= initial_temperature:
            raise ValueError(
                "Minimum temperature must be lower than initial temperature."
            )

        if not isfinite(cooling_rate) or not 0 < cooling_rate < 1:
            raise ValueError("Cooling rate must be between 0 and 1.")

        if iterations_per_temperature <= 0:
            raise ValueError(
                "Iterations per temperature must be positive."
            )

        if (
            not isfinite(adaptation_factor)
            or not 0 < adaptation_factor < 1
        ):
            raise ValueError(
                "Adaptation factor must be between 0 and 1."
            )

        self.minimum_signal_dbm = minimum_signal_dbm
        self.initial_temperature = initial_temperature
        self.minimum_temperature = minimum_temperature
        self.cooling_rate = cooling_rate
        self.iterations_per_temperature = iterations_per_temperature
        self.adaptation_factor = adaptation_factor

        self.random = Random(random_seed)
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
                    f"Unknown source station for device {device.id}."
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

                if (
                    not isinstance(signal, (int, float))
                    or not isfinite(signal)
                ):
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

        current_assignments = {
            device.id: device.connected_station_id
            for device in devices
        }

        for device in devices:
            if (
                current_assignments[device.id]
                not in eligible_stations[device.id]
            ):
                raise ValueError(
                    f"Current station is not eligible for {device.id}."
                )

        current_counts = self.calculate_user_counts(
            stations,
            devices,
            current_assignments
        )

        if any(
            current_counts[station.id] > station.max_capacity
            or current_counts[station.id] < 0
            for station in stations
        ):
            raise ValueError(
                "Initial assignment violates capacity constraints."
            )

        before_cost, before_details = self.calculate_cost(
            stations,
            devices,
            current_assignments,
            signal_values
        )

        current_assignments = current_assignments.copy()
        current_cost = before_cost

        best_assignments = current_assignments.copy()
        best_cost = current_cost
        best_details = before_details

        temperature = self.initial_temperature

        evaluated_moves = 0
        accepted_moves = 0
        worse_moves_accepted = 0
        rejected_moves = 0
        improvement_count = 0
        stagnation_levels = 0
        temperature_history = []

        while temperature > self.minimum_temperature:

            level_improvements = 0
            level_worse_acceptances = 0
            level_accepted = 0

            temperature_history.append(round(temperature, 6))

            for _ in range(self.iterations_per_temperature):

                device = self.random.choice(devices)

                alternatives = [
                    station_id
                    for station_id in eligible_stations[device.id]
                    if station_id != current_assignments[device.id]
                ]

                if not alternatives:
                    continue

                target_station_id = self.random.choice(alternatives)

                candidate_assignments = current_assignments.copy()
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
                    rejected_moves += 1
                    continue

                evaluated_moves += 1

                candidate_cost, candidate_details = self.calculate_cost(
                    stations,
                    devices,
                    candidate_assignments,
                    signal_values
                )

                delta = candidate_cost - current_cost

                if delta <= 0:
                    accept = True
                else:
                    probability = exp(-delta / temperature)
                    accept = self.random.random() < probability

                if accept:
                    current_assignments = candidate_assignments
                    current_cost = candidate_cost

                    accepted_moves += 1
                    level_accepted += 1

                    if delta > 0:
                        worse_moves_accepted += 1
                        level_worse_acceptances += 1

                    if current_cost < best_cost:
                        best_assignments = current_assignments.copy()
                        best_cost = current_cost
                        best_details = candidate_details
                        improvement_count += 1
                        level_improvements += 1

                else:
                    rejected_moves += 1

            if level_improvements > 0:
                stagnation_levels = 0
            else:
                stagnation_levels += 1

            acceptance_ratio = (
                level_accepted / self.iterations_per_temperature
            )

            worse_ratio = (
                level_worse_acceptances / max(level_accepted, 1)
            )

            improvement_ratio = (
                level_improvements / self.iterations_per_temperature
            )

            adaptive_rate = self.cooling_rate

            if improvement_ratio > self.adaptation_factor:
                adaptive_rate = min(
                    0.99,
                    self.cooling_rate + self.adaptation_factor
                )

            elif (
                stagnation_levels >= 2
                and worse_ratio > 0.5
            ):
                adaptive_rate = max(
                    0.50,
                    self.cooling_rate - self.adaptation_factor
                )

            elif acceptance_ratio < 0.10:
                adaptive_rate = max(
                    0.50,
                    self.cooling_rate - self.adaptation_factor
                )

            temperature *= adaptive_rate

        final_counts = self.calculate_user_counts(
            stations,
            devices,
            best_assignments
        )

        assignment_results = []

        for device in devices:
            target_id = best_assignments[device.id]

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
                "cost": best_details
            },
            "optimization": {
                "status": (
                    "improved"
                    if best_cost < before_cost
                    else "unchanged"
                ),
                "cost_reduction": round(
                    before_cost - best_cost,
                    6
                ),
                "evaluated_moves": evaluated_moves,
                "accepted_moves": accepted_moves,
                "worse_moves_accepted": worse_moves_accepted,
                "rejected_moves": rejected_moves,
                "improvement_count": improvement_count,
                "stagnation_levels": stagnation_levels,
                "temperature_levels": len(temperature_history),
                "temperature_history": temperature_history
            }
        }
