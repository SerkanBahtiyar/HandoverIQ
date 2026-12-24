
from math import exp, isfinite
from random import Random

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.engines.network.optimization_cost import OptimizationCost
from app.engines.network.assignment_capacity import AssignmentCapacity


class FeedbackAdaptiveAnnealing:
    """
    Feedback-Controlled Adaptive Simulated Annealing.

    Temperature is adjusted according to the acceptance
    ratio of worse candidate solutions.
    """

    def __init__(
        self,
        minimum_signal_dbm: float = -110.0,
        initial_temperature: float = 2.0,
        minimum_temperature: float = 0.01,
        cooling_rate: float = 0.90,
        iterations_per_temperature: int = 25,
        target_acceptance_rate: float = 0.25,
        adaptation_strength: float = 0.5,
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
            not isfinite(target_acceptance_rate)
            or not 0 < target_acceptance_rate < 1
        ):
            raise ValueError(
                "Target acceptance rate must be between 0 and 1."
            )

        if (
            not isfinite(adaptation_strength)
            or adaptation_strength < 0
        ):
            raise ValueError(
                "Adaptation strength must be non-negative."
            )

        self.minimum_signal_dbm = minimum_signal_dbm
        self.initial_temperature = initial_temperature
        self.minimum_temperature = minimum_temperature
        self.cooling_rate = cooling_rate
        self.iterations_per_temperature = iterations_per_temperature
        self.target_acceptance_rate = target_acceptance_rate
        self.adaptation_strength = adaptation_strength

        self.random = Random(random_seed)
        self.cost_function = cost_function or OptimizationCost()

    def calculate_user_counts(self, stations, devices, assignments):
        return AssignmentCapacity.calculate_user_counts(
            stations=stations,
            devices=devices,
            assignments=assignments
        )

    def calculate_cost(self, stations, devices, assignments, signal_values):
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

    def optimize(self, devices, stations, signal_values):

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

        source_counts = {
            station.id: 0
            for station in stations
        }

        for device in devices:
            if device.connected_station_id not in station_map:
                raise ValueError(
                    f"Unknown source station for {device.id}."
                )

            source_counts[device.connected_station_id] += 1

        for station in stations:
            if source_counts[station.id] > station.active_users:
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
                    f"No eligible station found for {device.id}."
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

        initial_counts = self.calculate_user_counts(
            stations,
            devices,
            current_assignments
        )

        if not AssignmentCapacity.is_capacity_valid(
            stations=stations,
            user_counts=initial_counts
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
        accepted_worse_moves = 0
        proposed_worse_moves = 0
        rejected_moves = 0
        improvement_count = 0

        temperature_history = []
        acceptance_history = []

        while temperature > self.minimum_temperature:

            level_proposed_worse = 0
            level_accepted_worse = 0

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

                if not AssignmentCapacity.is_capacity_valid(
                    stations=stations,
                    user_counts=candidate_counts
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

                if delta > 0:
                    proposed_worse_moves += 1
                    level_proposed_worse += 1

                    probability = exp(-delta / temperature)
                    accept = self.random.random() < probability

                else:
                    accept = True

                if accept:
                    current_assignments = candidate_assignments
                    current_cost = candidate_cost
                    accepted_moves += 1

                    if delta > 0:
                        accepted_worse_moves += 1
                        level_accepted_worse += 1

                    if current_cost < best_cost:
                        best_assignments = current_assignments.copy()
                        best_cost = current_cost
                        best_details = candidate_details
                        improvement_count += 1

                else:
                    rejected_moves += 1

            if level_proposed_worse > 0:
                acceptance_rate = (
                    level_accepted_worse / level_proposed_worse
                )
            else:
                acceptance_rate = None

            acceptance_history.append(
                None if acceptance_rate is None
                else round(acceptance_rate, 4)
            )

            if acceptance_rate is None:
                feedback_factor = 1.0
            else:
                feedback_factor = exp(
                    self.adaptation_strength
                    * (
                        self.target_acceptance_rate
                        - acceptance_rate
                    )
                )

            next_temperature = (
                temperature
                * self.cooling_rate
                * feedback_factor
            )

            # Guarantee temperature reduction to prevent infinite loops.
            if next_temperature >= temperature:
                next_temperature = temperature * self.cooling_rate

            temperature = min(
                self.initial_temperature,
                max(self.minimum_temperature, next_temperature)
            )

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
                "accepted_worse_moves": accepted_worse_moves,
                "proposed_worse_moves": proposed_worse_moves,
                "rejected_moves": rejected_moves,
                "improvement_count": improvement_count,
                "temperature_levels": len(temperature_history),
                "temperature_history": temperature_history,
                "acceptance_history": acceptance_history
            }
        }
