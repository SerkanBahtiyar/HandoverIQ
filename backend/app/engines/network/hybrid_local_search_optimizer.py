
import math

from app.engines.network.optimization_cost import OptimizationCost
from app.engines.network.assignment_capacity import AssignmentCapacity


class HybridLocalSearchOptimizer:

    def __init__(
        self,
        minimum_signal_dbm=-110.0,
        max_iterations=100,
        cost_function=None
    ):
        if minimum_signal_dbm > 0:
            raise ValueError("Minimum signal threshold must be <= 0.")

        if max_iterations <= 0:
            raise ValueError("max_iterations must be positive.")

        self.minimum_signal_dbm = minimum_signal_dbm
        self.max_iterations = max_iterations
        self.cost_function = cost_function or OptimizationCost()

    def calculate_user_counts(
        self,
        devices,
        stations,
        assignments
    ):
        return AssignmentCapacity.calculate_user_counts(
            stations=stations,
            devices=devices,
            assignments=assignments
        )

    def calculate_cost(
        self,
        devices,
        stations,
        assignments,
        signal_values
    ):

        user_counts = self.calculate_user_counts(
            devices,
            stations,
            assignments
        )

        rsrp_values = [
            signal_values[device.id][assignments[device.id]]
            for device in devices
        ]

        details = self.cost_function.calculate_total_cost(
            stations=stations,
            user_counts=user_counts,
            devices=devices,
            assignments=assignments,
            rsrp_values=rsrp_values
        )

        return details["total_cost"], details

    def validate_inputs(self, devices, stations, signal_values):

        if not devices:
            raise ValueError("Devices cannot be empty.")

        if not stations:
            raise ValueError("Stations cannot be empty.")

        device_ids = [device.id for device in devices]
        station_ids = [station.id for station in stations]

        if len(device_ids) != len(set(device_ids)):
            raise ValueError("Device IDs must be unique.")

        if len(station_ids) != len(set(station_ids)):
            raise ValueError("Station IDs must be unique.")

        station_map = {
            station.id: station
            for station in stations
        }

        assignments = {}

        for device in devices:

            current_station = device.connected_station_id

            if current_station is None:
                raise ValueError(
                    f"Device {device.id} has no current station."
                )

            if current_station not in station_map:
                raise ValueError(
                    f"Unknown station: {current_station}"
                )

            if device.id not in signal_values:
                raise ValueError(
                    f"Missing signal values for {device.id}"
                )

            if current_station not in signal_values[device.id]:
                raise ValueError(
                    f"Missing current station signal for {device.id}"
                )

            for station_id, signal in signal_values[device.id].items():

                if station_id not in station_map:
                    raise ValueError(
                        f"Unknown signal station: {station_id}"
                    )

                if (
                    not isinstance(signal, (int, float))
                    or not math.isfinite(signal)
                ):
                    raise ValueError(
                        f"Invalid signal value for {device.id}"
                    )

            current_signal = signal_values[device.id][current_station]

            if current_signal < self.minimum_signal_dbm:
                raise ValueError(
                    f"Current signal for {device.id} is below threshold."
                )

            assignments[device.id] = current_station

        user_counts = self.calculate_user_counts(
            devices,
            stations,
            assignments
        )

        if not AssignmentCapacity.is_capacity_valid(
            stations=stations,
            user_counts=user_counts
        ):
            raise ValueError(
                "Initial assignment violates station capacity."
            )

        return assignments

    def find_best_single_move(
        self,
        devices,
        stations,
        assignments,
        signal_values,
        current_cost
    ):

        station_map = {
            station.id: station
            for station in stations
        }

        station_ids = list(station_map.keys())

        best_candidate = None
        best_cost = current_cost
        evaluated_moves = 0

        for device in devices:

            device_id = device.id
            current_station = assignments[device_id]

            for target_station in station_ids:

                if target_station == current_station:
                    continue

                target_signal = signal_values[device_id].get(
                    target_station
                )

                if target_signal is None:
                    continue

                if target_signal < self.minimum_signal_dbm:
                    continue

                candidate = assignments.copy()
                candidate[device_id] = target_station

                candidate_counts = self.calculate_user_counts(
                    devices,
                    stations,
                    candidate
                )

                if not AssignmentCapacity.is_capacity_valid(
                    stations=stations,
                    user_counts=candidate_counts
                ):
                    continue

                evaluated_moves += 1

                candidate_cost, _ = self.calculate_cost(
                    devices,
                    stations,
                    candidate,
                    signal_values
                )

                if candidate_cost < best_cost - 1e-12:
                    best_cost = candidate_cost
                    best_candidate = candidate

        return best_candidate, best_cost, evaluated_moves

    def find_best_swap(
        self,
        devices,
        stations,
        assignments,
        signal_values,
        current_cost
    ):

        best_candidate = None
        best_cost = current_cost
        evaluated_swaps = 0

        for i in range(len(devices)):

            for j in range(i + 1, len(devices)):

                first_id = devices[i].id
                second_id = devices[j].id

                first_station = assignments[first_id]
                second_station = assignments[second_id]

                if first_station == second_station:
                    continue

                first_signal = signal_values[first_id].get(
                    second_station
                )

                second_signal = signal_values[second_id].get(
                    first_station
                )

                if first_signal is None or second_signal is None:
                    continue

                if (
                    first_signal < self.minimum_signal_dbm
                    or second_signal < self.minimum_signal_dbm
                ):
                    continue

                candidate = assignments.copy()

                candidate[first_id] = second_station
                candidate[second_id] = first_station

                candidate_counts = self.calculate_user_counts(
                    devices,
                    stations,
                    candidate
                )

                if not AssignmentCapacity.is_capacity_valid(
                    stations=stations,
                    user_counts=candidate_counts
                ):
                    continue

                evaluated_swaps += 1

                candidate_cost, _ = self.calculate_cost(
                    devices,
                    stations,
                    candidate,
                    signal_values
                )

                if candidate_cost < best_cost - 1e-12:
                    best_cost = candidate_cost
                    best_candidate = candidate

        return best_candidate, best_cost, evaluated_swaps

    def optimize(self, devices, stations, signal_values):

        assignments = self.validate_inputs(
            devices,
            stations,
            signal_values
        )

        initial_assignments = assignments.copy()

        initial_cost, initial_details = self.calculate_cost(
            devices,
            stations,
            assignments,
            signal_values
        )

        current_cost = initial_cost

        accepted_single_moves = 0
        accepted_swaps = 0

        evaluated_single_moves = 0
        evaluated_swaps = 0

        single_move_iterations = 0
        swap_iterations = 0

        iteration_count = 0

        while iteration_count < self.max_iterations:

            iteration_count += 1

            # Phase 1: Best-improvement single-device move.

            single_candidate, single_cost, single_evaluated = (
                self.find_best_single_move(
                    devices,
                    stations,
                    assignments,
                    signal_values,
                    current_cost
                )
            )

            evaluated_single_moves += single_evaluated
            single_move_iterations += 1

            if single_candidate is not None:

                assignments = single_candidate
                current_cost = single_cost
                accepted_single_moves += 1

                continue

            # Phase 2: Pairwise swap if no single move improves cost.

            swap_candidate, swap_cost, swap_evaluated = (
                self.find_best_swap(
                    devices,
                    stations,
                    assignments,
                    signal_values,
                    current_cost
                )
            )

            evaluated_swaps += swap_evaluated
            swap_iterations += 1

            if swap_candidate is None:
                break

            assignments = swap_candidate
            current_cost = swap_cost
            accepted_swaps += 1

        final_counts = self.calculate_user_counts(
            devices,
            stations,
            assignments
        )

        final_cost, final_details = self.calculate_cost(
            devices,
            stations,
            assignments,
            signal_values
        )

        results = []

        for device in devices:

            original_station = device.connected_station_id
            recommended_station = assignments[device.id]

            results.append({
                "device_id": device.id,
                "current_station_id": original_station,
                "recommended_station_id": recommended_station,
                "handover_required": (
                    original_station != recommended_station
                )
            })

        return {
            "assignments": results,
            "before": {
                "user_counts": self.calculate_user_counts(
                    devices,
                    stations,
                    initial_assignments
                ),
                "cost": initial_details
            },
            "after": {
                "user_counts": final_counts,
                "cost": final_details
            },
            "optimization": {
                "status": (
                    "improved"
                    if final_cost < initial_cost - 1e-12
                    else "no_improvement"
                ),
                "cost_reduction": round(
                    initial_cost - final_cost,
                    6
                ),
                "accepted_single_moves": accepted_single_moves,
                "accepted_swaps": accepted_swaps,
                "evaluated_single_moves": evaluated_single_moves,
                "evaluated_swaps": evaluated_swaps,
                "single_move_iterations": single_move_iterations,
                "swap_iterations": swap_iterations,
                "total_iterations": iteration_count
            }
        }
