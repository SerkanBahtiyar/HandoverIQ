
from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice


class AssignmentCapacity:

    @staticmethod
    def calculate_user_counts(
        stations: list[BaseStation],
        devices: list[MobileDevice],
        assignments: dict[str, str]
    ) -> dict[str, int]:

        station_ids = [station.id for station in stations]
        device_ids = [device.id for device in devices]

        if len(station_ids) != len(set(station_ids)):
            raise ValueError("Station IDs must be unique.")

        if len(device_ids) != len(set(device_ids)):
            raise ValueError("Device IDs must be unique.")

        if set(assignments) != set(device_ids):
            raise ValueError(
                "Every device must have exactly one assignment."
            )

        counts = {}

        for station in stations:
            if station.max_capacity <= 0:
                raise ValueError(
                    f"Invalid capacity for {station.id}."
                )

            if not 0 <= station.active_users <= station.max_capacity:
                raise ValueError(
                    f"Invalid active user count for {station.id}."
                )

            counts[station.id] = station.active_users

        # Remove optimized devices from their original stations.
        for device in devices:
            source_id = device.connected_station_id

            if source_id not in counts:
                raise ValueError(
                    f"Unknown source station for {device.id}."
                )

            counts[source_id] -= 1

            if counts[source_id] < 0:
                raise ValueError(
                    f"Invalid source user count for {source_id}."
                )

        # Add devices to their assigned stations.
        for device_id, target_id in assignments.items():
            if target_id not in counts:
                raise ValueError(
                    f"Unknown target station: {target_id}."
                )

            counts[target_id] += 1

        return counts

    @staticmethod
    def is_capacity_valid(
        stations: list[BaseStation],
        user_counts: dict[str, int]
    ) -> bool:

        return all(
            0 <= user_counts.get(station.id, -1)
            <= station.max_capacity
            for station in stations
        )
