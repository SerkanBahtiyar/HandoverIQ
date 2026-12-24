
from app.models.base_station import BaseStation


class LoadBalancingEngine:
    """
    Analyzes base station loads and selects
    suitable targets for load balancing.
    """

    def __init__(
        self,
        minimum_load_difference: float = 0.15,
        minimum_signal_dbm: float = -110.0
    ):
        if not 0 <= minimum_load_difference <= 1:
            raise ValueError(
                "Minimum load difference must be between 0 and 1."
            )

        self.minimum_load_difference = minimum_load_difference
        self.minimum_signal_dbm = minimum_signal_dbm

    def calculate_load_ratio(self, station: BaseStation) -> float:
        if station.max_capacity <= 0:
            return 1.0

        return min(
            1.0,
            station.active_users / station.max_capacity
        )

    def calculate_available_capacity(
        self,
        station: BaseStation
    ) -> int:
        return max(
            0,
            station.max_capacity - station.active_users
        )

    def calculate_load_difference(
        self,
        source_station: BaseStation,
        target_station: BaseStation
    ) -> float:
        source_load = self.calculate_load_ratio(source_station)
        target_load = self.calculate_load_ratio(target_station)

        return source_load - target_load

    def evaluate(
        self,
        source_station: BaseStation,
        candidate_stations: list[BaseStation],
        candidate_rsrp_values: dict[str, float]
    ) -> dict | None:

        source_load = self.calculate_load_ratio(source_station)

        eligible_candidates = []

        for station in candidate_stations:
            if station.id == source_station.id:
                continue

            if station.active_users >= station.max_capacity:
                continue

            target_rsrp = candidate_rsrp_values.get(station.id)

            if target_rsrp is None:
                continue

            if target_rsrp < self.minimum_signal_dbm:
                continue

            target_load = self.calculate_load_ratio(station)
            load_difference = source_load - target_load

            if load_difference < self.minimum_load_difference:
                continue

            eligible_candidates.append({
                "station": station,
                "rsrp_dbm": target_rsrp,
                "load_ratio": target_load,
                "load_difference": load_difference,
                "available_capacity": (
                    self.calculate_available_capacity(station)
                )
            })

        if not eligible_candidates:
            return None

        selected = max(
            eligible_candidates,
            key=lambda item: (
                item["load_difference"],
                item["available_capacity"],
                item["rsrp_dbm"]
            )
        )

        target = selected["station"]

        return {
            "source_station_id": source_station.id,
            "target_station_id": target.id,
            "source_load_percent": round(source_load * 100, 2),
            "target_load_percent": round(
                selected["load_ratio"] * 100, 2
            ),
            "load_difference_percent": round(
                selected["load_difference"] * 100, 2
            ),
            "target_rsrp_dbm": selected["rsrp_dbm"],
            "available_capacity": selected["available_capacity"],
            "reason": (
                f"{target.id} selected because it has a "
                f"{selected['load_difference'] * 100:.2f}% "
                "lower load than the source station."
            )
        }
