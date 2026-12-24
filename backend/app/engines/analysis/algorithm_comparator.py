
from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.engines.handover.threshold_algorithm import (
    RSRPThresholdAlgorithm,
)
from app.engines.handover.load_aware_algorithm import (
    LoadAwareHandoverAlgorithm,
)


class AlgorithmComparator:
    """
    Compares RSRP Threshold and Load-Aware
    handover decision algorithms.
    """

    def __init__(
        self,
        threshold_algorithm: RSRPThresholdAlgorithm | None = None,
        load_aware_algorithm: LoadAwareHandoverAlgorithm | None = None
    ):
        self.threshold_algorithm = (
            threshold_algorithm or RSRPThresholdAlgorithm()
        )

        self.load_aware_algorithm = (
            load_aware_algorithm or LoadAwareHandoverAlgorithm()
        )

    def compare(
        self,
        device: MobileDevice,
        source_station: BaseStation,
        candidate_stations: list[BaseStation],
        source_rsrp_dbm: float,
        candidate_rsrp_values: dict[str, float]
    ) -> dict:

        threshold_decision = self.threshold_algorithm.evaluate(
            device=device,
            source_station=source_station,
            candidate_stations=candidate_stations,
            source_rsrp_dbm=source_rsrp_dbm,
            candidate_rsrp_values=candidate_rsrp_values
        )

        load_aware_decision = self.load_aware_algorithm.evaluate(
            device=device,
            source_station=source_station,
            candidate_stations=candidate_stations,
            candidate_rsrp_values=candidate_rsrp_values
        )

        threshold_station = (
            threshold_decision.target_station_id
            if threshold_decision else None
        )

        load_aware_station = (
            load_aware_decision.target_station_id
            if load_aware_decision else None
        )

        def get_station_metrics(station_id):
            if station_id is None:
                return None

            station = next(
                (
                    item for item in candidate_stations
                    if item.id == station_id
                ),
                None
            )

            if station is None:
                return None

            return {
                "station_id": station.id,
                "rsrp_dbm": candidate_rsrp_values[station_id],
                "load_percent": round(
                    station.active_users
                    / station.max_capacity * 100,
                    2
                ),
                "load_aware_score": round(
                    self.load_aware_algorithm.calculate_score(
                        station,
                        candidate_rsrp_values[station_id]
                    ),
                    4
                )
            }

        return {
            "threshold_algorithm": {
                "selected_station": threshold_station,
                "metrics": get_station_metrics(threshold_station)
            },
            "load_aware_algorithm": {
                "selected_station": load_aware_station,
                "metrics": get_station_metrics(load_aware_station)
            },
            "decisions_differ": (
                threshold_station != load_aware_station
            )
        }
