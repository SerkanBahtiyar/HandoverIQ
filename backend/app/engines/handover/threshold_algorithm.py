
from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import (
    HandoverDecision,
    HandoverParameters,
    HandoverType,
)
from app.engines.analysis.candidate_analyzer import (
    CandidateAnalyzer,
)


class RSRPThresholdAlgorithm:
    """
    Filters handover candidates using RSRP thresholds,
    capacity and hysteresis conditions.
    """

    def __init__(
        self,
        parameters: HandoverParameters | None = None
    ):
        self.parameters = parameters or HandoverParameters()
        self.candidate_analyzer = CandidateAnalyzer()

    def get_eligible_candidates(
        self,
        source_station: BaseStation,
        candidate_stations: list[BaseStation],
        source_rsrp_dbm: float,
        candidate_rsrp_values: dict[str, float]
    ) -> list[tuple[BaseStation, float]]:

        threshold = self.parameters.rsrp_threshold_dbm
        hysteresis = self.parameters.hysteresis_db

        if source_rsrp_dbm >= threshold:
            return []

        eligible_candidates = []

        for station in candidate_stations:

            if station.id == source_station.id:
                continue

            if station.active_users >= station.max_capacity:
                self.candidate_analyzer.record_rejection(
                    station.id,
                    "capacity"
                )
                continue

            target_rsrp = candidate_rsrp_values.get(station.id)

            if target_rsrp is None:
                continue

            if target_rsrp <= threshold:
                self.candidate_analyzer.record_rejection(
                    station.id,
                    "signal"
                )
                continue

            signal_difference = (
                target_rsrp - source_rsrp_dbm
            )

            if signal_difference < hysteresis:
                self.candidate_analyzer.record_rejection(
                    station.id,
                    "hysteresis"
                )
                continue

            eligible_candidates.append(
                (station, target_rsrp)
            )

        return eligible_candidates

    def evaluate(
        self,
        device: MobileDevice,
        source_station: BaseStation,
        candidate_stations: list[BaseStation],
        source_rsrp_dbm: float,
        candidate_rsrp_values: dict[str, float]
    ) -> HandoverDecision | None:

        threshold = self.parameters.rsrp_threshold_dbm
        hysteresis = self.parameters.hysteresis_db

        eligible_candidates = self.get_eligible_candidates(
            source_station=source_station,
            candidate_stations=candidate_stations,
            source_rsrp_dbm=source_rsrp_dbm,
            candidate_rsrp_values=candidate_rsrp_values
        )

        if not eligible_candidates:
            return None

        target_station, target_rsrp = max(
            eligible_candidates,
            key=lambda item: item[1]
        )

        return HandoverDecision(
            device_id=device.id,
            source_station_id=source_station.id,
            target_station_id=target_station.id,
            handover_type=HandoverType.INTRA_FREQUENCY,
            source_rsrp_dbm=source_rsrp_dbm,
            target_rsrp_dbm=target_rsrp,
            reason=(
                f"Serving RSRP ({source_rsrp_dbm:.2f} dBm) "
                f"is below threshold ({threshold:.2f} dBm). "
                f"Target station {target_station.id} exceeds "
                f"serving RSRP by "
                f"{target_rsrp - source_rsrp_dbm:.2f} dB, "
                f"meeting the hysteresis requirement "
                f"of {hysteresis:.2f} dB."
            )
        )

    def get_candidate_report(self) -> dict:
        return self.candidate_analyzer.generate_report()
