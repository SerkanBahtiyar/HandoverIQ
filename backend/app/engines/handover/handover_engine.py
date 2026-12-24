
from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import (
    HandoverDecision,
    HandoverParameters,
    HandoverStatus,
)
from app.engines.handover.threshold_algorithm import (
    RSRPThresholdAlgorithm,
)
from app.engines.handover.load_aware_algorithm import (
    LoadAwareHandoverAlgorithm,
)
from app.engines.handover.time_to_trigger import (
    TimeToTrigger,
)
from app.engines.handover.ping_pong_detector import (
    PingPongDetector,
)
from app.engines.handover.adaptive_handover_controller import (
    AdaptiveHandoverController,
)
from app.engines.network.network_engine import NetworkEngine
from app.engines.analysis.performance_analyzer import (
    PerformanceAnalyzer,
)


class HandoverEngine:
    """
    Coordinates:
    - Threshold filtering
    - Load-aware target selection
    - Adaptive weight optimization
    - Group performance tracking
    - Time-to-trigger
    - Handover execution
    - Ping-pong detection
    - Performance analysis
    """

    def __init__(
        self,
        parameters: HandoverParameters | None = None,
        signal_weight: float = 0.7,
        capacity_weight: float = 0.3,
        adaptive_enabled: bool = False,
        min_group_samples: int = 5
    ):
        self.parameters = parameters or HandoverParameters()

        self.adaptive_enabled = adaptive_enabled

        self.threshold_algorithm = RSRPThresholdAlgorithm(
            self.parameters
        )

        self.load_aware_algorithm = LoadAwareHandoverAlgorithm(
            signal_weight=signal_weight,
            capacity_weight=capacity_weight
        )

        self.adaptive_controller = AdaptiveHandoverController(
            min_group_samples=min_group_samples
        )

        # Adaptif mod iÃ§in baÅŸlangÄ±Ã§ aÄŸÄ±rlÄ±klarÄ±nÄ± ayarla.
        if self.adaptive_enabled:
            initial_weights = (
                self.adaptive_controller.calculate_weights(
                    station_utilizations=[]
                )
            )

            self.load_aware_algorithm.update_weights(
                signal_weight=initial_weights.signal,
                capacity_weight=initial_weights.capacity,
                fairness_weight=initial_weights.fairness
            )

        self.time_to_trigger = TimeToTrigger(
            self.parameters.time_to_trigger_ms
        )

        self.ping_pong_detector = PingPongDetector(
            time_window_ms=3000.0
        )

        self.performance_analyzer = PerformanceAnalyzer()

        self.simulation_time_ms: dict[str, float] = {}
        self.last_ping_pong_detected: dict[str, bool] = {}

    def _get_station_utilizations(
        self,
        source_station: BaseStation,
        candidate_stations: list[BaseStation]
    ) -> list[float]:
        """
        Calculate utilization ratios of unique available stations.
        """

        stations = {
            source_station.id: source_station
        }

        for station in candidate_stations:
            stations[station.id] = station

        utilizations = []

        for station in stations.values():

            if station.max_capacity <= 0:
                continue

            utilization = (
                station.active_users / station.max_capacity
            )

            utilization = max(
                0.0,
                min(1.0, utilization)
            )

            utilizations.append(utilization)

        return utilizations

    def _get_group_signal_loss(
        self,
        device: MobileDevice
    ) -> float | None:
        """
        Retrieve reliable historical signal loss for the device group.
        """

        if not device.group_name:
            return None

        group_losses = (
            self.adaptive_controller
            .performance_tracker
            .get_group_signal_losses()
        )

        return group_losses.get(device.group_name)

    def _update_adaptive_weights(
        self,
        device: MobileDevice,
        source_station: BaseStation,
        candidate_stations: list[BaseStation]
    ) -> float | None:
        """
        Calculate and apply adaptive decision weights.

        Returns the historical signal loss of the device group.
        """

        if not self.adaptive_enabled:
            return None

        station_utilizations = self._get_station_utilizations(
            source_station=source_station,
            candidate_stations=candidate_stations
        )

        adaptive_weights = (
            self.adaptive_controller.calculate_weights(
                station_utilizations=station_utilizations
            )
        )

        self.load_aware_algorithm.update_weights(
            signal_weight=adaptive_weights.signal,
            capacity_weight=adaptive_weights.capacity,
            fairness_weight=adaptive_weights.fairness
        )

        return self._get_group_signal_loss(device)

    def _record_group_performance(
        self,
        device: MobileDevice,
        source_station: BaseStation,
        candidate_stations: list[BaseStation],
        source_rsrp_dbm: float,
        candidate_rsrp_values: dict[str, float],
        decision: HandoverDecision
    ) -> None:
        """
        Record group signal loss after a successful handover.

        Signal loss is calculated against the strongest threshold-eligible
        target station, not against arbitrary or ineligible candidates.
        """

        if not self.adaptive_enabled:
            return

        if not device.group_name or not device.group_name.strip():
            return

        eligible_candidates = (
            self.threshold_algorithm.get_eligible_candidates(
                source_station=source_station,
                candidate_stations=candidate_stations,
                source_rsrp_dbm=source_rsrp_dbm,
                candidate_rsrp_values=candidate_rsrp_values
            )
        )

        if not eligible_candidates:
            return

        best_possible_rsrp = max(
            rsrp
            for _, rsrp in eligible_candidates
        )

        self.adaptive_controller.record_performance(
            group_name=device.group_name,
            best_possible_rsrp_dbm=best_possible_rsrp,
            assigned_rsrp_dbm=decision.target_rsrp_dbm
        )

    def _apply_ping_pong_avoidance(
        self,
        device: MobileDevice,
        source_station: BaseStation,
        eligible_candidates: list[tuple[BaseStation, float]],
        source_rsrp_dbm: float
    ) -> list[tuple[BaseStation, float]]:
        """
        Apply an additional hysteresis penalty to reverse handovers.
        """

        if not self.parameters.ping_pong_avoidance_enabled:
            return eligible_candidates

        current_time = self.simulation_time_ms.get(device.id, 0.0)
        filtered_candidates = []

        for station, target_rsrp in eligible_candidates:
            penalty = self.ping_pong_detector.get_reverse_handover_penalty(
                device_id=device.id,
                source_station_id=source_station.id,
                target_station_id=station.id,
                current_time_ms=current_time,
                max_penalty_db=self.parameters.ping_pong_max_penalty_db,
                decay_time_ms=self.parameters.ping_pong_decay_time_ms
            )

            signal_difference = target_rsrp - source_rsrp_dbm
            required_difference = self.parameters.hysteresis_db + penalty

            if signal_difference < required_difference:
                continue

            filtered_candidates.append((station, target_rsrp))

        return filtered_candidates
    def evaluate(
        self,
        device: MobileDevice,
        source_station: BaseStation,
        candidate_stations: list[BaseStation],
        source_rsrp_dbm: float,
        candidate_rsrp_values: dict[str, float],
        time_step_ms: float
    ) -> HandoverDecision | None:

        group_signal_loss = self._update_adaptive_weights(
            device=device,
            source_station=source_station,
            candidate_stations=candidate_stations
        )

        eligible_candidates = (
            self.threshold_algorithm.get_eligible_candidates(
                source_station=source_station,
                candidate_stations=candidate_stations,
                source_rsrp_dbm=source_rsrp_dbm,
                candidate_rsrp_values=candidate_rsrp_values
            )
        )

        eligible_candidates = self._apply_ping_pong_avoidance(
            device=device,
            source_station=source_station,
            eligible_candidates=eligible_candidates,
            source_rsrp_dbm=source_rsrp_dbm
        )
        if not eligible_candidates:
            self.time_to_trigger.update(
                device_id=device.id,
                condition_met=False,
                time_step_ms=time_step_ms
            )
            return None

        eligible_stations = [
            station
            for station, _ in eligible_candidates
        ]

        eligible_rsrp_values = {
            station.id: rsrp
            for station, rsrp in eligible_candidates
        }

        load_aware_decision = self.load_aware_algorithm.evaluate(
            device=device,
            source_station=source_station,
            candidate_stations=eligible_stations,
            candidate_rsrp_values=eligible_rsrp_values,
            group_signal_loss_db=group_signal_loss
        )

        if load_aware_decision is None:
            self.time_to_trigger.update(
                device_id=device.id,
                condition_met=False,
                time_step_ms=time_step_ms
            )
            return None

        target_station_id = load_aware_decision.target_station_id

        triggered = self.time_to_trigger.update(
            device_id=device.id,
            condition_met=True,
            time_step_ms=time_step_ms,
            target_station_id=target_station_id
        )

        if not triggered:
            return None

        self.time_to_trigger.reset(device.id)

        return load_aware_decision

    def process(
        self,
        network_engine: NetworkEngine,
        device: MobileDevice,
        source_station: BaseStation,
        candidate_stations: list[BaseStation],
        source_rsrp_dbm: float,
        candidate_rsrp_values: dict[str, float],
        time_step_ms: float
    ) -> HandoverDecision | None:

        if time_step_ms < 0:
            raise ValueError("Time step cannot be negative.")

        current_time = self.simulation_time_ms.get(
            device.id, 0.0
        )

        current_time += time_step_ms
        self.simulation_time_ms[device.id] = current_time

        decision = self.evaluate(
            device=device,
            source_station=source_station,
            candidate_stations=candidate_stations,
            source_rsrp_dbm=source_rsrp_dbm,
            candidate_rsrp_values=candidate_rsrp_values,
            time_step_ms=time_step_ms
        )

        if decision is None:
            return None

        is_ping_pong = False

        try:
            network_engine.handover_device(
                device_id=decision.device_id,
                target_station_id=decision.target_station_id
            )

            decision.status = HandoverStatus.SUCCESS

            self.ping_pong_detector.record_handover(
                device_id=device.id,
                source_station_id=decision.source_station_id,
                target_station_id=decision.target_station_id,
                timestamp_ms=current_time
            )

            is_ping_pong = self.ping_pong_detector.detect(
                device_id=device.id,
                current_time_ms=current_time
            )

            self.last_ping_pong_detected[device.id] = (
                is_ping_pong
            )

            decision.reason += (
                " Handover executed successfully."
            )

            if is_ping_pong:
                decision.reason += (
                    " Warning: Ping-pong handover detected."
                )

            self._record_group_performance(
                device=device,
                source_station=source_station,
                candidate_stations=candidate_stations,
                source_rsrp_dbm=source_rsrp_dbm,
                candidate_rsrp_values=candidate_rsrp_values,
                decision=decision
            )

        except ValueError as error:
            decision.status = HandoverStatus.FAILED

            self.last_ping_pong_detected[device.id] = False

            decision.reason += (
                f" Handover failed: {error}"
            )

        self.performance_analyzer.record_handover(
            decision=decision,
            is_ping_pong=is_ping_pong
        )

        return decision

    def has_ping_pong(self, device_id: str) -> bool:
        return self.last_ping_pong_detected.get(
            device_id, False
        )

    def get_handover_history(self, device_id: str):
        return self.ping_pong_detector.get_history(device_id)

    def get_performance_report(self) -> dict:
        return self.performance_analyzer.generate_report()

    def get_candidate_report(self) -> dict:
        return self.threshold_algorithm.get_candidate_report()

    def get_adaptive_performance_report(self) -> dict:
        """
        Return adaptive weights and group performance information.
        """

        group_performance = (
            self.adaptive_controller.get_all_group_performance()
        )

        group_sample_counts = (
            self.adaptive_controller.get_group_sample_counts()
        )

        return {
            "adaptive_enabled": self.adaptive_enabled,
            "weights": {
                "signal": self.load_aware_algorithm.signal_weight,
                "capacity": self.load_aware_algorithm.capacity_weight,
                "fairness": self.load_aware_algorithm.fairness_weight,
            },
            "group_performance": {
                name: {
                    "sample_count": performance.sample_count,
                    "mean_signal_loss_db": performance.mean_signal_loss_db,
                    "max_signal_loss_db": performance.max_signal_loss_db,
                    "latest_signal_loss_db": performance.latest_signal_loss_db,
                }
                for name, performance in group_performance.items()
            },
            "group_sample_counts": group_sample_counts,
        }

    def get_full_performance_report(self) -> dict:
        return {
            "handover_metrics": self.get_performance_report(),
            "candidate_metrics": self.get_candidate_report(),
            "adaptive_metrics": self.get_adaptive_performance_report()
        }
