
from app.engines.network.network_engine import NetworkEngine
from app.engines.signal.signal_engine import SignalEngine
from app.engines.mobility.mobility_engine import MobilityEngine
from app.engines.handover.handover_engine import HandoverEngine
from app.models.handover import HandoverParameters


class SimulationEngine:
    def __init__(
        self,
        network: NetworkEngine,
        handover_parameters: HandoverParameters | None = None,
        adaptive_enabled: bool = False,
    ):
        self.network = network
        self.signal_engine = SignalEngine()
        self.mobility_engine = MobilityEngine()

        self.handover_engine = HandoverEngine(
            parameters=handover_parameters,
            adaptive_enabled=adaptive_enabled,
        )

        self.elapsed_time_ms = 0

        for device in self.network.list_devices():
            self.mobility_engine.add_device(device)

            if device.connected_station_id is None:
                self._connect_initial_station(device)

    def _calculate_rsrp(self, device, station) -> float:
        distance = self.network.calculate_distance(
            device.x,
            device.y,
            station.x,
            station.y,
        )

        return self.signal_engine.calculate_rsrp(
            transmit_power_dbm=station.transmit_power_dbm,
            distance_m=max(distance, 1.0),
        )

    def _connect_initial_station(self, device):
        candidates = self.network.get_stations_in_coverage(
            device.x,
            device.y,
        )

        available_candidates = [
            station
            for station in candidates
            if self.network.has_capacity(station.id)
        ]

        if not available_candidates:
            raise ValueError(
                f"No base station with available capacity in coverage "
                f"for device {device.id}."
            )

        best_station = max(
            available_candidates,
            key=lambda station: self._calculate_rsrp(device, station),
        )

        self.network.connect_device(device.id, best_station.id)

    def step(self, time_step_ms: int = 1000) -> dict:
        if time_step_ms <= 0:
            raise ValueError("time_step_ms must be greater than zero.")

        time_step_s = time_step_ms / 1000
        self.elapsed_time_ms += time_step_ms

        device_results = []
        handover_events = []

        for device in self.mobility_engine.list_devices():
            self.mobility_engine.update_position(
                device.id,
                time_step_s,
            )

            candidates = self.network.get_stations_in_coverage(
                device.x,
                device.y,
            )

            source_station = self.network.get_base_station(
                device.connected_station_id
            )

            source_rsrp = self._calculate_rsrp(
                device,
                source_station,
            )

            candidate_stations = [
                station
                for station in candidates
                if station.id != source_station.id
            ]

            candidate_rsrp_values = {
                station.id: self._calculate_rsrp(device, station)
                for station in candidate_stations
            }

            decision = self.handover_engine.process(
                network_engine=self.network,
                device=device,
                source_station=source_station,
                candidate_stations=candidate_stations,
                source_rsrp_dbm=source_rsrp,
                candidate_rsrp_values=candidate_rsrp_values,
                time_step_ms=time_step_ms,
            )

            if decision is not None:
                handover_events.append(
                    decision.model_dump(mode="json")
                )

            current_station = self.network.get_base_station(
                device.connected_station_id
            )

            current_rsrp = self._calculate_rsrp(
                device,
                current_station,
            )

            device_results.append({
                "device_id": device.id,
                "position": {
                    "x": device.x,
                    "y": device.y,
                },
                "connected_station_id": device.connected_station_id,
                "rsrp_dbm": current_rsrp,
            })

        return {
            "elapsed_time_ms": self.elapsed_time_ms,
            "devices": device_results,
            "handover_events": handover_events,
        }
