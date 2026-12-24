
from app.models.mobile_device import MobileDevice
from app.models.base_station import BaseStation
from app.engines.network.network_engine import NetworkEngine
from app.engines.network.load_balancing_engine import (
    LoadBalancingEngine,
)


class LoadBalancingSimulator:
    """
    Executes load balancing decisions through NetworkEngine
    and measures the impact on base station loads.
    """

    def __init__(
        self,
        network_engine: NetworkEngine,
        load_balancing_engine: LoadBalancingEngine | None = None
    ):
        self.network_engine = network_engine
        self.load_balancing_engine = (
            load_balancing_engine or LoadBalancingEngine()
        )

        self.simulation_records = []

    def get_station_load(self, station: BaseStation) -> dict:
        load_percent = (
            station.active_users / station.max_capacity
        ) * 100

        return {
            "station_id": station.id,
            "active_users": station.active_users,
            "max_capacity": station.max_capacity,
            "load_percent": round(load_percent, 2),
            "available_capacity": max(
                0,
                station.max_capacity - station.active_users
            )
        }

    def balance_device(
        self,
        device: MobileDevice,
        candidate_stations: list[BaseStation],
        candidate_rsrp_values: dict[str, float]
    ) -> dict | None:

        if device.connected_station_id is None:
            raise ValueError(
                "Device is not connected to a base station."
            )

        source_station = self.network_engine.get_base_station(
            device.connected_station_id
        )

        if source_station is None:
            raise ValueError("Source base station not found.")

        decision = self.load_balancing_engine.evaluate(
            source_station=source_station,
            candidate_stations=candidate_stations,
            candidate_rsrp_values=candidate_rsrp_values
        )

        if decision is None:
            return None

        target_station = self.network_engine.get_base_station(
            decision["target_station_id"]
        )

        if target_station is None:
            raise ValueError("Target base station not found.")

        before_source = self.get_station_load(source_station)
        before_target = self.get_station_load(target_station)

        try:
            self.network_engine.handover_device(
                device.id,
                target_station.id
            )

            after_source = self.get_station_load(source_station)
            after_target = self.get_station_load(target_station)

            record = {
                "device_id": device.id,
                "source_station_id": source_station.id,
                "target_station_id": target_station.id,
                "status": "success",
                "before": {
                    "source": before_source,
                    "target": before_target
                },
                "after": {
                    "source": after_source,
                    "target": after_target
                },
                "load_balancing_decision": decision
            }

        except ValueError as error:
            record = {
                "device_id": device.id,
                "source_station_id": source_station.id,
                "target_station_id": target_station.id,
                "status": "failed",
                "error": str(error),
                "before": {
                    "source": before_source,
                    "target": before_target
                },
                "load_balancing_decision": decision
            }

        self.simulation_records.append(record)

        return record

    def generate_report(self) -> dict:
        total = len(self.simulation_records)

        successful = sum(
            record["status"] == "success"
            for record in self.simulation_records
        )

        failed = total - successful

        return {
            "total_operations": total,
            "successful_operations": successful,
            "failed_operations": failed,
            "success_rate_percent": round(
                successful / total * 100 if total else 0,
                2
            )
        }
