
import math

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice


class NetworkEngine:
    """
    Manages base stations, mobile devices and network connections.
    """

    def __init__(self):
        self.base_stations: dict[str, BaseStation] = {}
        self.devices: dict[str, MobileDevice] = {}

    def add_base_station(self, station: BaseStation) -> None:
        if station.id in self.base_stations:
            raise ValueError(
                f"Base station '{station.id}' already exists."
            )

        if station.active_users > station.max_capacity:
            raise ValueError(
                "Active users cannot exceed station capacity."
            )

        self.base_stations[station.id] = station

    def get_base_station(self, station_id: str) -> BaseStation:
        station = self.base_stations.get(station_id)

        if station is None:
            raise ValueError(
                f"Base station '{station_id}' not found."
            )

        return station

    def list_base_stations(self) -> list[BaseStation]:
        return list(self.base_stations.values())

    def calculate_distance(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float
    ) -> float:
        return math.sqrt(
            (x2 - x1) ** 2 + (y2 - y1) ** 2
        )

    def get_stations_in_coverage(
        self,
        x: float,
        y: float
    ) -> list[BaseStation]:

        available_stations = []

        for station in self.base_stations.values():
            distance = self.calculate_distance(
                x, y, station.x, station.y
            )

            if distance <= station.coverage_radius_m:
                available_stations.append(station)

        return available_stations

    def has_capacity(self, station_id: str) -> bool:
        station = self.get_base_station(station_id)

        return station.active_users < station.max_capacity

    def add_device(self, device: MobileDevice) -> None:
        if device.id in self.devices:
            raise ValueError(
                f"Device '{device.id}' already exists."
            )

        if device.connected_station_id is not None:
            raise ValueError(
                "New devices must initially be unconnected."
            )

        self.devices[device.id] = device

    def get_device(self, device_id: str) -> MobileDevice:
        device = self.devices.get(device_id)

        if device is None:
            raise ValueError(
                f"Device '{device_id}' not found."
            )

        return device

    def connect_device(
        self,
        device_id: str,
        station_id: str
    ) -> None:

        device = self.get_device(device_id)
        station = self.get_base_station(station_id)

        if device.connected_station_id is not None:
            raise ValueError(
                "Device is already connected to a station."
            )

        if not self.has_capacity(station_id):
            raise ValueError(
                f"Station '{station_id}' has no available capacity."
            )

        device.connected_station_id = station_id
        station.active_users += 1

    def handover_device(
        self,
        device_id: str,
        target_station_id: str
    ) -> None:

        device = self.get_device(device_id)
        target_station = self.get_base_station(
            target_station_id
        )

        source_station_id = device.connected_station_id

        if source_station_id is None:
            raise ValueError(
                "Device is not connected to any station."
            )

        if source_station_id == target_station_id:
            raise ValueError(
                "Target station is already serving the device."
            )

        source_station = self.get_base_station(
            source_station_id
        )

        if not self.has_capacity(target_station_id):
            raise ValueError(
                f"Target station '{target_station_id}' "
                "has no available capacity."
            )

        # Update connection counters.
        source_station.active_users -= 1
        target_station.active_users += 1

        # Update the device connection.
        device.connected_station_id = target_station_id

    def list_devices(self) -> list[MobileDevice]:
        return list(self.devices.values())
