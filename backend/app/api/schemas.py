from pydantic import BaseModel, Field, model_validator

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters


class SimulationCreateRequest(BaseModel):
    name: str = Field(default="New Simulation", min_length=1, max_length=100)
    base_stations: list[BaseStation] = Field(min_length=1)
    devices: list[MobileDevice] = Field(min_length=1)
    handover_parameters: HandoverParameters = Field(
        default_factory=HandoverParameters
    )
    adaptive_enabled: bool = False

    @model_validator(mode="after")
    def validate_unique_ids(self):
        station_ids = [station.id for station in self.base_stations]
        device_ids = [device.id for device in self.devices]

        if len(station_ids) != len(set(station_ids)):
            raise ValueError("Base station IDs must be unique.")

        if len(device_ids) != len(set(device_ids)):
            raise ValueError("Device IDs must be unique.")

        if any(device.connected_station_id is not None for device in self.devices):
            raise ValueError("New simulation devices must initially be unconnected.")

        return self


class SimulationCreateResponse(BaseModel):
    simulation_id: str
    name: str
    status: str
    base_station_count: int
    device_count: int
