
from pydantic import BaseModel, Field


class MobileDevice(BaseModel):
    """
    Represents a mobile device in the HandoverIQ simulation.
    """

    id: str = Field(
        description="Unique mobile device identifier"
    )

    x: float = Field(
        description="Current X coordinate in meters"
    )

    y: float = Field(
        description="Current Y coordinate in meters"
    )

    speed_mps: float = Field(
        default=0.0,
        ge=0,
        description="Movement speed in meters per second"
    )

    direction_deg: float = Field(
        default=0.0,
        ge=0,
        lt=360,
        description="Movement direction in degrees"
    )

    connected_station_id: str | None = Field(
        default=None,
        description="Currently connected base station"
    )

    group_name: str | None = Field(
        default=None,
        description="Performance group assigned to the mobile device"
    )
