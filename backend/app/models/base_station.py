
from pydantic import BaseModel, Field


class BaseStation(BaseModel):
    """
    Represents a cellular base station in the HandoverIQ simulation.
    """

    id: str = Field(description="Unique base station identifier")

    x: float = Field(description="X coordinate in meters")
    y: float = Field(description="Y coordinate in meters")

    transmit_power_dbm: float = Field(
        default=43.0,
        description="Transmit power in dBm"
    )

    frequency_mhz: float = Field(
        default=1800.0,
        gt=0,
        description="Operating frequency in MHz"
    )

    coverage_radius_m: float = Field(
        default=500.0,
        gt=0,
        description="Coverage radius in meters"
    )

    max_capacity: int = Field(
        default=100,
        gt=0,
        description="Maximum number of supported users"
    )

    active_users: int = Field(
        default=0,
        ge=0,
        description="Current number of connected users"
    )
