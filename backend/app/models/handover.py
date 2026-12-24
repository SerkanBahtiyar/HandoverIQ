from enum import Enum

from pydantic import BaseModel, Field


class HandoverType(str, Enum):
    """
    Types of handover decisions.
    """

    INTRA_FREQUENCY = "intra_frequency"
    INTER_FREQUENCY = "inter_frequency"
    INTER_RAT = "inter_rat"


class HandoverStatus(str, Enum):
    """
    Handover execution status.
    """

    PENDING = "pending"
    SUCCESS = "success"
    FAILED = "failed"


class HandoverDecision(BaseModel):
    """
    Represents a handover decision between two base stations.
    """

    device_id: str = Field(
        description="Mobile device identifier"
    )

    source_station_id: str = Field(
        description="Currently serving base station"
    )

    target_station_id: str = Field(
        description="Target base station"
    )

    handover_type: HandoverType = Field(
        default=HandoverType.INTRA_FREQUENCY
    )

    source_rsrp_dbm: float = Field(
        description="Current base station RSRP"
    )

    target_rsrp_dbm: float = Field(
        description="Target base station RSRP"
    )

    status: HandoverStatus = Field(
        default=HandoverStatus.PENDING
    )

    reason: str = Field(
        default="",
        description="Reason for the handover decision"
    )


class HandoverParameters(BaseModel):
    """
    Configuration parameters for handover algorithms.
    """

    rsrp_threshold_dbm: float = -110.0

    hysteresis_db: float = Field(
        default=3.0,
        ge=0
    )

    time_to_trigger_ms: int = Field(
        default=160,
        ge=0
    )

    minimum_signal_difference_db: float = Field(
        default=3.0,
        ge=0
    )

    load_weight: float = Field(
        default=0.3,
        ge=0,
        le=1
    )

    ping_pong_avoidance_enabled: bool = False

    ping_pong_max_penalty_db: float = Field(
        default=6.0,
        ge=0,
        allow_inf_nan=False
    )

    ping_pong_decay_time_ms: float = Field(
        default=1000.0,
        gt=0,
        allow_inf_nan=False
    )
