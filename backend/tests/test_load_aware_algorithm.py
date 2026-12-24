import pytest

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.engines.handover.load_aware_algorithm import (
    LoadAwareHandoverAlgorithm,
)


def create_station(
    station_id: str,
    active_users: int,
    max_capacity: int = 100,
) -> BaseStation:
    return BaseStation(
        id=station_id,
        x=0.0,
        y=0.0,
        active_users=active_users,
        max_capacity=max_capacity,
    )


def create_device() -> MobileDevice:
    return MobileDevice(
        id="UE-001",
        x=100.0,
        y=0.0,
        speed_mps=10.0,
        direction_deg=0.0,
        connected_station_id="BS-001",
    )


def test_load_aware_selects_best_combined_score():
    algorithm = LoadAwareHandoverAlgorithm()

    device = create_device()

    source = create_station("BS-001", 50)
    candidate_a = create_station("BS-002", 90)
    candidate_b = create_station("BS-003", 20)

    decision = algorithm.evaluate(
        device=device,
        source_station=source,
        candidate_stations=[
            source,
            candidate_a,
            candidate_b,
        ],
        candidate_rsrp_values={
            "BS-001": -85.0,
            "BS-002": -65.0,
            "BS-003": -80.0,
        },
    )

    assert decision is not None
    assert decision.target_station_id == "BS-003"

    print("\nBEST COMBINED SCORE")
    print("Selected station:", decision.target_station_id)
    print("Reason:", decision.reason)


def test_capacity_can_outweigh_signal_strength():
    algorithm = LoadAwareHandoverAlgorithm(
        signal_weight=0.4,
        capacity_weight=0.6,
    )

    device = create_device()

    source = create_station("BS-001", 50)
    strong_signal = create_station("BS-002", 95)
    available_capacity = create_station("BS-003", 10)

    decision = algorithm.evaluate(
        device=device,
        source_station=source,
        candidate_stations=[
            strong_signal,
            available_capacity,
        ],
        candidate_rsrp_values={
            "BS-001": -85.0,
            "BS-002": -65.0,
            "BS-003": -80.0,
        },
    )

    assert decision is not None
    assert decision.target_station_id == "BS-003"

    print("\nCAPACITY-PRIORITY SCENARIO")
    print("Selected station:", decision.target_station_id)
    print("Reason:", decision.reason)


def test_full_capacity_station_is_excluded():
    algorithm = LoadAwareHandoverAlgorithm()

    device = create_device()

    source = create_station("BS-001", 50)
    full_station = create_station("BS-002", 100)
    available_station = create_station("BS-003", 90)

    decision = algorithm.evaluate(
        device=device,
        source_station=source,
        candidate_stations=[
            full_station,
            available_station,
        ],
        candidate_rsrp_values={
            "BS-001": -85.0,
            "BS-002": -60.0,
            "BS-003": -90.0,
        },
    )

    assert decision is not None
    assert decision.target_station_id == "BS-003"


def test_no_eligible_candidate_returns_none():
    algorithm = LoadAwareHandoverAlgorithm()

    device = create_device()

    source = create_station("BS-001", 50)
    full_a = create_station("BS-002", 100)
    full_b = create_station("BS-003", 100)

    decision = algorithm.evaluate(
        device=device,
        source_station=source,
        candidate_stations=[
            full_a,
            full_b,
        ],
        candidate_rsrp_values={
            "BS-002": -70.0,
            "BS-003": -80.0,
        },
    )

    assert decision is None


@pytest.mark.parametrize(
    "signal_weight, capacity_weight",
    [
        (-0.1, 0.5),
        (0.5, -0.1),
        (0.0, 0.0),
    ],
)
def test_invalid_weights_are_rejected(
    signal_weight,
    capacity_weight,
):
    with pytest.raises(ValueError):
        LoadAwareHandoverAlgorithm(
            signal_weight=signal_weight,
            capacity_weight=capacity_weight,
        )


def test_invalid_signal_normalization_range_is_rejected():
    with pytest.raises(ValueError):
        LoadAwareHandoverAlgorithm(
            min_signal_dbm=-60.0,
            max_signal_dbm=-120.0,
        )