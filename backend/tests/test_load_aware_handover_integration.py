
from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters
from app.engines.handover.handover_engine import HandoverEngine


def create_station(station_id, active_users):
    return BaseStation(
        id=station_id,
        x=0.0,
        y=0.0,
        active_users=active_users,
        max_capacity=100
    )


def test_load_aware_never_selects_ineligible_signal_candidate():
    parameters = HandoverParameters(
        rsrp_threshold_dbm=-75.0,
        hysteresis_db=3.0,
        time_to_trigger_ms=0
    )

    engine = HandoverEngine(
        parameters=parameters,
        signal_weight=0.2,
        capacity_weight=0.8
    )

    device = MobileDevice(
        id="UE-001",
        x=100.0,
        y=0.0,
        speed_mps=0.0,
        direction_deg=0.0,
        connected_station_id="BS-001"
    )

    source = create_station("BS-001", 50)

    eligible_station = create_station("BS-002", 90)
    ineligible_station = create_station("BS-003", 0)

    decision = engine.evaluate(
        device=device,
        source_station=source,
        candidate_stations=[
            source,
            eligible_station,
            ineligible_station
        ],
        source_rsrp_dbm=-80.0,
        candidate_rsrp_values={
            "BS-001": -80.0,
            "BS-002": -70.0,
            "BS-003": -100.0
        },
        time_step_ms=0.0
    )

    assert decision is not None
    assert decision.target_station_id == "BS-002"

    print("\nLOAD-AWARE ELIGIBILITY TEST")
    print(f"Selected station: {decision.target_station_id}")
    print("Ineligible BS-003 was correctly rejected.")


def test_load_aware_respects_hysteresis():
    parameters = HandoverParameters(
        rsrp_threshold_dbm=-75.0,
        hysteresis_db=5.0,
        time_to_trigger_ms=0
    )

    engine = HandoverEngine(
        parameters=parameters,
        signal_weight=0.2,
        capacity_weight=0.8
    )

    device = MobileDevice(
        id="UE-002",
        x=100.0,
        y=0.0,
        connected_station_id="BS-001"
    )

    source = create_station("BS-001", 50)

    eligible_station = create_station("BS-002", 90)
    hysteresis_rejected_station = create_station("BS-003", 0)

    decision = engine.evaluate(
        device=device,
        source_station=source,
        candidate_stations=[
            source,
            eligible_station,
            hysteresis_rejected_station
        ],
        source_rsrp_dbm=-80.0,
        candidate_rsrp_values={
            "BS-001": -80.0,
            "BS-002": -70.0,
            "BS-003": -77.0
        },
        time_step_ms=0.0
    )

    assert decision is not None
    assert decision.target_station_id == "BS-002"

    print("\nHYSTERESIS VALIDATION TEST")
    print(f"Selected station: {decision.target_station_id}")
    print("Hysteresis-ineligible BS-003 was rejected.")
