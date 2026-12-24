
from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import (
    HandoverParameters,
    HandoverStatus,
)
from app.engines.network.network_engine import NetworkEngine
from app.engines.handover.handover_engine import HandoverEngine


def test_handover_ping_pong_integration():

    network = NetworkEngine()

    station_a = BaseStation(id="BS-001", x=0.0, y=0.0)
    station_b = BaseStation(id="BS-002", x=500.0, y=0.0)

    network.add_base_station(station_a)
    network.add_base_station(station_b)

    device = MobileDevice(
        id="UE-001",
        x=100.0,
        y=0.0
    )

    network.add_device(device)
    network.connect_device(device.id, station_a.id)

    parameters = HandoverParameters(
        rsrp_threshold_dbm=-75.0,
        hysteresis_db=3.0,
        time_to_trigger_ms=100,
        minimum_signal_difference_db=3.0
    )

    engine = HandoverEngine(parameters=parameters)

    # First handover: BS-001 -> BS-002
    first_result = None

    for _ in range(2):
        first_result = engine.process(
            network_engine=network,
            device=device,
            source_station=station_a,
            candidate_stations=[station_b],
            source_rsrp_dbm=-85.0,
            candidate_rsrp_values={station_b.id: -65.0},
            time_step_ms=50
        )

    assert first_result is not None
    assert first_result.status == HandoverStatus.SUCCESS
    assert device.connected_station_id == station_b.id
    assert engine.has_ping_pong(device.id) is False

    # Second handover: BS-002 -> BS-001
    second_result = None

    for _ in range(2):
        second_result = engine.process(
            network_engine=network,
            device=device,
            source_station=station_b,
            candidate_stations=[station_a],
            source_rsrp_dbm=-85.0,
            candidate_rsrp_values={station_a.id: -65.0},
            time_step_ms=50
        )

    assert second_result is not None
    assert second_result.status == HandoverStatus.SUCCESS
    assert device.connected_station_id == station_a.id
    assert engine.has_ping_pong(device.id) is True

    # Verify handover history
    history = engine.get_handover_history(device.id)

    assert len(history) == 2
    assert history[0].source_station_id == "BS-001"
    assert history[0].target_station_id == "BS-002"
    assert history[1].source_station_id == "BS-002"
    assert history[1].target_station_id == "BS-001"

    # Verify performance report
    report = engine.get_performance_report()

    print("\n" + "=" * 70)
    print("HANDOVER PERFORMANCE REPORT")
    print("=" * 70)

    for key, value in report.items():
        print(f"{key}: {value}")

    assert report["total_handovers"] == 2
    assert report["successful_handovers"] == 2
    assert report["failed_handovers"] == 0
    assert report["success_rate_percent"] == 100.0
    assert report["failure_rate_percent"] == 0.0
    assert report["ping_pong_count"] == 1
    assert report["ping_pong_rate_percent"] == 50.0

    print("\nAll integration and performance assertions passed.")
