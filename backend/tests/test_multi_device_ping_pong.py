
import pytest

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import (
    HandoverParameters,
    HandoverStatus,
)
from app.engines.network.network_engine import NetworkEngine
from app.engines.handover.handover_engine import HandoverEngine


@pytest.mark.parametrize("device_count", [10, 30, 50])
def test_multi_device_ping_pong(device_count):

    network = NetworkEngine()

    station_a = BaseStation(
        id="BS-001",
        x=0.0,
        y=0.0,
        max_capacity=100
    )

    station_b = BaseStation(
        id="BS-002",
        x=500.0,
        y=0.0,
        max_capacity=100
    )

    network.add_base_station(station_a)
    network.add_base_station(station_b)

    parameters = HandoverParameters(
        rsrp_threshold_dbm=-75.0,
        hysteresis_db=3.0,
        time_to_trigger_ms=100,
        minimum_signal_difference_db=3.0
    )

    engine = HandoverEngine(parameters=parameters)

    devices = []

    # Create and connect devices
    for index in range(device_count):

        device = MobileDevice(
            id=f"UE-{index + 1:03d}",
            x=100.0 + index,
            y=0.0
        )

        network.add_device(device)
        network.connect_device(device.id, station_a.id)

        devices.append(device)

    # First direction: BS-001 -> BS-002
    for device in devices:

        result = None

        for _ in range(2):
            result = engine.process(
                network_engine=network,
                device=device,
                source_station=station_a,
                candidate_stations=[station_b],
                source_rsrp_dbm=-85.0,
                candidate_rsrp_values={
                    station_b.id: -65.0
                },
                time_step_ms=50
            )

        assert result is not None
        assert result.status == HandoverStatus.SUCCESS
        assert device.connected_station_id == station_b.id

        # One handover alone must not trigger ping-pong.
        assert engine.has_ping_pong(device.id) is False

    # Second direction: BS-002 -> BS-001
    for device in devices:

        result = None

        for _ in range(2):
            result = engine.process(
                network_engine=network,
                device=device,
                source_station=station_b,
                candidate_stations=[station_a],
                source_rsrp_dbm=-85.0,
                candidate_rsrp_values={
                    station_a.id: -65.0
                },
                time_step_ms=50
            )

        assert result is not None
        assert result.status == HandoverStatus.SUCCESS
        assert device.connected_station_id == station_a.id

        # Reverse handover must trigger ping-pong.
        assert engine.has_ping_pong(device.id) is True

    # Verify independent histories for every device.
    for device in devices:

        history = engine.get_handover_history(device.id)

        assert len(history) == 2

        assert history[0].source_station_id == station_a.id
        assert history[0].target_station_id == station_b.id

        assert history[1].source_station_id == station_b.id
        assert history[1].target_station_id == station_a.id

    # Verify aggregate performance metrics.
    report = engine.get_performance_report()

    expected_total = device_count * 2

    assert report["total_handovers"] == expected_total
    assert report["successful_handovers"] == expected_total
    assert report["failed_handovers"] == 0
    assert report["success_rate_percent"] == 100.0

    assert report["ping_pong_count"] == device_count
    assert report["ping_pong_rate_percent"] == 50.0

    assert station_a.active_users == device_count
    assert station_b.active_users == 0

    print("\n" + "=" * 70)
    print(f"MULTI-DEVICE PING-PONG TEST: {device_count} DEVICES")
    print("=" * 70)

    print("Devices:", device_count)
    print("Total handovers:", report["total_handovers"])
    print("Successful handovers:", report["successful_handovers"])
    print("Failed handovers:", report["failed_handovers"])
    print("Ping-pong events:", report["ping_pong_count"])
    print("Success rate:", report["success_rate_percent"], "%")
    print("Ping-pong rate:", report["ping_pong_rate_percent"], "%")
    print("Final BS-001 users:", station_a.active_users)
    print("Final BS-002 users:", station_b.active_users)

    print("\nAll device histories verified independently.")
