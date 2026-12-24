
import math

import pytest

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import (
    HandoverParameters,
    HandoverStatus,
)

from app.engines.network.network_engine import NetworkEngine
from app.engines.mobility.mobility_engine import MobilityEngine
from app.engines.signal.signal_engine import SignalEngine
from app.engines.handover.handover_engine import HandoverEngine


@pytest.mark.parametrize("ttt_ms", [80, 160, 320, 640])
def test_ping_pong_ttt_comparison(ttt_ms):

    network = NetworkEngine()
    mobility = MobilityEngine()
    signal = SignalEngine()

    station_a = BaseStation(
        id="BS-001",
        x=0.0,
        y=0.0,
        transmit_power_dbm=43.0
    )

    station_b = BaseStation(
        id="BS-002",
        x=800.0,
        y=0.0,
        transmit_power_dbm=43.0
    )

    network.add_base_station(station_a)
    network.add_base_station(station_b)

    device = MobileDevice(
        id="UE-001",
        x=350.0,
        y=0.0,
        speed_mps=50.0,
        direction_deg=0.0
    )

    network.add_device(device)
    network.connect_device(device.id, station_a.id)
    mobility.add_device(device)

    parameters = HandoverParameters(
        rsrp_threshold_dbm=-75.0,
        hysteresis_db=3.0,
        time_to_trigger_ms=ttt_ms,
        minimum_signal_difference_db=3.0
    )

    engine = HandoverEngine(parameters)

    stations = {
        station_a.id: station_a,
        station_b.id: station_b
    }

    time_step_s = 0.05
    time_step_ms = 50.0

    def calculate_rsrp(station):

        distance = math.hypot(
            device.x - station.x,
            device.y - station.y
        )

        return signal.calculate_rsrp(
            transmit_power_dbm=station.transmit_power_dbm,
            distance_m=distance
        )

    def simulate_step():

        mobility.update_position(
            device.id,
            time_step_s
        )

        source_station = stations[
            device.connected_station_id
        ]

        candidate_station = (
            station_b
            if source_station.id == station_a.id
            else station_a
        )

        source_rsrp = calculate_rsrp(source_station)
        candidate_rsrp = calculate_rsrp(candidate_station)

        return engine.process(
            network_engine=network,
            device=device,
            source_station=source_station,
            candidate_stations=[candidate_station],
            source_rsrp_dbm=source_rsrp,
            candidate_rsrp_values={
                candidate_station.id: candidate_rsrp
            },
            time_step_ms=time_step_ms
        )

    # --------------------------------------------------
    # FORWARD MOVEMENT
    # --------------------------------------------------

    first_result = None

    for _ in range(1000):

        first_result = simulate_step()

        if first_result is not None:
            break

    assert first_result is not None
    assert first_result.status == HandoverStatus.SUCCESS
    assert device.connected_station_id == station_b.id

    first_handover_time = engine.simulation_time_ms[device.id]
    first_handover_position = device.x

    assert engine.has_ping_pong(device.id) is False

    # --------------------------------------------------
    # REVERSE MOVEMENT
    # --------------------------------------------------

    device.direction_deg = 180.0

    second_result = None

    for _ in range(1000):

        second_result = simulate_step()

        if second_result is not None:
            break

    assert second_result is not None
    assert second_result.status == HandoverStatus.SUCCESS
    assert device.connected_station_id == station_a.id

    second_handover_time = engine.simulation_time_ms[device.id]
    second_handover_position = device.x

    handover_interval = (
        second_handover_time - first_handover_time
    )

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    report = engine.get_performance_report()

    print("\n" + "=" * 70)
    print(f"TTT COMPARISON: {ttt_ms} ms")
    print("=" * 70)

    print("Device speed:", 50.0, "m/s")
    print("TTT:", ttt_ms, "ms")

    print(
        "First handover:",
        first_handover_time,
        "ms"
    )

    print(
        "First handover position:",
        first_handover_position,
        "m"
    )

    print(
        "Second handover:",
        second_handover_time,
        "ms"
    )

    print(
        "Second handover position:",
        second_handover_position,
        "m"
    )

    print(
        "Handover interval:",
        handover_interval,
        "ms"
    )

    print(
        "Ping-pong detected:",
        engine.has_ping_pong(device.id)
    )

    print("\nPERFORMANCE REPORT")

    for key, value in report.items():
        print(f"{key}: {value}")

    # --------------------------------------------------
    # ASSERTIONS
    # --------------------------------------------------

    assert handover_interval > 0

    assert report["total_handovers"] == 2
    assert report["successful_handovers"] == 2
    assert report["failed_handovers"] == 0

    expected_ping_pong = handover_interval <= 3000.0

    assert engine.has_ping_pong(device.id) == expected_ping_pong

    assert report["ping_pong_count"] == (
        1 if expected_ping_pong else 0
    )

    print("\nTTT scenario passed.")
