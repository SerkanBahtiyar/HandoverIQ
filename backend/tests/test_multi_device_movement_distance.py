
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


@pytest.mark.parametrize("device_count", [10, 30, 50])
@pytest.mark.parametrize(
    "extra_distance_m",
    [0.0, 20.0, 40.0, 60.0, 100.0]
)
def test_multi_device_movement_distance(
    device_count,
    extra_distance_m
):
    network = NetworkEngine()
    mobility = MobilityEngine()
    signal = SignalEngine()

    station_a = BaseStation(
        id="BS-001",
        x=0.0,
        y=0.0,
        transmit_power_dbm=43.0,
        max_capacity=100
    )

    station_b = BaseStation(
        id="BS-002",
        x=800.0,
        y=0.0,
        transmit_power_dbm=43.0,
        max_capacity=100
    )

    network.add_base_station(station_a)
    network.add_base_station(station_b)

    devices = []

    for index in range(device_count):
        device = MobileDevice(
            id=f"UE-{index + 1:03d}",
            x=350.0,
            y=0.0,
            speed_mps=50.0,
            direction_deg=0.0
        )

        network.add_device(device)
        network.connect_device(device.id, station_a.id)
        mobility.add_device(device)

        devices.append(device)

    parameters = HandoverParameters(
        rsrp_threshold_dbm=-75.0,
        hysteresis_db=3.0,
        time_to_trigger_ms=160,
        minimum_signal_difference_db=3.0
    )

    engine = HandoverEngine(parameters)

    stations = {
        station_a.id: station_a,
        station_b.id: station_b
    }

    time_step_s = 0.05
    time_step_ms = 50.0

    target_handovers_per_device = 10
    max_steps = 20000

    handover_events = {
        device.id: []
        for device in devices
    }

    excursion_targets = {
        device.id: None
        for device in devices
    }

    def calculate_rsrp(device, station):
        distance = math.hypot(
            device.x - station.x,
            device.y - station.y
        )

        return signal.calculate_rsrp(
            transmit_power_dbm=station.transmit_power_dbm,
            distance_m=distance
        )

    def simulate_device_step(device):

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

        source_rsrp = calculate_rsrp(
            device,
            source_station
        )

        candidate_rsrp = calculate_rsrp(
            device,
            candidate_station
        )

        decision = engine.process(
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

        if decision is not None:

            assert decision.status == HandoverStatus.SUCCESS

            handover_events[device.id].append({
                "time_ms": engine.simulation_time_ms[device.id],
                "position_m": device.x,
                "source": decision.source_station_id,
                "target": decision.target_station_id,
                "ping_pong": engine.has_ping_pong(device.id)
            })

            direction_sign = (
                1.0
                if device.direction_deg == 0.0
                else -1.0
            )

            excursion_targets[device.id] = (
                device.x
                + direction_sign * extra_distance_m
            )

            if extra_distance_m == 0.0:
                device.direction_deg = (
                    180.0
                    if device.direction_deg == 0.0
                    else 0.0
                )

                excursion_targets[device.id] = None

        target = excursion_targets[device.id]

        if target is not None:

            reached_target = (
                device.direction_deg == 0.0
                and device.x >= target
            ) or (
                device.direction_deg == 180.0
                and device.x <= target
            )

            if reached_target:
                device.direction_deg = (
                    180.0
                    if device.direction_deg == 0.0
                    else 0.0
                )

                excursion_targets[device.id] = None

    # --------------------------------------------------
    # SIMULATION
    # --------------------------------------------------

    step_count = 0

    while step_count < max_steps:

        completed_devices = sum(
            len(handover_events[device.id])
            >= target_handovers_per_device
            for device in devices
        )

        if completed_devices == device_count:
            break

        for device in devices:

            if (
                len(handover_events[device.id])
                < target_handovers_per_device
            ):
                simulate_device_step(device)

        step_count += 1

    # --------------------------------------------------
    # AGGREGATED RESULTS
    # --------------------------------------------------

    report = engine.get_performance_report()

    total_expected_handovers = (
        device_count * target_handovers_per_device
    )

    all_intervals = []

    for device in devices:
        events = handover_events[device.id]

        intervals = [
            events[i]["time_ms"] - events[i - 1]["time_ms"]
            for i in range(1, len(events))
        ]

        all_intervals.extend(intervals)

    detected_ping_pongs = report["ping_pong_count"]

    ping_pong_rate = (
        detected_ping_pongs / total_expected_handovers * 100
    )

    average_interval = (
        sum(all_intervals) / len(all_intervals)
        if all_intervals
        else 0.0
    )

    print("\n" + "=" * 75)
    print("MULTI-DEVICE MOVEMENT DISTANCE ANALYSIS")
    print("=" * 75)

    print("Device count:", device_count)
    print("Extra movement distance:", extra_distance_m, "m")
    print("Speed: 50 m/s")
    print("TTT:", parameters.time_to_trigger_ms, "ms")
    print("Hysteresis:", parameters.hysteresis_db, "dB")
    print("Simulation steps:", step_count)

    print("\nAGGREGATED RESULTS")
    print("Expected handovers:", total_expected_handovers)
    print("Actual handovers:", report["total_handovers"])
    print("Successful handovers:", report["successful_handovers"])
    print("Failed handovers:", report["failed_handovers"])
    print("Ping-Pong count:", detected_ping_pongs)
    print("Ping-Pong rate:", round(ping_pong_rate, 2), "%")
    print("Average handover interval:", round(average_interval, 2), "ms")

    print("\nPER-STATION LOAD")
    print("BS-001 active users:", station_a.active_users)
    print("BS-002 active users:", station_b.active_users)

    # --------------------------------------------------
    # ASSERTIONS
    # --------------------------------------------------

    assert all(
        len(handover_events[device.id])
        == target_handovers_per_device
        for device in devices
    )

    assert report["total_handovers"] == total_expected_handovers
    assert report["successful_handovers"] == total_expected_handovers
    assert report["failed_handovers"] == 0

    assert report["ping_pong_count"] <= total_expected_handovers

    assert (
        station_a.active_users + station_b.active_users
        == device_count
    )

    assert all(
        device.connected_station_id in stations
        for device in devices
    )

    assert len(all_intervals) == (
        device_count * (target_handovers_per_device - 1)
    )

    print("\nMulti-device movement distance scenario passed.")
