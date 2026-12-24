
import math

import pytest

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters, HandoverStatus

from app.engines.network.network_engine import NetworkEngine
from app.engines.mobility.mobility_engine import MobilityEngine
from app.engines.signal.signal_engine import SignalEngine
from app.engines.handover.handover_engine import HandoverEngine


@pytest.mark.parametrize("device_count", [10, 30, 50])
def test_heterogeneous_multi_device_mobility(device_count):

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

    stations = {
        station_a.id: station_a,
        station_b.id: station_b
    }

    parameters = HandoverParameters(
        rsrp_threshold_dbm=-75.0,
        hysteresis_db=3.0,
        time_to_trigger_ms=160,
        minimum_signal_difference_db=3.0
    )

    engine = HandoverEngine(parameters)

    # Farklı hızlar, farklı cihazlara döngüsel atanır.
    speed_values = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0]

    devices = []
    device_speeds = {}

    target_handovers_per_device = 6
    max_steps = 20000

    handover_events = {}

    # --------------------------------------------------
    # DEVICE INITIALIZATION
    # --------------------------------------------------

    for index in range(device_count):

        speed = speed_values[index % len(speed_values)]

        # Cihazların yarısı A'dan B'ye,
        # diğer yarısı B'den A'ya hareket ederek başlayacak.
        starts_from_a = index % 2 == 0

        if starts_from_a:
            station_id = station_a.id
            direction = 0.0
            x_position = 350.0 + (index % 5) * 5.0
        else:
            station_id = station_b.id
            direction = 180.0
            x_position = 450.0 - (index % 5) * 5.0

        device = MobileDevice(
            id=f"UE-{index + 1:03d}",
            x=x_position,
            y=0.0,
            speed_mps=speed,
            direction_deg=direction
        )

        network.add_device(device)
        network.connect_device(device.id, station_id)
        mobility.add_device(device)

        devices.append(device)
        device_speeds[device.id] = speed
        handover_events[device.id] = []

    # --------------------------------------------------
    # SIGNAL CALCULATION
    # --------------------------------------------------

    def calculate_rsrp(device, station):

        distance = math.hypot(
            device.x - station.x,
            device.y - station.y
        )

        return signal.calculate_rsrp(
            transmit_power_dbm=station.transmit_power_dbm,
            distance_m=distance
        )

    # --------------------------------------------------
    # SIMULATION
    # --------------------------------------------------

    time_step_s = 0.05
    time_step_ms = 50.0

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

            # Her başarılı handover sonrasında cihaz
            # ters yönde hareket etmeye başlar.
            device.direction_deg = (
                180.0
                if device.direction_deg == 0.0
                else 0.0
            )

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
    # PER-DEVICE ANALYSIS
    # --------------------------------------------------

    all_intervals = []
    all_speeds = []

    device_ping_pong_counts = []
    device_handover_counts = []

    print("\n" + "=" * 80)
    print("HETEROGENEOUS MULTI-DEVICE MOBILITY ANALYSIS")
    print("=" * 80)

    print("Device count:", device_count)
    print("Speed range:", min(speed_values), "-", max(speed_values), "m/s")
    print("TTT:", parameters.time_to_trigger_ms, "ms")
    print("Hysteresis:", parameters.hysteresis_db, "dB")
    print("Simulation steps:", step_count)

    print("\nPER-DEVICE RESULTS")

    for device in devices:

        events = handover_events[device.id]

        intervals = [
            events[i]["time_ms"] - events[i - 1]["time_ms"]
            for i in range(1, len(events))
        ]

        ping_pong_count = sum(
            event["ping_pong"]
            for event in events
        )

        all_intervals.extend(intervals)
        all_speeds.append(device_speeds[device.id])

        device_ping_pong_counts.append(ping_pong_count)
        device_handover_counts.append(len(events))

        print(
            f"{device.id} | "
            f"speed={device_speeds[device.id]:.1f} m/s | "
            f"handovers={len(events)} | "
            f"ping_pong={ping_pong_count} | "
            f"final_station={device.connected_station_id}"
        )

    # --------------------------------------------------
    # AGGREGATED PERFORMANCE
    # --------------------------------------------------

    report = engine.get_performance_report()

    expected_handovers = (
        device_count * target_handovers_per_device
    )

    total_ping_pongs = report["ping_pong_count"]

    ping_pong_rate = (
        total_ping_pongs / expected_handovers * 100
    )

    average_interval = (
        sum(all_intervals) / len(all_intervals)
        if all_intervals
        else 0.0
    )

    average_speed = sum(all_speeds) / len(all_speeds)

    print("\n" + "=" * 80)
    print("AGGREGATED RESULTS")
    print("=" * 80)

    print("Expected handovers:", expected_handovers)
    print("Actual handovers:", report["total_handovers"])
    print("Successful handovers:", report["successful_handovers"])
    print("Failed handovers:", report["failed_handovers"])
    print("Ping-Pong count:", total_ping_pongs)
    print("Ping-Pong rate:", round(ping_pong_rate, 2), "%")
    print("Average device speed:", round(average_speed, 2), "m/s")
    print("Average handover interval:", round(average_interval, 2), "ms")

    print("\nNETWORK STATE")
    print("BS-001 active users:", station_a.active_users)
    print("BS-002 active users:", station_b.active_users)

    # --------------------------------------------------
    # ASSERTIONS
    # --------------------------------------------------

    assert step_count < max_steps

    assert all(
        count == target_handovers_per_device
        for count in device_handover_counts
    )

    assert report["total_handovers"] == expected_handovers
    assert report["successful_handovers"] == expected_handovers
    assert report["failed_handovers"] == 0

    assert total_ping_pongs <= expected_handovers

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

    assert all(interval > 0 for interval in all_intervals)

    # Her cihazın kendi hızına ve hareket geçmişine sahip olduğunu doğrula.
    assert len(set(all_speeds)) > 1

    print("\nHeterogeneous mobility scenario passed.")
