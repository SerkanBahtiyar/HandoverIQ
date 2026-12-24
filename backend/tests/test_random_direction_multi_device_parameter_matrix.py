
import math
import random

import pytest

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters, HandoverStatus
from app.engines.network.network_engine import NetworkEngine
from app.engines.mobility.mobility_engine import MobilityEngine
from app.engines.signal.signal_engine import SignalEngine
from app.engines.handover.handover_engine import HandoverEngine


@pytest.mark.parametrize("device_count", [10, 30, 50])
@pytest.mark.parametrize("ttt_ms", [80, 160, 320, 640])
@pytest.mark.parametrize("hysteresis_db", [1.0, 3.0, 5.0, 7.0])
def test_random_direction_multi_device_parameter_matrix(
    device_count,
    ttt_ms,
    hysteresis_db,
):
    random.seed(42)

    network = NetworkEngine()
    mobility = MobilityEngine()
    signal_engine = SignalEngine()

    handover_engine = HandoverEngine(
        HandoverParameters(
            rsrp_threshold_dbm=-75.0,
            hysteresis_db=hysteresis_db,
            time_to_trigger_ms=ttt_ms,
            minimum_signal_difference_db=3.0,
        )
    )

    stations = [
        BaseStation(
            id="BS-001",
            x=0.0,
            y=0.0,
            transmit_power_dbm=43.0,
            frequency_mhz=1800.0,
            coverage_radius_m=1000.0,
            max_capacity=100,
        ),
        BaseStation(
            id="BS-002",
            x=800.0,
            y=0.0,
            transmit_power_dbm=43.0,
            frequency_mhz=1800.0,
            coverage_radius_m=1000.0,
            max_capacity=100,
        ),
    ]

    for station in stations:
        network.add_base_station(station)

    devices = []
    target_handovers = 6

    for index in range(device_count):
        starts_at_a = index % 2 == 0

        direction = (
            random.uniform(0.0, 5.0)
            if starts_at_a
            else random.uniform(175.0, 185.0)
        )

        device = MobileDevice(
            id=f"UE-{index + 1:03d}",
            x=350.0 if starts_at_a else 450.0,
            y=random.uniform(-20.0, 20.0),
            speed_mps=random.uniform(45.0, 55.0),
            direction_deg=direction % 360.0,
        )

        mobility.add_device(device)
        network.add_device(device)

        serving_station = stations[0] if starts_at_a else stations[1]
        network.connect_device(device.id, serving_station.id)

        devices.append(device)

    handover_events = []
    device_handover_counts = {
        device.id: 0 for device in devices
    }
    device_ping_pong_counts = {
        device.id: 0 for device in devices
    }
    last_handover_times = {}
    handover_intervals = []

    time_step_s = 0.05
    time_step_ms = 50
    max_steps = 20000

    for step in range(1, max_steps + 1):

        active_devices = [
            device
            for device in devices
            if device_handover_counts[device.id] < target_handovers
        ]

        if not active_devices:
            break

        for device in active_devices:

            mobility.update_position(device.id, time_step_s)
            device = mobility.get_device(device.id)

            source_station = next(
                station
                for station in stations
                if station.id == device.connected_station_id
            )

            candidate_stations = [
                station
                for station in stations
                if station.id != source_station.id
            ]

            source_distance = math.hypot(
                device.x - source_station.x,
                device.y - source_station.y,
            )

            source_rsrp = signal_engine.calculate_rsrp(
                source_station.transmit_power_dbm,
                max(source_distance, 1.0),
            )

            candidate_rsrp_values = {}

            for candidate in candidate_stations:
                distance = math.hypot(
                    device.x - candidate.x,
                    device.y - candidate.y,
                )

                candidate_rsrp_values[candidate.id] = (
                    signal_engine.calculate_rsrp(
                        candidate.transmit_power_dbm,
                        max(distance, 1.0),
                    )
                )

            decision = handover_engine.process(
                device=device,
                source_station=source_station,
                candidate_stations=candidate_stations,
                source_rsrp_dbm=source_rsrp,
                candidate_rsrp_values=candidate_rsrp_values,
                network_engine=network,
                time_step_ms=time_step_ms,
            )

            if decision is None:
                continue

            if decision.status != HandoverStatus.SUCCESS:
                continue

            device_handover_counts[device.id] += 1

            current_time_ms = step * time_step_ms

            previous_time = last_handover_times.get(device.id)

            interval = (
                current_time_ms - previous_time
                if previous_time is not None
                else None
            )

            if interval is not None:
                handover_intervals.append(interval)

            last_handover_times[device.id] = current_time_ms

            is_ping_pong = handover_engine.has_ping_pong(
                device.id
            )

            if is_ping_pong:
                device_ping_pong_counts[device.id] += 1

            handover_events.append(
                {
                    "device_id": device.id,
                    "source": decision.source_station_id,
                    "target": decision.target_station_id,
                    "time_ms": current_time_ms,
                    "interval_ms": interval,
                    "ping_pong": is_ping_pong,
                }
            )

            # Handover sonrasında yönü tersine çevir.
            # Küçük rastgele açı sapması ile hareketi çeşitlendir.
            direction_change = random.uniform(-5.0, 5.0)

            device.direction_deg = (
                device.direction_deg
                + 180.0
                + direction_change
            ) % 360.0

    report = handover_engine.get_performance_report()

    total_handovers = sum(device_handover_counts.values())
    total_ping_pong = sum(device_ping_pong_counts.values())

    average_interval = (
        sum(handover_intervals) / len(handover_intervals)
        if handover_intervals
        else 0.0
    )

    ping_pong_rate = (
        total_ping_pong / total_handovers * 100
        if total_handovers
        else 0.0
    )

    print("\n" + "=" * 80)
    print("MULTI-DEVICE RANDOM DIRECTION PARAMETER MATRIX")
    print("=" * 80)

    print(f"Device count: {device_count}")
    print(f"Hysteresis: {hysteresis_db} dB")
    print(f"TTT: {ttt_ms} ms")
    print(f"Target handovers per device: {target_handovers}")

    print("\nPERFORMANCE")
    print(f"Total handovers: {total_handovers}")
    print(f"Successful handovers: {report['successful_handovers']}")
    print(f"Failed handovers: {report['failed_handovers']}")
    print(f"Ping-Pong count: {total_ping_pong}")
    print(f"Ping-Pong rate: {ping_pong_rate:.2f} %")
    print(f"Average handover interval: {average_interval:.2f} ms")

    print("\nNETWORK STATE")

    for station in stations:
        print(
            f"{station.id} active users: "
            f"{station.active_users}"
        )

    print("\nPER-DEVICE SUMMARY")

    for device in devices:
        print(
            f"{device.id} | "
            f"handovers={device_handover_counts[device.id]} | "
            f"ping_pong={device_ping_pong_counts[device.id]}"
        )

    print("\nPARAMETER COMBINATION COMPLETED")

    assert total_handovers == device_count * target_handovers

    assert report["successful_handovers"] == total_handovers
    assert report["failed_handovers"] == 0

    assert all(
        count == target_handovers
        for count in device_handover_counts.values()
    )

    assert sum(
        station.active_users for station in stations
    ) == device_count

    assert total_ping_pong <= total_handovers

    assert all(
        interval > 0
        for interval in handover_intervals
    )

    assert all(
        math.isfinite(device.x)
        and math.isfinite(device.y)
        and 0.0 <= device.direction_deg < 360.0
        for device in devices
    )
