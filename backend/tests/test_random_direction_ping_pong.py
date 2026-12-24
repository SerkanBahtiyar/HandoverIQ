
import math
import random

import pytest

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters
from app.engines.mobility.mobility_engine import MobilityEngine
from app.engines.signal.signal_engine import SignalEngine
from app.engines.handover.handover_engine import HandoverEngine
from app.engines.network.network_engine import NetworkEngine


@pytest.mark.parametrize("device_count", [10, 30, 50])
def test_random_direction_ping_pong(device_count):
    random.seed(42)

    network = NetworkEngine()
    mobility = MobilityEngine()
    signal_engine = SignalEngine()

    handover_engine = HandoverEngine(
        HandoverParameters(
            rsrp_threshold_dbm=-75.0,
            hysteresis_db=3.0,
            time_to_trigger_ms=160,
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

    for index in range(device_count):
        starts_at_a = index % 2 == 0

        initial_direction = (
            random.uniform(-3.0, 3.0)
            if starts_at_a
            else random.uniform(177.0, 183.0)
        )

        device = MobileDevice(
            id=f"UE-{index + 1:03d}",
            x=350.0 if starts_at_a else 450.0,
            y=random.uniform(-20.0, 20.0),
            speed_mps=random.uniform(45.0, 55.0),
            direction_deg=initial_direction % 360.0,
        )

        network.add_device(device)
        mobility.add_device(device)

        initial_station = stations[0] if starts_at_a else stations[1]
        network.connect_device(device.id, initial_station.id)

        devices.append(device)

    time_step_s = 0.05
    time_step_ms = 50.0
    target_handovers_per_device = 6
    max_steps_per_device = 5000

    handover_events = []
    device_handover_counts = {
        device.id: 0 for device in devices
    }
    device_intervals = {
        device.id: [] for device in devices
    }
    last_handover_times = {}

    for device in devices:
        for step in range(1, max_steps_per_device + 1):
            if (
                device_handover_counts[device.id]
                >= target_handovers_per_device
            ):
                break

            mobility.update_position(device.id, time_step_s)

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

            source_distance = max(
                math.hypot(
                    device.x - source_station.x,
                    device.y - source_station.y,
                ),
                1.0,
            )

            source_rsrp = signal_engine.calculate_rsrp(
                source_station.transmit_power_dbm,
                source_distance,
            )

            candidate_rsrp_values = {
                station.id: signal_engine.calculate_rsrp(
                    station.transmit_power_dbm,
                    max(
                        math.hypot(
                            device.x - station.x,
                            device.y - station.y,
                        ),
                        1.0,
                    ),
                )
                for station in candidate_stations
            }

            decision = handover_engine.process(
                device=device,
                source_station=source_station,
                candidate_stations=candidate_stations,
                source_rsrp_dbm=source_rsrp,
                candidate_rsrp_values=candidate_rsrp_values,
                time_step_ms=time_step_ms,
                network_engine=network,
            )

            if decision is None:
                continue

            event_time_ms = step * time_step_ms
            previous_time = last_handover_times.get(device.id)

            if previous_time is not None:
                device_intervals[device.id].append(
                    event_time_ms - previous_time
                )

            last_handover_times[device.id] = event_time_ms
            device_handover_counts[device.id] += 1

            event = {
                "device_id": device.id,
                "time_ms": event_time_ms,
                "x": device.x,
                "y": device.y,
                "source": decision.source_station_id,
                "target": decision.target_station_id,
                "status": decision.status.value,
                "ping_pong": handover_engine.has_ping_pong(
                    device.id
                ),
            }

            handover_events.append(event)

            # Handover sonrasında yönü tersine çevir.
            # Küçük rastgele açı sapmasıyla 2D hareketi koru.
            direction_change = random.uniform(-5.0, 5.0)

            device.direction_deg = (
                device.direction_deg
                + 180.0
                + direction_change
            ) % 360.0

        assert device_handover_counts[device.id] == (
            target_handovers_per_device
        ), (
            f"{device.id} hedeflenen handover sayısına ulaşamadı: "
            f"{device_handover_counts[device.id]}"
        )

    report = handover_engine.get_performance_report()

    successful_handovers = report["successful_handovers"]
    failed_handovers = report["failed_handovers"]
    ping_pong_count = report["ping_pong_count"]

    all_intervals = [
        interval
        for intervals in device_intervals.values()
        for interval in intervals
    ]

    average_interval = (
        sum(all_intervals) / len(all_intervals)
        if all_intervals
        else 0.0
    )

    station_loads = {
        station.id: station.active_users
        for station in stations
    }

    print("\n" + "=" * 80)
    print("RANDOM DIRECTION PING-PONG ANALYSIS")
    print("=" * 80)
    print(f"Device count: {device_count}")
    print(f"Target handovers per device: {target_handovers_per_device}")
    print("Movement: 2D with random direction deviation")
    print("Direction deviation: +/- 5 degrees")
    print("Speed range: 45 - 55 m/s")

    print("\nPERFORMANCE")
    print(f"Total handovers: {report['total_handovers']}")
    print(f"Successful handovers: {successful_handovers}")
    print(f"Failed handovers: {failed_handovers}")
    print(f"Ping-Pong count: {ping_pong_count}")
    print(
        f"Ping-Pong rate: "
        f"{report['ping_pong_rate_percent']:.2f} %"
    )
    print(f"Average handover interval: {average_interval:.2f} ms")

    print("\nPER-DEVICE RESULTS")

    for device in devices:
        intervals = device_intervals[device.id]

        ping_pongs = sum(
            1
            for event in handover_events
            if event["device_id"] == device.id
            and event["ping_pong"]
        )

        if intervals:
            device_average_interval = (
                sum(intervals) / len(intervals)
            )
        else:
            device_average_interval = 0.0

        print(
            f"{device.id} | "
            f"handovers={device_handover_counts[device.id]} | "
            f"ping_pong={ping_pongs} | "
            f"avg_interval={device_average_interval:.1f} ms"
        )

    print("\nNETWORK STATE")

    for station_id, active_users in station_loads.items():
        print(f"{station_id} active users: {active_users}")

    print("\nSAMPLE EVENTS")

    for event in handover_events[:10]:
        print(
            f"{event['device_id']} | "
            f"{event['source']} -> {event['target']} | "
            f"position=({event['x']:.1f}, {event['y']:.1f}) | "
            f"ping_pong={event['ping_pong']}"
        )

    assert report["total_handovers"] == (
        device_count * target_handovers_per_device
    )
    assert successful_handovers == len(handover_events)
    assert failed_handovers == 0
    assert sum(station_loads.values()) == device_count

    assert len(all_intervals) == (
        device_count * (target_handovers_per_device - 1)
    )

    assert all(interval > 0 for interval in all_intervals)
    assert 0 <= ping_pong_count <= successful_handovers

    assert all(
        0.0 <= device.direction_deg < 360.0
        for device in devices
    )

    assert all(
        math.isfinite(device.x) and math.isfinite(device.y)
        for device in devices
    )

    print("\nRandom direction Ping-Pong scenario passed.")
