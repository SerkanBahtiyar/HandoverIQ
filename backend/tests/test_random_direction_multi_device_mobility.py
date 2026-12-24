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
def test_random_direction_multi_device_mobility(device_count):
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
        device = MobileDevice(
            id=f"UE-{index + 1:03d}",
            x=random.uniform(250.0, 550.0),
            y=random.uniform(-100.0, 100.0),
            speed_mps=random.uniform(20.0, 70.0),
            direction_deg=random.uniform(0.0, 360.0),
        )

        network.add_device(device)
        mobility.add_device(device)

        initial_signals = {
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
            for station in stations
        }

        strongest_station = max(
            stations,
            key=lambda station: initial_signals[station.id],
        )

        network.connect_device(device.id, strongest_station.id)
        devices.append(device)

    time_step_s = 0.05
    time_step_ms = 50.0
    direction_change_interval = 40
    max_steps = 2000

    handover_events = []
    initial_positions = {
        device.id: (device.x, device.y)
        for device in devices
    }
    initial_directions = {
        device.id: device.direction_deg
        for device in devices
    }

    for step in range(1, max_steps + 1):
        for index, device in enumerate(devices):
            if step % direction_change_interval == 0:
                # Her cihazın yönünü bağımsız olarak değiştir.
                direction_change = random.uniform(-90.0, 90.0)
                device.direction_deg = (
                    device.direction_deg + direction_change
                ) % 360.0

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

            if decision is not None:
                handover_events.append(
                    {
                        "device_id": device.id,
                        "step": step,
                        "time_ms": step * time_step_ms,
                        "x": device.x,
                        "y": device.y,
                        "source": decision.source_station_id,
                        "target": decision.target_station_id,
                        "status": decision.status.value,
                        "ping_pong": handover_engine.has_ping_pong(
                            device.id
                        ),
                    }
                )

        if step % 100 == 0:
            print(
                f"Step {step}: "
                f"{len(handover_events)} handovers"
            )

    final_positions = {
        device.id: (device.x, device.y)
        for device in devices
    }

    moved_devices = sum(
        1
        for device_id in initial_positions
        if initial_positions[device_id] != final_positions[device_id]
    )

    changed_direction_devices = sum(
        1
        for device in devices
        if device.direction_deg != initial_directions[device.id]
    )

    report = handover_engine.get_performance_report()

    successful_handovers = report["successful_handovers"]
    failed_handovers = report["failed_handovers"]
    ping_pong_count = report["ping_pong_count"]

    station_loads = {
        station.id: station.active_users
        for station in stations
    }

    print("\n" + "=" * 80)
    print("RANDOM DIRECTION MULTI-DEVICE MOBILITY ANALYSIS")
    print("=" * 80)
    print(f"Device count: {device_count}")
    print("Movement model: 2D random direction changes")
    print("Direction change interval: 40 simulation steps")
    print("Speed range: 20 - 70 m/s")
    print(f"Simulation steps: {max_steps}")
    print(f"Moved devices: {moved_devices}")
    print(f"Changed direction devices: {changed_direction_devices}")

    print("\nPERFORMANCE")
    print(f"Total handovers: {report['total_handovers']}")
    print(f"Successful handovers: {successful_handovers}")
    print(f"Failed handovers: {failed_handovers}")
    print(f"Ping-Pong count: {ping_pong_count}")
    print(
        f"Ping-Pong rate: "
        f"{report['ping_pong_rate_percent']:.2f} %"
    )

    print("\nNETWORK STATE")
    for station_id, active_users in station_loads.items():
        print(f"{station_id} active users: {active_users}")

    print("\nSAMPLE HANDOVER EVENTS")
    for event in handover_events[:10]:
        print(
            f"{event['device_id']} | "
            f"{event['source']} -> {event['target']} | "
            f"position=({event['x']:.1f}, {event['y']:.1f}) | "
            f"status={event['status']} | "
            f"ping_pong={event['ping_pong']}"
        )

    assert moved_devices == device_count
    assert changed_direction_devices > 0
    assert report["total_handovers"] == len(handover_events)
    assert successful_handovers + failed_handovers == len(handover_events)
    assert successful_handovers == len(handover_events)
    assert sum(station_loads.values()) == device_count
    assert 0 <= ping_pong_count <= successful_handovers
    assert all(
        math.isfinite(device.x) and math.isfinite(device.y)
        for device in devices
    )

    print("\nRandom direction mobility scenario passed.")