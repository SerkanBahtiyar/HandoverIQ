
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


@pytest.mark.parametrize(
    "extra_distance_m",
    [0.0, 20.0, 40.0, 60.0, 100.0]
)
def test_ping_pong_movement_distance(extra_distance_m):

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

    target_handover_count = 10
    max_steps = 20000

    handover_events = []

    # Handover sonrasında ulaşılacak ek hareket noktası.
    excursion_target = None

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

        nonlocal excursion_target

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

            handover_events.append({
                "time_ms": engine.simulation_time_ms[device.id],
                "position_m": device.x,
                "source": decision.source_station_id,
                "target": decision.target_station_id,
                "ping_pong": engine.has_ping_pong(device.id)
            })

            # Cihaz, handover sonrasında belirlenen mesafe kadar
            # aynı yönde ilerledikten sonra yön değiştirecek.
            direction_sign = (
                1.0
                if device.direction_deg == 0.0
                else -1.0
            )

            excursion_target = (
                device.x
                + direction_sign * extra_distance_m
            )

            # Sıfır mesafede yön hemen değiştirilir.
            if extra_distance_m == 0.0:

                device.direction_deg = (
                    180.0
                    if device.direction_deg == 0.0
                    else 0.0
                )

                excursion_target = None

        return decision

    # --------------------------------------------------
    # MOVEMENT SIMULATION
    # --------------------------------------------------

    step_count = 0

    while (
        len(handover_events) < target_handover_count
        and step_count < max_steps
    ):

        simulate_step()
        step_count += 1

        # Handover sonrasındaki ek mesafeye ulaşıldı mı?
        if excursion_target is not None:

            reached_target = (
                device.direction_deg == 0.0
                and device.x >= excursion_target
            ) or (
                device.direction_deg == 180.0
                and device.x <= excursion_target
            )

            if reached_target:

                device.direction_deg = (
                    180.0
                    if device.direction_deg == 0.0
                    else 0.0
                )

                excursion_target = None

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    report = engine.get_performance_report()

    handover_intervals = [
        handover_events[i]["time_ms"]
        - handover_events[i - 1]["time_ms"]
        for i in range(1, len(handover_events))
    ]

    report_ping_pong_rate = report["ping_pong_rate_percent"]

    print("\n" + "=" * 75)
    print("MOVEMENT DISTANCE COMPARISON")
    print("=" * 75)

    print("Device speed:", device.speed_mps, "m/s")
    print("Extra movement distance:", extra_distance_m, "m")
    print("TTT:", parameters.time_to_trigger_ms, "ms")
    print("Hysteresis:", parameters.hysteresis_db, "dB")
    print("Simulation steps:", step_count)

    print("\nHANDOVER EVENTS")

    for index, event in enumerate(handover_events, start=1):

        print(
            f"{index}. "
            f"{event['source']} -> {event['target']} | "
            f"time={event['time_ms']} ms | "
            f"position={event['position_m']} m | "
            f"ping_pong={event['ping_pong']}"
        )

    print("\nHANDOVER INTERVALS")

    for index, interval in enumerate(handover_intervals, start=1):
        print(f"{index}. {interval} ms")

    print("\nPERFORMANCE REPORT")

    for key, value in report.items():
        print(f"{key}: {value}")

    # --------------------------------------------------
    # ASSERTIONS
    # --------------------------------------------------

    assert len(handover_events) == target_handover_count

    assert report["total_handovers"] == target_handover_count
    assert report["successful_handovers"] == target_handover_count
    assert report["failed_handovers"] == 0

    assert len(handover_intervals) == target_handover_count - 1

    assert all(interval > 0 for interval in handover_intervals)

    assert report["ping_pong_count"] <= report["successful_handovers"]

    assert (
        station_a.active_users + station_b.active_users
        == 1
    )

    print("\nMovement distance scenario passed.")
