
import math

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


def test_repeated_ping_pong_cycles():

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
    step_count = 0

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

            event = {
                "time_ms": engine.simulation_time_ms[device.id],
                "position_m": device.x,
                "source": decision.source_station_id,
                "target": decision.target_station_id,
                "ping_pong": engine.has_ping_pong(device.id)
            }

            handover_events.append(event)

            # Her başarılı handover sonrasında yönü tersine çevir.
            device.direction_deg = (
                180.0
                if device.direction_deg == 0.0
                else 0.0
            )

        return decision

    # --------------------------------------------------
    # REPEATED HANDOVER CYCLES
    # --------------------------------------------------

    while (
        len(handover_events) < target_handover_count
        and step_count < max_steps
    ):

        simulate_step()
        step_count += 1

    completed_cycles = len(handover_events) // 2

    report = engine.get_performance_report()

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("REPEATED PING-PONG CYCLE ANALYSIS")
    print("=" * 75)

    print("Device speed:", device.speed_mps, "m/s")
    print("Target handovers:", target_handover_count)
    print("Completed cycles:", completed_cycles)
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

    print("\nPERFORMANCE REPORT")

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nFINAL NETWORK STATE")

    print("Device connection:", device.connected_station_id)
    print("Station A active users:", station_a.active_users)
    print("Station B active users:", station_b.active_users)

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    assert len(handover_events) == target_handover_count
    assert completed_cycles == 5

    assert report["total_handovers"] == target_handover_count
    assert report["successful_handovers"] == target_handover_count
    assert report["failed_handovers"] == 0

    assert (
        station_a.active_users + station_b.active_users
        == 1
    )

    assert report["ping_pong_count"] <= target_handover_count

    print("\nRepeated cycle test passed.")
