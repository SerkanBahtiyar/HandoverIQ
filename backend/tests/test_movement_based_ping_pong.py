
import math

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters, HandoverStatus

from app.engines.network.network_engine import NetworkEngine
from app.engines.mobility.mobility_engine import MobilityEngine
from app.engines.signal.signal_engine import SignalEngine
from app.engines.handover.handover_engine import HandoverEngine


def test_movement_based_ping_pong():

    # --------------------------------------------------
    # 1. NETWORK SETUP
    # --------------------------------------------------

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

    handover_engine = HandoverEngine(parameters)

    stations = {
        station_a.id: station_a,
        station_b.id: station_b
    }

    time_step_s = 0.05
    time_step_ms = 50.0

    first_handover = None
    second_handover = None

    # --------------------------------------------------
    # 2. MOVEMENT AND SIGNAL CALCULATION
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

        source_rsrp = calculate_rsrp(
            device,
            source_station
        )

        candidate_rsrp = calculate_rsrp(
            device,
            candidate_station
        )

        return handover_engine.process(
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
    # 3. FORWARD MOVEMENT: BS-001 -> BS-002
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("MOVEMENT-BASED PING-PONG SIMULATION")
    print("=" * 70)

    print("\nFORWARD MOVEMENT")
    print("Direction: East")
    print("Speed:", device.speed_mps, "m/s")

    for step in range(300):

        result = simulate_step()

        if result is not None:

            assert result.status == HandoverStatus.SUCCESS

            first_handover = result

            print("\nFirst handover detected")
            print("Position:", round(device.x, 2), "m")
            print(
                result.source_station_id,
                "->",
                result.target_station_id
            )
            print("Source RSRP:", result.source_rsrp_dbm)
            print("Target RSRP:", result.target_rsrp_dbm)

            break

    assert first_handover is not None
    assert device.connected_station_id == station_b.id
    assert handover_engine.has_ping_pong(device.id) is False

    # --------------------------------------------------
    # 4. REVERSE MOVEMENT: BS-002 -> BS-001
    # --------------------------------------------------

    device.direction_deg = 180.0

    print("\nREVERSE MOVEMENT")
    print("Direction: West")
    print("Speed:", device.speed_mps, "m/s")

    for step in range(300):

        result = simulate_step()

        if result is not None:

            assert result.status == HandoverStatus.SUCCESS

            second_handover = result

            print("\nSecond handover detected")
            print("Position:", round(device.x, 2), "m")
            print(
                result.source_station_id,
                "->",
                result.target_station_id
            )
            print("Source RSRP:", result.source_rsrp_dbm)
            print("Target RSRP:", result.target_rsrp_dbm)

            break

    assert second_handover is not None
    assert device.connected_station_id == station_a.id
    assert handover_engine.has_ping_pong(device.id) is True

    # --------------------------------------------------
    # 5. PING-PONG CHRONOLOGY
    # --------------------------------------------------

    history = handover_engine.get_handover_history(
        device.id
    )

    assert len(history) == 2

    first_event = history[0]
    second_event = history[1]

    handover_interval_ms = (
        second_event.timestamp_ms
        - first_event.timestamp_ms
    )

    assert handover_interval_ms > 0
    assert handover_interval_ms <= 3000.0

    # --------------------------------------------------
    # 6. PERFORMANCE REPORT
    # --------------------------------------------------

    report = handover_engine.get_performance_report()

    assert report["total_handovers"] == 2
    assert report["successful_handovers"] == 2
    assert report["failed_handovers"] == 0
    assert report["ping_pong_count"] == 1
    assert report["ping_pong_rate_percent"] == 50.0

    print("\n" + "=" * 70)
    print("SIMULATION RESULTS")
    print("=" * 70)

    print("First handover time:", first_event.timestamp_ms, "ms")
    print("Second handover time:", second_event.timestamp_ms, "ms")
    print("Handover interval:", handover_interval_ms, "ms")
    print("Final device position:", round(device.x, 2), "m")
    print("Final connected station:", device.connected_station_id)
    print("Ping-pong detected:", handover_engine.has_ping_pong(device.id))

    print("\nPERFORMANCE REPORT")

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nMovement-based ping-pong simulation passed.")
