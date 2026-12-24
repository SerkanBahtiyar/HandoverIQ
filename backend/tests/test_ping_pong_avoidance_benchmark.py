import math

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters, HandoverStatus
from app.engines.network.network_engine import NetworkEngine
from app.engines.mobility.mobility_engine import MobilityEngine
from app.engines.signal.signal_engine import SignalEngine
from app.engines.handover.handover_engine import HandoverEngine


def run_scenario(avoidance_enabled):
    network = NetworkEngine()
    mobility = MobilityEngine()
    signal = SignalEngine()

    station_a = BaseStation(
        id="BS-001", x=0.0, y=0.0, transmit_power_dbm=43.0
    )
    station_b = BaseStation(
        id="BS-002", x=800.0, y=0.0, transmit_power_dbm=43.0
    )

    network.add_base_station(station_a)
    network.add_base_station(station_b)

    device = MobileDevice(
        id="UE-001", x=350.0, y=0.0,
        speed_mps=50.0, direction_deg=0.0
    )

    network.add_device(device)
    network.connect_device(device.id, station_a.id)
    mobility.add_device(device)

    parameters = HandoverParameters(
        rsrp_threshold_dbm=-75.0,
        hysteresis_db=3.0,
        time_to_trigger_ms=160,
        ping_pong_avoidance_enabled=avoidance_enabled
    )

    engine = HandoverEngine(parameters)
    stations = {station_a.id: station_a, station_b.id: station_b}

    def simulate_step():
        mobility.update_position(device.id, 0.05)

        source = stations[device.connected_station_id]
        target = station_b if source.id == station_a.id else station_a

        def rsrp(station):
            distance = math.hypot(
                device.x - station.x,
                device.y - station.y
            )
            return signal.calculate_rsrp(
                transmit_power_dbm=station.transmit_power_dbm,
                distance_m=distance
            )

        return engine.process(
            network_engine=network,
            device=device,
            source_station=source,
            candidate_stations=[target],
            source_rsrp_dbm=rsrp(source),
            candidate_rsrp_values={target.id: rsrp(target)},
            time_step_ms=50.0
        )

    first_result = None
    for _ in range(1000):
        first_result = simulate_step()
        if first_result is not None:
            break

    assert first_result is not None
    assert first_result.status == HandoverStatus.SUCCESS
    assert device.connected_station_id == station_b.id

    first_handover_time = engine.simulation_time_ms[device.id]
    device.direction_deg = 180.0

    second_result = None
    for _ in range(1000):
        second_result = simulate_step()
        if second_result is not None:
            break

    assert second_result is not None
    assert second_result.status == HandoverStatus.SUCCESS
    assert device.connected_station_id == station_a.id

    report = engine.get_performance_report()

    return {
        "avoidance_enabled": avoidance_enabled,
        "total_handovers": report["total_handovers"],
        "successful_handovers": report["successful_handovers"],
        "ping_pong_count": report["ping_pong_count"],
        "handover_interval_ms": (
            engine.simulation_time_ms[device.id] - first_handover_time
        )
    }


def test_ping_pong_avoidance_benchmark():
    baseline = run_scenario(False)
    optimized = run_scenario(True)

    print("\nBASELINE:", baseline)
    print("AVOIDANCE:", optimized)

    assert baseline["total_handovers"] == 2
    assert optimized["total_handovers"] == 2

    assert baseline["successful_handovers"] == 2
    assert optimized["successful_handovers"] == 2

    assert (
        optimized["handover_interval_ms"]
        >= baseline["handover_interval_ms"]
    )

    assert (
        optimized["ping_pong_count"]
        <= baseline["ping_pong_count"]
    )
