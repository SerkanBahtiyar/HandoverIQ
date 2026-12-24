
from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters
from app.engines.network.network_engine import NetworkEngine
from app.engines.handover.handover_engine import HandoverEngine


def test_weight_sweep_diagnostic():
    network = NetworkEngine()

    source = BaseStation(
        id="SOURCE",
        x=0,
        y=0,
        max_capacity=600,
    )

    targets = [
        BaseStation(
            id=f"BS-{i:03d}",
            x=(i + 1) * 500,
            y=0,
            max_capacity=100,
        )
        for i in range(3)
    ]

    network.add_base_station(source)

    for station in targets:
        network.add_base_station(station)

    device = MobileDevice(
        id="UE-001",
        x=0,
        y=0,
    )

    network.add_device(device)
    network.connect_device(device.id, source.id)

    parameters = HandoverParameters(
        rsrp_threshold_dbm=-100.0,
        hysteresis_db=3.0,
        time_to_trigger_ms=100,
        minimum_signal_difference_db=3.0,
    )

    engine = HandoverEngine(
        parameters=parameters,
        signal_weight=0.7,
        capacity_weight=0.3,
    )

    candidate_signals = {
        "BS-000": -65.0,
        "BS-001": -67.0,
        "BS-002": -69.0,
    }

    print("\n--- FIRST PROCESS CALL ---")

    first = engine.process(
        network,
        device,
        source,
        targets,
        -110.0,
        candidate_signals,
        50.0,
    )

    print("Decision:", first)
    print("TTT elapsed:", engine.time_to_trigger.get_elapsed_time(device.id))
    print("Connected station:", device.connected_station_id)

    print("\n--- SECOND PROCESS CALL ---")

    second = engine.process(
        network,
        device,
        source,
        targets,
        -110.0,
        candidate_signals,
        50.0,
    )

    print("Decision:", second)
    print("TTT elapsed:", engine.time_to_trigger.get_elapsed_time(device.id))
    print("Connected station:", device.connected_station_id)

    print("\n--- FINAL NETWORK STATE ---")

    for station in [source] + targets:
        print(station.id, "active users:", station.active_users)
