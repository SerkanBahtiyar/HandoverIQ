
import time

import pytest

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import (
    HandoverParameters,
    HandoverStatus,
)
from app.engines.network.network_engine import NetworkEngine
from app.engines.handover.handover_engine import HandoverEngine


@pytest.mark.parametrize("device_count", [100, 200, 500])
def test_handover_engine_stress(device_count):
    network = NetworkEngine()

    source_station = BaseStation(
        id="BS-001",
        x=0.0,
        y=0.0,
        coverage_radius_m=1000.0,
        max_capacity=device_count + 100,
    )

    target_station = BaseStation(
        id="BS-002",
        x=1000.0,
        y=0.0,
        coverage_radius_m=1000.0,
        max_capacity=device_count + 100,
    )

    network.add_base_station(source_station)
    network.add_base_station(target_station)

    parameters = HandoverParameters(
        rsrp_threshold_dbm=-75.0,
        hysteresis_db=3.0,
        time_to_trigger_ms=100,
        minimum_signal_difference_db=3.0,
    )

    handover_engine = HandoverEngine(parameters=parameters)

    devices = []

    for index in range(device_count):
        device = MobileDevice(
            id=f"UE-{index:03d}",
            x=100.0 + (index % 50) * 5.0,
            y=float(index // 50) * 5.0,
            speed_mps=10.0,
            direction_deg=0.0,
        )

        network.add_device(device)
        network.connect_device(device.id, source_station.id)
        devices.append(device)

    successful_handovers = 0
    failed_handovers = 0
    unexpected_results = 0

    start_time = time.perf_counter()

    for device in devices:
        for _ in range(2):
            result = handover_engine.process(
                network_engine=network,
                device=device,
                source_station=source_station,
                candidate_stations=[target_station],
                source_rsrp_dbm=-85.0,
                candidate_rsrp_values={
                    target_station.id: -65.0
                },
                time_step_ms=50,
            )

            if result is not None:
                if result.status == HandoverStatus.SUCCESS:
                    successful_handovers += 1
                elif result.status == HandoverStatus.FAILED:
                    failed_handovers += 1
                else:
                    unexpected_results += 1

    elapsed_time = time.perf_counter() - start_time

    # Ağ bağlantılarının son durumunu doğrula.
    connected_to_target = sum(
        device.connected_station_id == target_station.id
        for device in devices
    )

    assert successful_handovers == device_count
    assert failed_handovers == 0
    assert unexpected_results == 0
    assert connected_to_target == device_count

    assert source_station.active_users == 0
    assert target_station.active_users == device_count

    handovers_per_second = (
        successful_handovers / elapsed_time
        if elapsed_time > 0
        else float("inf")
    )

    print("\n" + "=" * 60)
    print("HANDOVER ENGINE STRESS TEST")
    print("=" * 60)
    print(f"Device count          : {device_count}")
    print(f"Base station count    : 2")
    print(f"Successful handovers  : {successful_handovers}")
    print(f"Failed handovers      : {failed_handovers}")
    print(f"Connected to target   : {connected_to_target}")
    print(f"Source active users   : {source_station.active_users}")
    print(f"Target active users   : {target_station.active_users}")
    print(f"Elapsed time          : {elapsed_time:.4f} seconds")
    print(f"Handovers per second  : {handovers_per_second:.2f}")
    print("=" * 60)
