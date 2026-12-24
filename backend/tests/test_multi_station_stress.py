
import time
import statistics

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
def test_multi_station_load_aware_stress(device_count):
    network = NetworkEngine()

    source_station = BaseStation(
        id="BS-000",
        x=0.0,
        y=0.0,
        coverage_radius_m=2000.0,
        max_capacity=device_count + 100,
    )

    target_stations = [
        BaseStation(
            id=f"BS-{index:03d}",
            x=float(index * 300),
            y=500.0,
            coverage_radius_m=1000.0,
            max_capacity=80,
        )
        for index in range(1, 10)
    ]

    network.add_base_station(source_station)

    for station in target_stations:
        network.add_base_station(station)

    parameters = HandoverParameters(
        rsrp_threshold_dbm=-75.0,
        hysteresis_db=3.0,
        time_to_trigger_ms=100,
        minimum_signal_difference_db=3.0,
    )

    handover_engine = HandoverEngine(
        parameters=parameters,
        signal_weight=0.7,
        capacity_weight=0.3,
    )

    devices = []

    for index in range(device_count):
        device = MobileDevice(
            id=f"UE-{index:03d}",
            x=float(index % 50) * 5.0,
            y=float(index // 50) * 5.0,
            speed_mps=10.0,
            direction_deg=0.0,
        )

        network.add_device(device)
        network.connect_device(device.id, source_station.id)
        devices.append(device)

    candidate_rsrp_values = {
        station.id: -65.0
        for station in target_stations
    }

    successful_handovers = 0
    failed_handovers = 0

    start_time = time.perf_counter()

    for device in devices:
        for _ in range(2):
            result = handover_engine.process(
                network_engine=network,
                device=device,
                source_station=source_station,
                candidate_stations=target_stations,
                source_rsrp_dbm=-85.0,
                candidate_rsrp_values=candidate_rsrp_values,
                time_step_ms=50,
            )

            if result is not None:
                if result.status == HandoverStatus.SUCCESS:
                    successful_handovers += 1
                elif result.status == HandoverStatus.FAILED:
                    failed_handovers += 1

    elapsed_time = time.perf_counter() - start_time

    target_loads = [
        station.active_users
        for station in target_stations
    ]

    total_target_users = sum(target_loads)
    minimum_load = min(target_loads)
    maximum_load = max(target_loads)
    average_load = statistics.mean(target_loads)
    load_std_dev = statistics.pstdev(target_loads)

    connected_to_targets = sum(
        device.connected_station_id != source_station.id
        for device in devices
    )

    assert successful_handovers == device_count
    assert failed_handovers == 0
    assert connected_to_targets == device_count
    assert total_target_users == device_count

    assert all(
        station.active_users <= station.max_capacity
        for station in target_stations
    )

    assert source_station.active_users == 0

    print("\n" + "=" * 65)
    print("MULTI-STATION LOAD-AWARE STRESS TEST")
    print("=" * 65)
    print(f"Device count          : {device_count}")
    print(f"Base station count    : 10")
    print(f"Successful handovers  : {successful_handovers}")
    print(f"Failed handovers      : {failed_handovers}")
    print(f"Connected to targets  : {connected_to_targets}")
    print(f"Total target users    : {total_target_users}")
    print(f"Minimum station load  : {minimum_load}")
    print(f"Maximum station load  : {maximum_load}")
    print(f"Average station load  : {average_load:.2f}")
    print(f"Load standard dev.    : {load_std_dev:.2f}")
    print(f"Elapsed time          : {elapsed_time:.4f} seconds")
    print("\nTARGET STATION DISTRIBUTION")

    for station in target_stations:
        utilization = (
            station.active_users / station.max_capacity
        ) * 100

        print(
            f"{station.id}: "
            f"{station.active_users:3d}/"
            f"{station.max_capacity} "
            f"({utilization:.1f}%)"
        )

    print("=" * 65)
