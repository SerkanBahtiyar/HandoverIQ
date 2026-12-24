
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
def test_heterogeneous_network_stress(device_count):
    network = NetworkEngine()

    source_station = BaseStation(
        id="BS-000",
        x=0.0,
        y=0.0,
        coverage_radius_m=2000.0,
        max_capacity=device_count + 100,
    )

    # Farklı kapasite ve sinyal kalitesine sahip istasyonlar.
    station_capacities = [
        40, 50, 60, 70, 80, 90, 100, 110, 120
    ]

    station_signals = [
        -65.0, -67.0, -69.0, -71.0, -73.0,
        -75.0, -77.0, -79.0, -81.0
    ]

    target_stations = []

    network.add_base_station(source_station)

    for index, capacity in enumerate(station_capacities):
        station = BaseStation(
            id=f"BS-{index + 1:03d}",
            x=float((index + 1) * 300),
            y=500.0,
            coverage_radius_m=1000.0,
            max_capacity=capacity,
        )

        network.add_base_station(station)
        target_stations.append(station)

    parameters = HandoverParameters(
        rsrp_threshold_dbm=-100.0,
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
        station.id: signal
        for station, signal in zip(
            target_stations,
            station_signals,
        )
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
                source_rsrp_dbm=-110.0,
                candidate_rsrp_values=candidate_rsrp_values,
                time_step_ms=50,
            )

            if result is not None:
                if result.status == HandoverStatus.SUCCESS:
                    successful_handovers += 1
                elif result.status == HandoverStatus.FAILED:
                    failed_handovers += 1

    elapsed_time = time.perf_counter() - start_time

    station_loads = [
        station.active_users
        for station in target_stations
    ]

    utilizations = [
        station.active_users / station.max_capacity
        for station in target_stations
    ]

    total_target_users = sum(station_loads)

    average_utilization = statistics.mean(utilizations)
    utilization_std_dev = statistics.pstdev(utilizations)

    assert successful_handovers == device_count
    assert failed_handovers == 0
    assert total_target_users == device_count
    assert source_station.active_users == 0

    assert all(
        station.active_users <= station.max_capacity
        for station in target_stations
    )

    print("\n" + "=" * 70)
    print("HETEROGENEOUS NETWORK STRESS TEST")
    print("=" * 70)
    print(f"Device count             : {device_count}")
    print(f"Base station count       : 10")
    print(f"Successful handovers     : {successful_handovers}")
    print(f"Failed handovers         : {failed_handovers}")
    print(f"Total target users       : {total_target_users}")
    print(f"Average utilization      : {average_utilization:.4f}")
    print(f"Utilization std. dev.    : {utilization_std_dev:.4f}")
    print(f"Elapsed time             : {elapsed_time:.4f} seconds")

    print("\nHETEROGENEOUS STATION DISTRIBUTION")

    for station, signal in zip(
        target_stations,
        station_signals,
    ):
        utilization = (
            station.active_users / station.max_capacity
        ) * 100

        print(
            f"{station.id}: "
            f"{station.active_users:3d}/"
            f"{station.max_capacity:3d} "
            f"({utilization:5.1f}%) "
            f"| RSRP: {signal:6.1f} dBm"
        )

    print("=" * 70)
