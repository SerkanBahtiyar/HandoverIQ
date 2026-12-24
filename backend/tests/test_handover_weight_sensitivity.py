
import statistics

import pytest

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters, HandoverStatus
from app.engines.network.network_engine import NetworkEngine
from app.engines.handover.handover_engine import HandoverEngine


@pytest.mark.parametrize(
    "signal_weight,capacity_weight,profile",
    [
        (0.9, 0.1, "SIGNAL PRIORITY"),
        (0.7, 0.3, "BALANCED"),
        (0.3, 0.7, "CAPACITY PRIORITY"),
    ],
)
def test_handover_weight_sensitivity(
    signal_weight,
    capacity_weight,
    profile,
):
    device_count = 500
    network = NetworkEngine()

    source = BaseStation(
        id="BS-000",
        x=0.0,
        y=0.0,
        coverage_radius_m=2000.0,
        max_capacity=600,
    )

    capacities = [40, 50, 60, 70, 80, 90, 100, 110, 120]
    signals = [-65, -67, -69, -71, -73, -75, -77, -79, -81]

    targets = []

    network.add_base_station(source)

    for index, capacity in enumerate(capacities):
        station = BaseStation(
            id=f"BS-{index + 1:03d}",
            x=float((index + 1) * 300),
            y=500.0,
            coverage_radius_m=1000.0,
            max_capacity=capacity,
        )
        network.add_base_station(station)
        targets.append(station)

    engine = HandoverEngine(
        parameters=HandoverParameters(
            rsrp_threshold_dbm=-100.0,
            hysteresis_db=3.0,
            time_to_trigger_ms=100,
            minimum_signal_difference_db=3.0,
        ),
        signal_weight=signal_weight,
        capacity_weight=capacity_weight,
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
        network.connect_device(device.id, source.id)
        devices.append(device)

    rsrp_values = {
        station.id: signal
        for station, signal in zip(targets, signals)
    }

    successful = 0
    failed = 0

    for device in devices:
        for _ in range(2):
            result = engine.process(
                network_engine=network,
                device=device,
                source_station=source,
                candidate_stations=targets,
                source_rsrp_dbm=-110.0,
                candidate_rsrp_values=rsrp_values,
                time_step_ms=50,
            )

            if result is not None:
                if result.status == HandoverStatus.SUCCESS:
                    successful += 1
                elif result.status == HandoverStatus.FAILED:
                    failed += 1

    loads = [station.active_users for station in targets]

    utilizations = [
        station.active_users / station.max_capacity
        for station in targets
    ]

    weighted_average_signal = (
        sum(
            station.active_users * signal
            for station, signal in zip(targets, signals)
        ) / device_count
    )

    utilization_std = statistics.pstdev(utilizations)

    assert successful == device_count
    assert failed == 0
    assert sum(loads) == device_count
    assert all(
        station.active_users <= station.max_capacity
        for station in targets
    )

    print("\n" + "=" * 65)
    print(f"WEIGHT SENSITIVITY: {profile}")
    print("=" * 65)
    print(f"Signal weight          : {signal_weight}")
    print(f"Capacity weight        : {capacity_weight}")
    print(f"Successful handovers   : {successful}")
    print(f"Failed handovers       : {failed}")
    print(f"Average RSRP           : {weighted_average_signal:.2f} dBm")
    print(f"Utilization std. dev.  : {utilization_std:.4f}")

    print("\nSTATION DISTRIBUTION")

    for station, signal in zip(targets, signals):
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

    print("=" * 65)
