
import math
import random
import statistics

import pytest

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters
from app.engines.network.network_engine import NetworkEngine
from app.engines.handover.handover_engine import HandoverEngine


DEVICE_COUNT = 500
RANDOM_SEEDS = [11, 22, 33, 44, 55]

TARGET_CAPACITIES = [
    40, 50, 60, 70, 80, 90, 100, 110, 120
]

TARGET_SIGNALS = {
    "BS-001": -65.0,
    "BS-002": -67.0,
    "BS-003": -69.0,
    "BS-004": -71.0,
    "BS-005": -73.0,
    "BS-006": -75.0,
    "BS-007": -77.0,
    "BS-008": -79.0,
    "BS-009": -81.0,
}


def run_experiment(signal_weight, seed):
    capacity_weight = round(1.0 - signal_weight, 10)

    network = NetworkEngine()

    source_station = BaseStation(
        id="SOURCE",
        x=0,
        y=0,
        max_capacity=600,
    )

    target_stations = [
        BaseStation(
            id=f"BS-{i + 1:03d}",
            x=(i + 1) * 500,
            y=0,
            max_capacity=TARGET_CAPACITIES[i],
        )
        for i in range(9)
    ]

    network.add_base_station(source_station)

    for station in target_stations:
        network.add_base_station(station)

    devices = []

    for i in range(DEVICE_COUNT):
        device = MobileDevice(
            id=f"UE-{i:03d}",
            x=0,
            y=0,
        )

        network.add_device(device)
        network.connect_device(device.id, source_station.id)

        devices.append(device)

    # Her deneyde farklı ama tekrarlanabilir cihaz sırası.
    rng = random.Random(seed)
    rng.shuffle(devices)

    parameters = HandoverParameters(
        rsrp_threshold_dbm=-100.0,
        hysteresis_db=3.0,
        time_to_trigger_ms=100,
        minimum_signal_difference_db=3.0,
    )

    engine = HandoverEngine(
        parameters=parameters,
        signal_weight=signal_weight,
        capacity_weight=capacity_weight,
    )

    successful_handovers = 0
    failed_handovers = 0

    for device in devices:

        # İlk 50 ms: TTT süresini başlat.
        engine.process(
            network,
            device,
            source_station,
            target_stations,
            -110.0,
            TARGET_SIGNALS,
            50.0,
        )

        # İkinci 50 ms: TTT tamamlandığında handover.
        decision = engine.process(
            network,
            device,
            source_station,
            target_stations,
            -110.0,
            TARGET_SIGNALS,
            50.0,
        )

        if decision is not None:
            if decision.status.value == "success":
                successful_handovers += 1
            elif decision.status.value == "failed":
                failed_handovers += 1

    # İstasyon kullanıcı dağılımı.
    station_loads = [
        station.active_users
        for station in target_stations
    ]

    # İstasyon kullanım oranları.
    utilization_ratios = [
        station.active_users / station.max_capacity
        for station in target_stations
    ]

    utilization_std = statistics.pstdev(
        utilization_ratios
    )

    # Cihazların bağlandığı istasyonların sinyal değerleri.
    assigned_signals = []

    for device in devices:
        station_id = device.connected_station_id

        if station_id in TARGET_SIGNALS:
            assigned_signals.append(
                TARGET_SIGNALS[station_id]
            )

    assert successful_handovers == DEVICE_COUNT
    assert failed_handovers == 0
    assert len(assigned_signals) == DEVICE_COUNT

    for station in target_stations:
        assert station.active_users <= station.max_capacity

    # Fiziksel ortalama güç: dBm -> mW -> ortalama -> dBm.
    average_power_mw = sum(
        10 ** (rsrp / 10.0)
        for rsrp in assigned_signals
    ) / len(assigned_signals)

    average_rsrp_dbm = 10.0 * math.log10(
        average_power_mw
    )

    return {
        "seed": seed,
        "average_rsrp_dbm": average_rsrp_dbm,
        "utilization_std": utilization_std,
        "station_loads": station_loads,
        "successful_handovers": successful_handovers,
        "failed_handovers": failed_handovers,
    }


@pytest.mark.parametrize(
    "signal_weight",
    [i / 10 for i in range(11)]
)
def test_handover_weight_order_sensitivity(signal_weight):

    capacity_weight = round(1.0 - signal_weight, 10)

    results = []

    for seed in RANDOM_SEEDS:
        result = run_experiment(
            signal_weight=signal_weight,
            seed=seed,
        )

        results.append(result)

        print(
            f"\nSeed {seed}: "
            f"RSRP={result['average_rsrp_dbm']:.3f} dBm, "
            f"Utilization std={result['utilization_std']:.4f}, "
            f"Loads={result['station_loads']}"
        )

    # Her ağırlık kombinasyonu için istatistikler.
    rsrp_values = [
        result["average_rsrp_dbm"]
        for result in results
    ]

    utilization_values = [
        result["utilization_std"]
        for result in results
    ]

    mean_rsrp = statistics.mean(rsrp_values)
    min_rsrp = min(rsrp_values)
    max_rsrp = max(rsrp_values)

    mean_utilization_std = statistics.mean(
        utilization_values
    )

    min_utilization_std = min(utilization_values)
    max_utilization_std = max(utilization_values)

    rsrp_std = statistics.pstdev(rsrp_values)
    utilization_order_std = statistics.pstdev(
        utilization_values
    )

    print("\n" + "=" * 75)

    print(
        f"SIGNAL WEIGHT: {signal_weight:.1f} | "
        f"CAPACITY WEIGHT: {capacity_weight:.1f}"
    )

    print("=" * 75)

    print(f"Number of experiments       : {len(results)}")
    print(f"Total successful handovers  : {sum(r['successful_handovers'] for r in results)}")
    print(f"Total failed handovers      : {sum(r['failed_handovers'] for r in results)}")

    print("\n--- AVERAGE RSRP ---")

    print(f"Mean                        : {mean_rsrp:.3f} dBm")
    print(f"Minimum                     : {min_rsrp:.3f} dBm")
    print(f"Maximum                     : {max_rsrp:.3f} dBm")
    print(f"Order sensitivity (std dev) : {rsrp_std:.5f} dB")

    print("\n--- UTILIZATION BALANCE ---")

    print(f"Mean std deviation          : {mean_utilization_std:.4f}")
    print(f"Minimum std deviation       : {min_utilization_std:.4f}")
    print(f"Maximum std deviation       : {max_utilization_std:.4f}")
    print(f"Order sensitivity (std dev) : {utilization_order_std:.5f}")

    print("=" * 75)

    assert len(results) == len(RANDOM_SEEDS)
    assert all(
        result["successful_handovers"] == DEVICE_COUNT
        for result in results
    )
    assert all(
        result["failed_handovers"] == 0
        for result in results
    )
