
import math
import random
import statistics

import pytest

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters
from app.engines.network.network_engine import NetworkEngine
from app.engines.handover.handover_engine import HandoverEngine


DEVICE_GROUPS = {
    "high_signal_need": {
        "count": 150,
        "preferred_station": 0,
    },
    "normal": {
        "count": 200,
        "preferred_station": 4,
    },
    "limited_signal": {
        "count": 150,
        "preferred_station": 8,
    },
}

TARGET_CAPACITIES = [
    40, 50, 60, 70, 80, 90, 100, 110, 120
]

STATION_IDS = [
    f"BS-{i + 1:03d}"
    for i in range(9)
]

DEVICE_COUNT = sum(
    group["count"]
    for group in DEVICE_GROUPS.values()
)

RANDOM_SEEDS = [11, 22, 33, 44, 55]


def generate_device_signal_map(
    device_index,
    preferred_station,
    rng,
):
    """
    Her cihaz için istasyonlara özel RSRP değerleri üretir.

    Tercih edilen istasyonun sinyali daha güçlüdür.
    Uzak istasyonlara doğru sinyal kademeli olarak zayıflar.
    """

    signals = {}

    for station_index, station_id in enumerate(STATION_IDS):

        distance_from_preference = abs(
            station_index - preferred_station
        )

        base_rsrp = (
            -68.0
            - 4.0 * distance_from_preference
        )

        # Cihazlar arasında küçük sinyal farklılıkları.
        variation = rng.uniform(-1.5, 1.5)

        signals[station_id] = (
            base_rsrp + variation
        )

    return signals


def run_experiment(signal_weight, seed):

    capacity_weight = round(
        1.0 - signal_weight,
        10,
    )

    rng = random.Random(seed)

    network = NetworkEngine()

    source_station = BaseStation(
        id="SOURCE",
        x=0,
        y=0,
        max_capacity=600,
    )

    target_stations = [
        BaseStation(
            id=STATION_IDS[i],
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
    device_signal_maps = {}
    device_groups = {}

    device_index = 0

    # Üç farklı cihaz grubu oluştur.
    for group_name, group_config in DEVICE_GROUPS.items():

        preferred_station = group_config[
            "preferred_station"
        ]

        for _ in range(group_config["count"]):

            device_id = f"UE-{device_index:03d}"

            device = MobileDevice(
                id=device_id,
                x=0,
                y=0,
            )

            network.add_device(device)
            network.connect_device(
                device.id,
                source_station.id,
            )

            device_signal_maps[device.id] = (
                generate_device_signal_map(
                    device_index,
                    preferred_station,
                    rng,
                )
            )

            device_groups[device.id] = group_name

            devices.append(device)

            device_index += 1

    # Cihazların işlenme sırasını değiştir.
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

        candidate_signals = device_signal_maps[
            device.id
        ]

        # İlk 50 ms.
        engine.process(
            network,
            device,
            source_station,
            target_stations,
            -110.0,
            candidate_signals,
            50.0,
        )

        # İkinci 50 ms.
        decision = engine.process(
            network,
            device,
            source_station,
            target_stations,
            -110.0,
            candidate_signals,
            50.0,
        )

        if decision is not None:

            if decision.status.value == "success":
                successful_handovers += 1

            elif decision.status.value == "failed":
                failed_handovers += 1

    # Her cihazın bağlandığı istasyonun RSRP değerini bul.
    assigned_signals = []
    group_signals = {
        group_name: []
        for group_name in DEVICE_GROUPS
    }

    group_station_loads = {
        group_name: {}
        for group_name in DEVICE_GROUPS
    }

    for device in devices:

        station_id = device.connected_station_id

        if station_id not in STATION_IDS:
            continue

        rsrp = device_signal_maps[
            device.id
        ][station_id]

        assigned_signals.append(rsrp)

        group_name = device_groups[device.id]

        group_signals[group_name].append(rsrp)

        group_station_loads[group_name][station_id] = (
            group_station_loads[group_name].get(
                station_id,
                0,
            ) + 1
        )

    assert successful_handovers == DEVICE_COUNT
    assert failed_handovers == 0
    assert len(assigned_signals) == DEVICE_COUNT

    for station in target_stations:
        assert station.active_users <= station.max_capacity

    # Fiziksel ortalama sinyal gücü.
    average_power_mw = sum(
        10 ** (rsrp / 10.0)
        for rsrp in assigned_signals
    ) / len(assigned_signals)

    average_rsrp_dbm = (
        10.0 * math.log10(average_power_mw)
    )

    group_average_rsrp = {}

    for group_name, signals in group_signals.items():

        group_power_mw = sum(
            10 ** (rsrp / 10.0)
            for rsrp in signals
        ) / len(signals)

        group_average_rsrp[group_name] = (
            10.0 * math.log10(group_power_mw)
        )

    # İstasyon kullanım oranları.
    utilization_ratios = [
        station.active_users / station.max_capacity
        for station in target_stations
    ]

    utilization_std = statistics.pstdev(
        utilization_ratios
    )

    station_loads = [
        station.active_users
        for station in target_stations
    ]

    return {
        "seed": seed,
        "average_rsrp_dbm": average_rsrp_dbm,
        "group_average_rsrp": group_average_rsrp,
        "utilization_std": utilization_std,
        "station_loads": station_loads,
        "successful_handovers": successful_handovers,
        "failed_handovers": failed_handovers,
        "group_station_loads": group_station_loads,
    }


@pytest.mark.parametrize(
    "signal_weight",
    [i / 10 for i in range(11)],
)
def test_heterogeneous_device_signal(signal_weight):

    capacity_weight = round(
        1.0 - signal_weight,
        10,
    )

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

        for group_name, rsrp in (
            result["group_average_rsrp"].items()
        ):
            print(
                f"  {group_name}: "
                f"{rsrp:.3f} dBm"
            )

    # Genel istatistikler.
    rsrp_values = [
        result["average_rsrp_dbm"]
        for result in results
    ]

    utilization_values = [
        result["utilization_std"]
        for result in results
    ]

    mean_rsrp = statistics.mean(rsrp_values)

    mean_utilization_std = statistics.mean(
        utilization_values
    )

    rsrp_order_std = statistics.pstdev(
        rsrp_values
    )

    utilization_order_std = statistics.pstdev(
        utilization_values
    )

    # Grup bazında ortalama RSRP.
    group_names = list(DEVICE_GROUPS.keys())

    group_means = {}

    for group_name in group_names:

        group_means[group_name] = statistics.mean(
            result["group_average_rsrp"][group_name]
            for result in results
        )

    print("\n" + "=" * 75)

    print(
        f"SIGNAL WEIGHT: {signal_weight:.1f} | "
        f"CAPACITY WEIGHT: {capacity_weight:.1f}"
    )

    print("=" * 75)

    print(f"Experiments                 : {len(results)}")

    print(
        "Successful handovers       : "
        f"{sum(r['successful_handovers'] for r in results)}"
    )

    print(
        "Failed handovers           : "
        f"{sum(r['failed_handovers'] for r in results)}"
    )

    print("\n--- OVERALL PERFORMANCE ---")

    print(f"Mean RSRP                   : {mean_rsrp:.3f} dBm")
    print(
        f"Mean utilization std        : "
        f"{mean_utilization_std:.4f}"
    )

    print("\n--- GROUP RSRP ---")

    for group_name, rsrp in group_means.items():
        print(
            f"{group_name:20s}: {rsrp:.3f} dBm"
        )

    print("\n--- ORDER SENSITIVITY ---")

    print(f"RSRP order std              : {rsrp_order_std:.5f} dB")

    print(
        f"Utilization order std       : "
        f"{utilization_order_std:.5f}"
    )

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
