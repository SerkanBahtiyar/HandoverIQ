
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
    signals = {}

    for station_index, station_id in enumerate(STATION_IDS):

        distance_from_preference = abs(
            station_index - preferred_station
        )

        base_rsrp = (
            -68.0
            - 4.0 * distance_from_preference
        )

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

        engine.process(
            network,
            device,
            source_station,
            target_stations,
            -110.0,
            candidate_signals,
            50.0,
        )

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

    # Grup × istasyon dağılımını hesapla.
    group_station_loads = {
        group_name: {
            station_id: 0
            for station_id in STATION_IDS
        }
        for group_name in DEVICE_GROUPS
    }

    for device in devices:

        station_id = device.connected_station_id

        if station_id not in STATION_IDS:
            continue

        group_name = device_groups[device.id]

        group_station_loads[group_name][station_id] += 1

    assert successful_handovers == DEVICE_COUNT
    assert failed_handovers == 0

    for group_name, station_counts in group_station_loads.items():

        assert sum(station_counts.values()) == (
            DEVICE_GROUPS[group_name]["count"]
        )

    for station in target_stations:
        assert station.active_users <= station.max_capacity

    return {
        "seed": seed,
        "successful_handovers": successful_handovers,
        "failed_handovers": failed_handovers,
        "group_station_loads": group_station_loads,
    }


def print_group_distribution(results):

    print("\n--- GROUP × STATION DISTRIBUTION ---")

    for group_name, group_config in DEVICE_GROUPS.items():

        group_size = group_config["count"]

        print("\n" + "-" * 110)
        print(
            f"GROUP: {group_name} | "
            f"DEVICE COUNT: {group_size}"
        )
        print("-" * 110)

        print(
            f"{'Station':10s}"
            f"{'Avg Count':>12s}"
            f"{'Group Share':>14s}"
            f"{'Min':>10s}"
            f"{'Max':>10s}"
            f"{'Order Std':>12s}"
        )

        for station_id in STATION_IDS:

            counts = [
                result["group_station_loads"][
                    group_name
                ][station_id]
                for result in results
            ]

            average_count = statistics.mean(counts)

            group_share = (
                average_count / group_size
            ) * 100.0

            min_count = min(counts)
            max_count = max(counts)

            order_std = statistics.pstdev(counts)

            print(
                f"{station_id:10s}"
                f"{average_count:12.2f}"
                f"{group_share:13.2f}%"
                f"{min_count:10d}"
                f"{max_count:10d}"
                f"{order_std:12.3f}"
            )

        print(
            f"{'TOTAL':10s}"
            f"{group_size:12d}"
            f"{100.0:13.2f}%"
        )


@pytest.mark.parametrize(
    "signal_weight",
    [i / 10 for i in range(11)],
)
def test_group_station_distribution(signal_weight):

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
            f"Successful={result['successful_handovers']}, "
            f"Failed={result['failed_handovers']}"
        )

    print("\n" + "=" * 110)

    print(
        f"SIGNAL WEIGHT: {signal_weight:.1f} | "
        f"CAPACITY WEIGHT: {capacity_weight:.1f}"
    )

    print("=" * 110)

    print(
        f"Experiments: {len(results)} | "
        f"Total successful handovers: "
        f"{sum(r['successful_handovers'] for r in results)} | "
        f"Total failed handovers: "
        f"{sum(r['failed_handovers'] for r in results)}"
    )

    print_group_distribution(results)

    assert len(results) == len(RANDOM_SEEDS)

    assert all(
        result["successful_handovers"] == DEVICE_COUNT
        for result in results
    )

    assert all(
        result["failed_handovers"] == 0
        for result in results
    )
