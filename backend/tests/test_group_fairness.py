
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


def calculate_jain_index(values):

    if not values:
        raise ValueError("Jain indeksi için veri bulunamadı.")

    if any(value < 0 for value in values):
        raise ValueError("Jain indeksi negatif değer kabul etmez.")

    total = sum(values)
    squared_total = sum(value ** 2 for value in values)

    if squared_total == 0:
        return 0.0

    return (
        total ** 2
        / (len(values) * squared_total)
    )


def calculate_percentile(values, percentile):

    if not values:
        raise ValueError("Percentile listesi boş olamaz.")

    sorted_values = sorted(values)

    index = max(
        0,
        math.ceil(percentile * len(sorted_values)) - 1,
    )

    return sorted_values[index]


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

    group_metrics = {
        group_name: {
            "signal_losses": [],
            "quality_ratios": [],
        }
        for group_name in DEVICE_GROUPS
    }

    for device in devices:

        station_id = device.connected_station_id

        if station_id not in STATION_IDS:
            continue

        signals = device_signal_maps[device.id]

        assigned_rsrp = signals[station_id]
        best_possible_rsrp = max(signals.values())

        signal_loss = (
            best_possible_rsrp - assigned_rsrp
        )

        # dB farkını doğrusal güç oranına dönüştür.
        # 1.0 = en güçlü adayla aynı sinyal kalitesi.
        # 0.5 = en güçlü adayın yarısı kadar güç.
        quality_ratio = 10 ** (
            -signal_loss / 10.0
        )

        group_name = device_groups[device.id]

        group_metrics[group_name][
            "signal_losses"
        ].append(signal_loss)

        group_metrics[group_name][
            "quality_ratios"
        ].append(quality_ratio)

    assert successful_handovers == DEVICE_COUNT
    assert failed_handovers == 0

    for station in target_stations:
        assert station.active_users <= station.max_capacity

    for group_name, metrics in group_metrics.items():

        expected_count = DEVICE_GROUPS[group_name]["count"]

        assert len(metrics["signal_losses"]) == expected_count
        assert len(metrics["quality_ratios"]) == expected_count

    return {
        "seed": seed,
        "successful_handovers": successful_handovers,
        "failed_handovers": failed_handovers,
        "group_metrics": group_metrics,
    }


def calculate_fairness_metrics(results):

    group_mean_losses = {}
    group_mean_quality = {}

    all_signal_losses = []

    for group_name in DEVICE_GROUPS:

        losses = []
        quality_ratios = []

        for result in results:

            metrics = result["group_metrics"][group_name]

            losses.extend(metrics["signal_losses"])
            quality_ratios.extend(metrics["quality_ratios"])

        group_mean_losses[group_name] = statistics.mean(
            losses
        )

        group_mean_quality[group_name] = statistics.mean(
            quality_ratios
        )

        all_signal_losses.extend(losses)

    fairness_index = calculate_jain_index(
        list(group_mean_quality.values())
    )

    worst_group = max(
        group_mean_losses,
        key=group_mean_losses.get,
    )

    return {
        "group_mean_losses": group_mean_losses,
        "group_mean_quality": group_mean_quality,
        "jain_fairness_index": fairness_index,
        "worst_group": worst_group,
        "worst_group_loss": group_mean_losses[worst_group],
        "worst_device_loss": max(all_signal_losses),
        "p99_device_loss": calculate_percentile(
            all_signal_losses,
            0.99,
        ),
    }


def print_fairness_report(results):

    metrics = calculate_fairness_metrics(results)

    print("\n--- GROUP FAIRNESS REPORT ---")

    print(
        f"{'Group':<22}"
        f"{'Mean Loss (dB)':>18}"
        f"{'Mean Quality':>18}"
    )

    print("-" * 60)

    for group_name in DEVICE_GROUPS:

        mean_loss = metrics["group_mean_losses"][
            group_name
        ]

        mean_quality = metrics["group_mean_quality"][
            group_name
        ]

        print(
            f"{group_name:<22}"
            f"{mean_loss:>18.3f}"
            f"{mean_quality:>18.4f}"
        )

    print("-" * 60)

    print(
        f"Jain Fairness Index       : "
        f"{metrics['jain_fairness_index']:.5f}"
    )

    print(
        f"Worst Performing Group    : "
        f"{metrics['worst_group']}"
    )

    print(
        f"Worst Group Mean Loss     : "
        f"{metrics['worst_group_loss']:.3f} dB"
    )

    print(
        f"99th Percentile Device Loss: "
        f"{metrics['p99_device_loss']:.3f} dB"
    )

    print(
        f"Worst Device Signal Loss  : "
        f"{metrics['worst_device_loss']:.3f} dB"
    )


@pytest.mark.parametrize(
    "signal_weight",
    [i / 10 for i in range(11)],
)
def test_group_fairness(signal_weight):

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

    print("\n" + "=" * 85)

    print(
        f"SIGNAL WEIGHT: {signal_weight:.1f} | "
        f"CAPACITY WEIGHT: {capacity_weight:.1f}"
    )

    print("=" * 85)

    print(
        f"Experiments: {len(results)} | "
        f"Successful handovers: "
        f"{sum(r['successful_handovers'] for r in results)} | "
        f"Failed handovers: "
        f"{sum(r['failed_handovers'] for r in results)}"
    )

    print_fairness_report(results)

    metrics = calculate_fairness_metrics(results)

    assert len(results) == len(RANDOM_SEEDS)

    assert all(
        result["successful_handovers"] == DEVICE_COUNT
        for result in results
    )

    assert all(
        result["failed_handovers"] == 0
        for result in results
    )

    assert 0.0 <= metrics["jain_fairness_index"] <= 1.0

    assert metrics["worst_group_loss"] >= 0
    assert metrics["worst_device_loss"] >= 0
