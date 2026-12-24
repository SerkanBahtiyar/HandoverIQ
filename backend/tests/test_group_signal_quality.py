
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


def calculate_power_average_rsrp(signals):

    if not signals:
        raise ValueError("RSRP listesi boş olamaz.")

    average_power_mw = sum(
        10 ** (rsrp / 10.0)
        for rsrp in signals
    ) / len(signals)

    return 10.0 * math.log10(average_power_mw)


def calculate_percentile(values, percentile):

    if not values:
        raise ValueError("Değer listesi boş olamaz.")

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

    # Grup bazında sinyal ölçümleri.
    group_metrics = {
        group_name: {
            "assigned_rsrp": [],
            "best_possible_rsrp": [],
            "signal_loss": [],
        }
        for group_name in DEVICE_GROUPS
    }

    for device in devices:

        station_id = device.connected_station_id

        if station_id not in STATION_IDS:
            continue

        signals = device_signal_maps[device.id]

        assigned_rsrp = signals[station_id]

        # Cihazın erişebildiği en güçlü istasyon.
        best_possible_rsrp = max(
            signals.values()
        )

        # Pozitif değer, en iyi istasyona kıyasla
        # kaybedilen sinyal miktarını gösterir.
        signal_loss = (
            best_possible_rsrp - assigned_rsrp
        )

        group_name = device_groups[device.id]

        group_metrics[group_name][
            "assigned_rsrp"
        ].append(assigned_rsrp)

        group_metrics[group_name][
            "best_possible_rsrp"
        ].append(best_possible_rsrp)

        group_metrics[group_name][
            "signal_loss"
        ].append(signal_loss)

    assert successful_handovers == DEVICE_COUNT
    assert failed_handovers == 0

    for station in target_stations:
        assert station.active_users <= station.max_capacity

    for group_name, metrics in group_metrics.items():

        expected_count = DEVICE_GROUPS[group_name]["count"]

        assert len(metrics["assigned_rsrp"]) == expected_count
        assert len(metrics["best_possible_rsrp"]) == expected_count
        assert len(metrics["signal_loss"]) == expected_count

        assert all(
            loss >= 0
            for loss in metrics["signal_loss"]
        )

    return {
        "seed": seed,
        "successful_handovers": successful_handovers,
        "failed_handovers": failed_handovers,
        "group_metrics": group_metrics,
    }


def print_group_quality(results):

    print("\n--- GROUP SIGNAL QUALITY ---")

    for group_name, group_config in DEVICE_GROUPS.items():

        assigned = []
        best_possible = []
        signal_losses = []

        for result in results:

            metrics = result["group_metrics"][group_name]

            assigned.extend(metrics["assigned_rsrp"])
            best_possible.extend(metrics["best_possible_rsrp"])
            signal_losses.extend(metrics["signal_loss"])

        mean_assigned = calculate_power_average_rsrp(
            assigned
        )

        median_assigned = statistics.median(
            assigned
        )

        worst_10_percent = calculate_percentile(
            assigned,
            0.10,
        )

        mean_best_possible = calculate_power_average_rsrp(
            best_possible
        )

        mean_signal_loss = statistics.mean(
            signal_losses
        )

        p90_signal_loss = calculate_percentile(
            signal_losses,
            0.90,
        )

        print("\n" + "-" * 85)

        print(
            f"GROUP: {group_name} | "
            f"DEVICES PER EXPERIMENT: {group_config['count']} | "
            f"TOTAL OBSERVATIONS: {len(assigned)}"
        )

        print("-" * 85)

        print(
            f"Mean assigned RSRP          : "
            f"{mean_assigned:.3f} dBm"
        )

        print(
            f"Median assigned RSRP        : "
            f"{median_assigned:.3f} dBm"
        )

        print(
            f"Worst 10% RSRP threshold    : "
            f"{worst_10_percent:.3f} dBm"
        )

        print(
            f"Mean best possible RSRP     : "
            f"{mean_best_possible:.3f} dBm"
        )

        print(
            f"Mean signal loss            : "
            f"{mean_signal_loss:.3f} dB"
        )

        print(
            f"90th percentile signal loss : "
            f"{p90_signal_loss:.3f} dB"
        )


@pytest.mark.parametrize(
    "signal_weight",
    [i / 10 for i in range(11)],
)
def test_group_signal_quality(signal_weight):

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

    print("\n" + "=" * 90)

    print(
        f"SIGNAL WEIGHT: {signal_weight:.1f} | "
        f"CAPACITY WEIGHT: {capacity_weight:.1f}"
    )

    print("=" * 90)

    print(
        f"Experiments: {len(results)} | "
        f"Successful handovers: "
        f"{sum(r['successful_handovers'] for r in results)} | "
        f"Failed handovers: "
        f"{sum(r['failed_handovers'] for r in results)}"
    )

    print_group_quality(results)

    assert len(results) == len(RANDOM_SEEDS)

    assert all(
        result["successful_handovers"] == DEVICE_COUNT
        for result in results
    )

    assert all(
        result["failed_handovers"] == 0
        for result in results
    )
