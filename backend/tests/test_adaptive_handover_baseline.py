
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

STRATEGIES = {
    "signal_focused": {
        "signal_weight": 0.9,
        "capacity_weight": 0.1,
    },
    "balanced": {
        "signal_weight": 0.7,
        "capacity_weight": 0.3,
    },
    "capacity_focused": {
        "signal_weight": 0.3,
        "capacity_weight": 0.7,
    },
}


def generate_device_signal_map(
    preferred_station,
    rng,
):
    signals = {}

    for station_index, station_id in enumerate(STATION_IDS):

        distance = abs(
            station_index - preferred_station
        )

        base_rsrp = (
            -68.0 - 4.0 * distance
        )

        variation = rng.uniform(-1.5, 1.5)

        signals[station_id] = (
            base_rsrp + variation
        )

    return signals


def run_experiment(
    signal_weight,
    capacity_weight,
    seed,
):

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

    for group_name, config in DEVICE_GROUPS.items():

        for _ in range(config["count"]):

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
                    config["preferred_station"],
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

    group_losses = {
        group_name: []
        for group_name in DEVICE_GROUPS
    }

    assigned_rsrp_values = []

    device_losses = []

    for device in devices:

        station_id = device.connected_station_id

        assert station_id in STATION_IDS

        signals = device_signal_maps[device.id]

        assigned_rsrp = signals[station_id]

        best_possible_rsrp = max(
            signals.values()
        )

        signal_loss = (
            best_possible_rsrp - assigned_rsrp
        )

        group_name = device_groups[device.id]

        group_losses[group_name].append(
            signal_loss
        )

        assigned_rsrp_values.append(
            assigned_rsrp
        )

        device_losses.append(
            signal_loss
        )

    assert successful_handovers == DEVICE_COUNT
    assert failed_handovers == 0

    for station in target_stations:
        assert station.active_users <= station.max_capacity

    group_mean_losses = {
        group_name: statistics.mean(losses)
        for group_name, losses in group_losses.items()
    }

    worst_group = max(
        group_mean_losses,
        key=group_mean_losses.get,
    )

    return {
        "seed": seed,
        "successful": successful_handovers,
        "failed": failed_handovers,
        "group_mean_losses": group_mean_losses,
        "worst_group": worst_group,
        "worst_group_loss": group_mean_losses[worst_group],
        "overall_mean_loss": statistics.mean(device_losses),
        "p99_device_loss": sorted(device_losses)[
            int(0.99 * (len(device_losses) - 1))
        ],
        "max_device_loss": max(device_losses),
        "mean_assigned_rsrp": statistics.mean(
            assigned_rsrp_values
        ),
    }


def print_strategy_report(
    strategy_name,
    config,
    results,
):

    print("\n" + "=" * 90)

    print(f"STRATEGY: {strategy_name}")

    print(
        f"SIGNAL WEIGHT: {config['signal_weight']:.1f} | "
        f"CAPACITY WEIGHT: {config['capacity_weight']:.1f}"
    )

    print("=" * 90)

    for group_name in DEVICE_GROUPS:

        values = [
            result["group_mean_losses"][group_name]
            for result in results
        ]

        print(
            f"{group_name:20s} | "
            f"Mean Loss: {statistics.mean(values):8.3f} dB | "
            f"Seed Std: {statistics.pstdev(values):7.3f}"
        )

    overall_losses = [
        result["overall_mean_loss"]
        for result in results
    ]

    worst_group_losses = [
        result["worst_group_loss"]
        for result in results
    ]

    p99_losses = [
        result["p99_device_loss"]
        for result in results
    ]

    max_losses = [
        result["max_device_loss"]
        for result in results
    ]

    rsrp_values = [
        result["mean_assigned_rsrp"]
        for result in results
    ]

    print("-" * 90)

    print(
        f"Overall Mean Signal Loss : "
        f"{statistics.mean(overall_losses):.3f} dB"
    )

    print(
        f"Worst Group Mean Loss    : "
        f"{statistics.mean(worst_group_losses):.3f} dB"
    )

    print(
        f"Mean P99 Device Loss     : "
        f"{statistics.mean(p99_losses):.3f} dB"
    )

    print(
        f"Mean Maximum Device Loss : "
        f"{statistics.mean(max_losses):.3f} dB"
    )

    print(
        f"Mean Assigned RSRP       : "
        f"{statistics.mean(rsrp_values):.3f} dBm"
    )


@pytest.mark.parametrize(
    "strategy_name",
    list(STRATEGIES.keys()),
)
def test_adaptive_handover_baseline(strategy_name):

    config = STRATEGIES[strategy_name]

    results = []

    for seed in RANDOM_SEEDS:

        result = run_experiment(
            signal_weight=config["signal_weight"],
            capacity_weight=config["capacity_weight"],
            seed=seed,
        )

        results.append(result)

        print(
            f"\nSeed {seed}: "
            f"Successful={result['successful']}, "
            f"Failed={result['failed']}"
        )

    print_strategy_report(
        strategy_name,
        config,
        results,
    )

    assert len(results) == len(RANDOM_SEEDS)

    assert all(
        result["successful"] == DEVICE_COUNT
        for result in results
    )

    assert all(
        result["failed"] == 0
        for result in results
    )
