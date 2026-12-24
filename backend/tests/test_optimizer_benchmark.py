
from time import perf_counter

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.engines.network.multi_user_optimizer import MultiUserOptimizer


def create_scenario(device_count: int, station_count: int = 5):
    stations = [
        BaseStation(
            id=f"BS-{i:03}",
            x=i * 100,
            y=0,
            max_capacity=device_count,
            active_users=0
        )
        for i in range(station_count)
    ]

    devices = [
        MobileDevice(
            id=f"UE-{i:03}",
            x=i * 10,
            y=0,
            connected_station_id="BS-000"
        )
        for i in range(device_count)
    ]

    stations[0].active_users = device_count

    signals = {}

    for device_index, device in enumerate(devices):
        signals[device.id] = {}

        for station_index, station in enumerate(stations):
            signals[device.id][station.id] = (
                -70.0 - abs(device_index - station_index) * 5
            )

    return stations, devices, signals


def run_benchmark(device_count: int):
    stations, devices, signals = create_scenario(device_count)

    optimizer = MultiUserOptimizer(max_devices=10)

    start_time = perf_counter()

    result = optimizer.optimize(
        devices,
        stations,
        signals
    )

    elapsed_ms = (perf_counter() - start_time) * 1000

    return {
        "device_count": device_count,
        "elapsed_ms": round(elapsed_ms, 3),
        "evaluated_combinations": (
            result["optimization"]["evaluated_combinations"]
        ),
        "valid_combinations": (
            result["optimization"]["valid_combinations"]
        )
    }


def test_optimizer_benchmark():
    for device_count in [3, 5, 7]:
        result = run_benchmark(device_count)

        print(
            f"\nDevices: {result['device_count']} | "
            f"Time: {result['elapsed_ms']} ms | "
            f"Evaluated: {result['evaluated_combinations']} | "
            f"Valid: {result['valid_combinations']}",
            flush=True
        )

        assert result["evaluated_combinations"] == 5 ** device_count
