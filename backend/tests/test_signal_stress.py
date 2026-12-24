
import math
import time

import pytest

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.engines.mobility.mobility_engine import MobilityEngine
from app.engines.signal.signal_engine import SignalEngine


@pytest.mark.parametrize("device_count", [100, 200, 500])
def test_signal_engine_stress(device_count):
    mobility = MobilityEngine()
    signal = SignalEngine()

    simulation_steps = 100
    time_step_s = 1.0

    # 10 baz istasyonu oluştur.
    stations = [
        BaseStation(
            id=f"BS-{index:02d}",
            x=float((index % 5) * 500),
            y=float((index // 5) * 500),
            transmit_power_dbm=43.0,
        )
        for index in range(10)
    ]

    # Cihazları oluştur ve mobilite motoruna ekle.
    devices = []

    for index in range(device_count):
        device = MobileDevice(
            id=f"UE-{index:04d}",
            x=float((index % 50) * 50 + 25),
            y=float((index // 50) * 50 + 25),
            speed_mps=5.0 + (index % 10),
            direction_deg=float((index * 37) % 360),
        )

        mobility.add_device(device)
        devices.append(device)

    calculation_count = 0
    min_rsrp = float("inf")
    max_rsrp = float("-inf")

    start_time = time.perf_counter()

    for _ in range(simulation_steps):
        for device in devices:
            mobility.update_position(device.id, time_step_s)

            for station in stations:
                distance = math.hypot(
                    device.x - station.x,
                    device.y - station.y,
                )

                # Sıfır mesafe durumunda sayısal kararlılığı koru.
                distance = max(distance, 1.0)

                rsrp = signal.calculate_rsrp(
                    station.transmit_power_dbm,
                    distance,
                )

                assert math.isfinite(rsrp)

                min_rsrp = min(min_rsrp, rsrp)
                max_rsrp = max(max_rsrp, rsrp)

                calculation_count += 1

    elapsed_time = time.perf_counter() - start_time

    calculations_per_second = (
        calculation_count / elapsed_time
        if elapsed_time > 0
        else float("inf")
    )

    expected_calculations = (
        device_count * len(stations) * simulation_steps
    )

    assert calculation_count == expected_calculations
    assert min_rsrp <= max_rsrp

    print("\n" + "=" * 55)
    print("SIGNAL ENGINE STRESS TEST")
    print("=" * 55)
    print(f"Device count          : {device_count}")
    print(f"Base station count    : {len(stations)}")
    print(f"Simulation steps      : {simulation_steps}")
    print(f"RSRP calculations     : {calculation_count}")
    print(f"Elapsed time          : {elapsed_time:.4f} seconds")
    print(f"Calculations per sec  : {calculations_per_second:.2f}")
    print(f"Minimum RSRP          : {min_rsrp:.2f} dBm")
    print(f"Maximum RSRP          : {max_rsrp:.2f} dBm")
    print("=" * 55)
