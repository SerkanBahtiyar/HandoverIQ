
import math
import time

import pytest

from app.models.mobile_device import MobileDevice
from app.engines.mobility.mobility_engine import MobilityEngine


@pytest.mark.parametrize("device_count", [100, 150, 200])
def test_mobility_engine_stress(device_count):
    engine = MobilityEngine()

    time_step_s = 1.0
    simulation_steps = 100

    devices = []

    # Farklı hız ve yönlerde cihazlar oluştur.
    for index in range(device_count):
        device = MobileDevice(
            id=f"UE-{index:03d}",
            x=float(index * 10),
            y=float(index * 5),
            speed_mps=5.0 + (index % 10) * 2.0,
            direction_deg=float((index * 37) % 360),
        )

        engine.add_device(device)
        devices.append(device)

    start_time = time.perf_counter()

    # Bütün cihazları bağımsız şekilde hareket ettir.
    for _ in range(simulation_steps):
        for device in devices:
            engine.update_position(
                device.id,
                time_step_s
            )

    elapsed_time = time.perf_counter() - start_time

    total_updates = device_count * simulation_steps
    updates_per_second = (
        total_updates / elapsed_time
        if elapsed_time > 0
        else float("inf")
    )

    # Konum geçmişi ve son konum kontrolleri.
    for device in devices:
        history = engine.get_position_history(device.id)

        assert len(history) == simulation_steps + 1

        expected_distance = (
            device.speed_mps
            * time_step_s
            * simulation_steps
        )

        expected_x = (
            history[0][0]
            + expected_distance
            * math.cos(math.radians(device.direction_deg))
        )

        expected_y = (
            history[0][1]
            + expected_distance
            * math.sin(math.radians(device.direction_deg))
        )

        assert math.isclose(
            history[-1][0],
            expected_x,
            abs_tol=1e-6
        )

        assert math.isclose(
            history[-1][1],
            expected_y,
            abs_tol=1e-6
        )

    print("\n" + "=" * 55)
    print("MOBILITY ENGINE STRESS TEST")
    print("=" * 55)
    print(f"Device count       : {device_count}")
    print(f"Simulation steps   : {simulation_steps}")
    print(f"Total updates      : {total_updates}")
    print(f"Elapsed time       : {elapsed_time:.4f} seconds")
    print(f"Updates per second : {updates_per_second:.2f}")
    print("Position history   : VALID")
    print("Position accuracy  : VALID")
    print("=" * 55)
