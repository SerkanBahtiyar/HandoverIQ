
import math

from app.models.mobile_device import MobileDevice
from app.engines.mobility.mobility_engine import MobilityEngine
from app.engines.signal.signal_engine import SignalEngine


def test_multiple_devices_move_independently():

    device_counts = [10, 30, 50]

    print("\n" + "=" * 80)
    print("MULTI DEVICE MOBILITY TEST")
    print("=" * 80)

    for device_count in device_counts:

        mobility_engine = MobilityEngine()
        signal_engine = SignalEngine()

        devices = []

        for i in range(device_count):

            device = MobileDevice(
                id=f"UE-{i:03d}",
                x=100.0 + i * 10,
                y=100.0,
                speed_mps=5.0 + (i % 5),
                direction_deg=float((i * 37) % 360)
            )

            mobility_engine.add_device(device)
            devices.append(device)

        initial_positions = {
            device.id: (device.x, device.y)
            for device in devices
        }

        initial_signals = {}

        for device in devices:

            distance = math.hypot(
                device.x,
                device.y
            )

            initial_signals[device.id] = (
                signal_engine.calculate_rsrp(
                    transmit_power_dbm=43.0,
                    distance_m=distance
                )
            )

        simulation_steps = 10
        time_step_s = 1.0

        for _ in range(simulation_steps):

            for device in devices:

                mobility_engine.update_position(
                    device_id=device.id,
                    time_step_s=time_step_s
                )

        moved_devices = 0
        final_signals = {}

        for device in devices:

            current = mobility_engine.get_device(device.id)

            initial_x, initial_y = initial_positions[device.id]

            displacement = math.hypot(
                current.x - initial_x,
                current.y - initial_y
            )

            if displacement > 0:
                moved_devices += 1

            distance = math.hypot(
                current.x,
                current.y
            )

            final_signals[device.id] = (
                signal_engine.calculate_rsrp(
                    transmit_power_dbm=43.0,
                    distance_m=distance
                )
            )

            assert math.isfinite(current.x)
            assert math.isfinite(current.y)
            assert math.isfinite(final_signals[device.id])

        assert moved_devices == device_count

        print(f"\nDEVICE COUNT: {device_count}")
        print(f"Simulation steps: {simulation_steps}")
        print(f"Moved devices: {moved_devices}")
        print(
            "Average initial RSRP:",
            round(
                sum(initial_signals.values()) / device_count,
                3
            )
        )
        print(
            "Average final RSRP:",
            round(
                sum(final_signals.values()) / device_count,
                3
            )
        )

        print("Sample device positions:")

        for device in devices[:3]:

            current = mobility_engine.get_device(device.id)

            print(
                device.id,
                f"({current.x:.2f}, {current.y:.2f})"
            )

    print("\nMULTI DEVICE MOBILITY TEST PASSED")
