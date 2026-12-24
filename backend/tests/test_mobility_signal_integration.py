
import math

from app.models.mobile_device import MobileDevice
from app.engines.mobility.mobility_engine import MobilityEngine
from app.engines.signal.signal_engine import SignalEngine


def test_mobile_movement_updates_signal_strength():

    mobility_engine = MobilityEngine()
    signal_engine = SignalEngine()

    # Baz istasyonu koordinatları
    station_x = 0.0
    station_y = 0.0

    transmit_power_dbm = 43.0

    # Başlangıçta baz istasyonuna 100 metre uzaklıkta.
    device = MobileDevice(
        id="UE-001",
        x=100.0,
        y=0.0,
        speed_mps=10.0,
        direction_deg=0.0
    )

    mobility_engine.add_device(device)

    # Başlangıç sinyal seviyesi
    initial_distance = math.hypot(
        device.x - station_x,
        device.y - station_y
    )

    initial_rsrp = signal_engine.calculate_rsrp(
        transmit_power_dbm=transmit_power_dbm,
        distance_m=initial_distance
    )

    print("\n" + "=" * 70)
    print("MOBILITY AND SIGNAL INTEGRATION TEST")
    print("=" * 70)

    print("\nINITIAL STATE")
    print(f"Position: ({device.x}, {device.y})")
    print(f"Distance: {initial_distance:.2f} m")
    print(f"RSRP: {initial_rsrp:.2f} dBm")

    rsrp_history = [initial_rsrp]
    distance_history = [initial_distance]

    # Her adımda cihaz 5 saniye hareket edecek.
    for step in range(1, 4):

        mobility_engine.update_position(
            device_id="UE-001",
            time_step_s=5.0
        )

        current_device = mobility_engine.get_device("UE-001")

        current_distance = math.hypot(
            current_device.x - station_x,
            current_device.y - station_y
        )

        current_rsrp = signal_engine.calculate_rsrp(
            transmit_power_dbm=transmit_power_dbm,
            distance_m=current_distance
        )

        distance_history.append(current_distance)
        rsrp_history.append(current_rsrp)

        print(f"\nSTEP {step}")
        print(
            f"Position: "
            f"({current_device.x:.2f}, {current_device.y:.2f})"
        )
        print(f"Distance: {current_distance:.2f} m")
        print(f"RSRP: {current_rsrp:.2f} dBm")

    # Üç adımın sonunda cihaz 250 metreye ulaşmalı.
    final_device = mobility_engine.get_device("UE-001")

    assert final_device.x == 250.0
    assert final_device.y == 0.0

    # Cihaz baz istasyonundan uzaklaşıyor.
    assert distance_history == [100.0, 150.0, 200.0, 250.0]

    # Uzaklık arttıkça RSRP düşmeli.
    assert all(
        rsrp_history[i] > rsrp_history[i + 1]
        for i in range(len(rsrp_history) - 1)
    )

    # Hareket geçmişi başlangıç dahil dört konum içermeli.
    position_history = mobility_engine.get_position_history("UE-001")

    assert len(position_history) == 4
    assert position_history[-1] == (250.0, 0.0)

    print("\n" + "-" * 70)
    print("DISTANCE HISTORY:", distance_history)
    print(
        "RSRP HISTORY:",
        [round(value, 2) for value in rsrp_history]
    )
    print("POSITION HISTORY:", position_history)

    print("\nMOBILITY AND SIGNAL INTEGRATION TEST PASSED")
