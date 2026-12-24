
import math

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters

from app.engines.network.network_engine import NetworkEngine
from app.engines.mobility.mobility_engine import MobilityEngine
from app.engines.signal.signal_engine import SignalEngine
from app.engines.handover.handover_engine import HandoverEngine


def test_multi_device_handover():

    device_counts = [10, 30, 50]

    print("\n" + "=" * 80)
    print("MULTI DEVICE HANDOVER SIMULATION")
    print("=" * 80)

    for device_count in device_counts:

        # --------------------------------------------------
        # 1. Motorları oluştur
        # --------------------------------------------------

        network = NetworkEngine()
        mobility = MobilityEngine()
        signal = SignalEngine()

        parameters = HandoverParameters(
            rsrp_threshold_dbm=-75.0,
            hysteresis_db=3.0,
            time_to_trigger_ms=160,
            minimum_signal_difference_db=3.0
        )

        # Tek motor, her cihaz için bağımsız TTT takibi.
        handover = HandoverEngine(parameters=parameters)

        # --------------------------------------------------
        # 2. Baz istasyonlarını oluştur
        # --------------------------------------------------

        source = BaseStation(
            id="BS-001",
            x=0.0,
            y=0.0,
            coverage_radius_m=1000.0,
            max_capacity=100
        )

        target = BaseStation(
            id="BS-002",
            x=1000.0,
            y=0.0,
            coverage_radius_m=1000.0,
            max_capacity=100
        )

        network.add_base_station(source)
        network.add_base_station(target)

        # --------------------------------------------------
        # 3. Mobil cihazları oluştur
        # --------------------------------------------------

        devices = []

        for i in range(device_count):

            device = MobileDevice(
                id=f"UE-{i + 1:03d}",
                x=450.0 + i * 2.0,
                y=0.0,
                speed_mps=10.0,
                direction_deg=0.0
            )

            network.add_device(device)
            network.connect_device(device.id, source.id)

            mobility.add_device(device)

            devices.append(device)

        # --------------------------------------------------
        # 4. Hareketli ağ simülasyonu
        # --------------------------------------------------

        completed_handovers = {}
        time_step_s = 0.05
        time_step_ms = 50
        max_steps = 400

        for step in range(1, max_steps + 1):

            for device in devices:

                # Handover tamamlanan cihazı tekrar değerlendirme.
                if device.id in completed_handovers:
                    continue

                mobility.update_position(
                    device_id=device.id,
                    time_step_s=time_step_s
                )

                current_device = mobility.get_device(device.id)

                source_distance = math.hypot(
                    current_device.x - source.x,
                    current_device.y - source.y
                )

                target_distance = math.hypot(
                    current_device.x - target.x,
                    current_device.y - target.y
                )

                source_rsrp = signal.calculate_rsrp(
                    transmit_power_dbm=source.transmit_power_dbm,
                    distance_m=source_distance
                )

                target_rsrp = signal.calculate_rsrp(
                    transmit_power_dbm=target.transmit_power_dbm,
                    distance_m=target_distance
                )

                decision = handover.evaluate(
                    device=current_device,
                    source_station=source,
                    candidate_stations=[target],
                    source_rsrp_dbm=source_rsrp,
                    candidate_rsrp_values={
                        target.id: target_rsrp
                    },
                    time_step_ms=time_step_ms
                )

                if decision is not None:

                    network.handover_device(
                        device_id=device.id,
                        target_station_id=decision.target_station_id
                    )

                    completed_handovers[device.id] = {
                        "step": step,
                        "position": (
                            current_device.x,
                            current_device.y
                        ),
                        "source_rsrp": source_rsrp,
                        "target_rsrp": target_rsrp
                    }

            if len(completed_handovers) == device_count:
                break

        # --------------------------------------------------
        # 5. Sonuçları doğrula
        # --------------------------------------------------

        print("\n" + "-" * 80)
        print(f"DEVICE COUNT: {device_count}")
        print("Simulation steps:", step)
        print("Completed handovers:", len(completed_handovers))
        print("Source active users:", source.active_users)
        print("Target active users:", target.active_users)

        assert len(completed_handovers) == device_count

        assert source.active_users == 0
        assert target.active_users == device_count

        for device in devices:

            updated_device = network.devices[device.id]

            assert updated_device.connected_station_id == target.id

            result = completed_handovers[device.id]

            assert result["target_rsrp"] > result["source_rsrp"]

        # Handover adımlarının dağılımı.
        handover_steps = [
            result["step"]
            for result in completed_handovers.values()
        ]

        print(
            "Earliest handover step:",
            min(handover_steps)
        )

        print(
            "Latest handover step:",
            max(handover_steps)
        )

        print(
            "Average handover step:",
            round(sum(handover_steps) / len(handover_steps), 2)
        )

        print("\nSample handovers:")

        for device_id in list(completed_handovers.keys())[:5]:

            result = completed_handovers[device_id]

            print(
                device_id,
                "| Step:", result["step"],
                "| Position:", result["position"],
                "| Signal advantage:",
                round(
                    result["target_rsrp"] - result["source_rsrp"],
                    2
                ),
                "dB"
            )

    print("\n" + "=" * 80)
    print("MULTI DEVICE HANDOVER TEST PASSED")
    print("=" * 80)
