
import math

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters

from app.engines.network.network_engine import NetworkEngine
from app.engines.mobility.mobility_engine import MobilityEngine
from app.engines.signal.signal_engine import SignalEngine
from app.engines.handover.handover_engine import HandoverEngine


def test_moving_device_triggers_handover():

    # --------------------------------------------------
    # 1. Motorları oluştur
    # --------------------------------------------------

    network = NetworkEngine()
    mobility = MobilityEngine()
    signal = SignalEngine()

    # Bu test için kontrollü handover parametreleri.
    parameters = HandoverParameters(
        rsrp_threshold_dbm=-75.0,
        hysteresis_db=3.0,
        time_to_trigger_ms=160,
        minimum_signal_difference_db=3.0
    )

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
    # 3. Mobil cihazı oluştur
    # --------------------------------------------------

    device = MobileDevice(
        id="UE-001",
        x=450.0,
        y=0.0,
        speed_mps=10.0,
        direction_deg=0.0
    )

    network.add_device(device)
    network.connect_device(device.id, source.id)

    mobility.add_device(device)

    print("\n" + "=" * 75)
    print("MOVING DEVICE HANDOVER TEST")
    print("=" * 75)

    print("\nINITIAL STATE")
    print("Position:", (device.x, device.y))
    print("Connected station:", device.connected_station_id)
    print("RSRP threshold:", parameters.rsrp_threshold_dbm)
    print("Hysteresis:", parameters.hysteresis_db)
    print("TTT:", parameters.time_to_trigger_ms, "ms")

    # --------------------------------------------------
    # 4. Hareket simülasyonu
    # --------------------------------------------------

    handover_decision = None
    decision_position = None
    decision_step = None
    decision_signals = None

    time_step_s = 0.05
    time_step_ms = 50
    max_steps = 400

    signal_history = []

    for step in range(1, max_steps + 1):

        mobility.update_position(
            device_id=device.id,
            time_step_s=time_step_s
        )

        current_device = mobility.get_device(device.id)

        # İstasyonlara uzaklık
        source_distance = math.hypot(
            current_device.x - source.x,
            current_device.y - source.y
        )

        target_distance = math.hypot(
            current_device.x - target.x,
            current_device.y - target.y
        )

        # RSRP hesaplamaları
        source_rsrp = signal.calculate_rsrp(
            transmit_power_dbm=source.transmit_power_dbm,
            distance_m=source_distance
        )

        target_rsrp = signal.calculate_rsrp(
            transmit_power_dbm=target.transmit_power_dbm,
            distance_m=target_distance
        )

        difference = target_rsrp - source_rsrp

        signal_history.append({
            "step": step,
            "position": (current_device.x, current_device.y),
            "source_rsrp": source_rsrp,
            "target_rsrp": target_rsrp,
            "difference": difference
        })

        # Handover değerlendirmesi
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

            handover_decision = decision

            decision_position = (
                current_device.x,
                current_device.y
            )

            decision_step = step

            decision_signals = {
                "source": source_rsrp,
                "target": target_rsrp,
                "difference": difference
            }

            print("\nHANDOVER DECISION")
            print("Step:", step)
            print("Position:", decision_position)
            print("Source RSRP:", round(source_rsrp, 2))
            print("Target RSRP:", round(target_rsrp, 2))
            print("Signal difference:", round(difference, 2))
            print("Source:", decision.source_station_id)
            print("Target:", decision.target_station_id)
            print("Reason:", decision.reason)

            # Gerçek ağ bağlantısını güncelle
            network.handover_device(
                device_id=device.id,
                target_station_id=decision.target_station_id
            )

            break

    # --------------------------------------------------
    # 5. Teşhis
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("HANDOVER DIAGNOSTICS")
    print("=" * 75)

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

    print("Final position:", (current_device.x, current_device.y))
    print("Source distance:", round(source_distance, 2))
    print("Target distance:", round(target_distance, 2))
    print("Source RSRP:", round(source_rsrp, 2))
    print("Target RSRP:", round(target_rsrp, 2))
    print("RSRP difference:", round(target_rsrp - source_rsrp, 2))
    print("Connected station:", current_device.connected_station_id)

    print("\nSIGNAL SAMPLES")

    for sample in signal_history[::max(1, len(signal_history) // 10)]:

        print(
            f"Step {sample['step']:3d} | "
            f"Position {sample['position']} | "
            f"Source {sample['source_rsrp']:.2f} dBm | "
            f"Target {sample['target_rsrp']:.2f} dBm | "
            f"Difference {sample['difference']:.2f} dB"
        )

    print("\nHANDOVER ENGINE STATE")
    print("Parameters:", handover.parameters)
    print("Decision generated:", handover_decision is not None)
    print("Decision step:", decision_step)

    # --------------------------------------------------
    # 6. Sonuç doğrulaması
    # --------------------------------------------------

    assert handover_decision is not None, (
        "Handover decision was not generated."
    )

    assert handover_decision.source_station_id == "BS-001"
    assert handover_decision.target_station_id == "BS-002"

    assert decision_position is not None
    assert decision_signals is not None

    assert decision_signals["target"] > decision_signals["source"]
    assert decision_signals["difference"] >= parameters.hysteresis_db

    updated_device = network.devices[device.id]

    assert updated_device.connected_station_id == "BS-002"

    assert source.active_users == 0
    assert target.active_users == 1

    print("\n" + "=" * 75)
    print("FINAL STATE")
    print("=" * 75)

    print("Handover step:", decision_step)
    print("Final position:", decision_position)
    print("Connected station:", updated_device.connected_station_id)
    print("BS-001 active users:", source.active_users)
    print("BS-002 active users:", target.active_users)

    print("\nMOVING DEVICE HANDOVER TEST PASSED")
