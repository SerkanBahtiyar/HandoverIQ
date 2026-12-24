
from app.engines.handover.ping_pong_detector import PingPongDetector


def test_ping_pong_detection():

    detector = PingPongDetector(
        time_window_ms=3000.0
    )

    print("\n" + "=" * 70)
    print("PING-PONG HANDOVER DETECTION TEST")
    print("=" * 70)

    detector.record_handover(
        device_id="UE-001",
        source_station_id="BS-001",
        target_station_id="BS-002",
        timestamp_ms=1000.0
    )

    first_detection = detector.detect(
        device_id="UE-001",
        current_time_ms=1000.0
    )

    print("\nFIRST HANDOVER")
    print("BS-001 -> BS-002")
    print("Detected:", first_detection)

    assert first_detection is False

    detector.record_handover(
        device_id="UE-001",
        source_station_id="BS-002",
        target_station_id="BS-001",
        timestamp_ms=2500.0
    )

    second_detection = detector.detect(
        device_id="UE-001",
        current_time_ms=2500.0
    )

    print("\nSECOND HANDOVER")
    print("BS-002 -> BS-001")
    print("Elapsed: 1500 ms")
    print("Detected:", second_detection)

    assert second_detection is True

    print("\n" + "=" * 70)
    print("PING-PONG DETECTION TEST PASSED")
    print("=" * 70)
