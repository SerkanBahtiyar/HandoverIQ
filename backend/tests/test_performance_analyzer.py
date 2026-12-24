
import pytest

from app.models.handover import (
    HandoverDecision,
    HandoverStatus,
    HandoverType,
)
from app.engines.analysis.performance_analyzer import (
    PerformanceAnalyzer,
)


def create_decision(
    source_id: str,
    target_id: str,
    status: HandoverStatus
) -> HandoverDecision:

    return HandoverDecision(
        device_id="UE-001",
        source_station_id=source_id,
        target_station_id=target_id,
        handover_type=HandoverType.INTRA_FREQUENCY,
        source_rsrp_dbm=-85.0,
        target_rsrp_dbm=-65.0,
        status=status,
        reason="Performance analyzer test"
    )


def test_empty_performance_report():

    analyzer = PerformanceAnalyzer()

    report = analyzer.generate_report()

    assert report["total_handovers"] == 0
    assert report["successful_handovers"] == 0
    assert report["failed_handovers"] == 0
    assert report["success_rate_percent"] == 0.0
    assert report["failure_rate_percent"] == 0.0
    assert report["ping_pong_count"] == 0
    assert report["ping_pong_rate_percent"] == 0.0


def test_successful_handover_count():

    analyzer = PerformanceAnalyzer()

    for i in range(3):
        decision = create_decision(
            source_id=f"BS-{i:03d}",
            target_id=f"BS-{i + 1:03d}",
            status=HandoverStatus.SUCCESS
        )

        analyzer.record_handover(decision)

    report = analyzer.generate_report()

    assert report["total_handovers"] == 3
    assert report["successful_handovers"] == 3
    assert report["failed_handovers"] == 0
    assert report["success_rate_percent"] == 100.0


def test_failed_handover_count():

    analyzer = PerformanceAnalyzer()

    analyzer.record_handover(
        create_decision(
            "BS-001",
            "BS-002",
            HandoverStatus.SUCCESS
        )
    )

    analyzer.record_handover(
        create_decision(
            "BS-002",
            "BS-003",
            HandoverStatus.FAILED
        )
    )

    report = analyzer.generate_report()

    assert report["total_handovers"] == 2
    assert report["successful_handovers"] == 1
    assert report["failed_handovers"] == 1
    assert report["success_rate_percent"] == 50.0
    assert report["failure_rate_percent"] == 50.0


def test_failed_handover_does_not_increase_ping_pong_count():

    analyzer = PerformanceAnalyzer()

    failed_decision = create_decision(
        "BS-001",
        "BS-002",
        HandoverStatus.FAILED
    )

    analyzer.record_handover(
        decision=failed_decision,
        is_ping_pong=True
    )

    report = analyzer.generate_report()

    assert report["total_handovers"] == 1
    assert report["failed_handovers"] == 1
    assert report["ping_pong_count"] == 0
    assert report["ping_pong_rate_percent"] == 0.0


def test_multiple_ping_pong_events():

    analyzer = PerformanceAnalyzer()

    records = [
        (HandoverStatus.SUCCESS, False),
        (HandoverStatus.SUCCESS, True),
        (HandoverStatus.SUCCESS, True),
        (HandoverStatus.SUCCESS, False),
        (HandoverStatus.FAILED, True),
    ]

    for index, (status, is_ping_pong) in enumerate(records):

        decision = create_decision(
            source_id=f"BS-{index:03d}",
            target_id=f"BS-{index + 1:03d}",
            status=status
        )

        analyzer.record_handover(
            decision=decision,
            is_ping_pong=is_ping_pong
        )

    report = analyzer.generate_report()

    assert report["total_handovers"] == 5
    assert report["successful_handovers"] == 4
    assert report["failed_handovers"] == 1
    assert report["ping_pong_count"] == 2
    assert report["success_rate_percent"] == 80.0
    assert report["failure_rate_percent"] == 20.0
    assert report["ping_pong_rate_percent"] == 50.0


def test_recorded_decision_is_independent_copy():

    analyzer = PerformanceAnalyzer()

    decision = create_decision(
        "BS-001",
        "BS-002",
        HandoverStatus.SUCCESS
    )

    analyzer.record_handover(decision)

    decision.status = HandoverStatus.FAILED

    assert analyzer.handover_records[0].status == HandoverStatus.SUCCESS


def test_rate_calculations_with_no_successful_handovers():

    analyzer = PerformanceAnalyzer()

    analyzer.record_handover(
        create_decision(
            "BS-001",
            "BS-002",
            HandoverStatus.FAILED
        )
    )

    report = analyzer.generate_report()

    assert report["successful_handovers"] == 0
    assert report["failure_rate_percent"] == 100.0
    assert report["ping_pong_rate_percent"] == 0.0
