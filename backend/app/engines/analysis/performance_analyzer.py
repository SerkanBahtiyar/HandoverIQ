
from app.models.handover import HandoverDecision, HandoverStatus


class PerformanceAnalyzer:
    """
    Analyzes handover performance metrics.
    """

    def __init__(self):
        self.handover_records: list[HandoverDecision] = []
        self.ping_pong_count = 0

    def record_handover(
        self,
        decision: HandoverDecision,
        is_ping_pong: bool = False
    ) -> None:
        """
        Record a completed handover attempt.
        """

        self.handover_records.append(decision.model_copy())

        if is_ping_pong and decision.status == HandoverStatus.SUCCESS:
            self.ping_pong_count += 1

    def get_total_handover_count(self) -> int:
        return len(self.handover_records)

    def get_successful_handover_count(self) -> int:
        return sum(
            record.status == HandoverStatus.SUCCESS
            for record in self.handover_records
        )

    def get_failed_handover_count(self) -> int:
        return sum(
            record.status == HandoverStatus.FAILED
            for record in self.handover_records
        )

    def get_success_rate(self) -> float:
        total = self.get_total_handover_count()

        if total == 0:
            return 0.0

        return (
            self.get_successful_handover_count()
            / total
        ) * 100

    def get_failure_rate(self) -> float:
        total = self.get_total_handover_count()

        if total == 0:
            return 0.0

        return (
            self.get_failed_handover_count()
            / total
        ) * 100

    def get_ping_pong_rate(self) -> float:
        successful = self.get_successful_handover_count()

        if successful == 0:
            return 0.0

        return (
            self.ping_pong_count
            / successful
        ) * 100

    def generate_report(self) -> dict:
        """
        Generate a complete handover performance report.
        """

        return {
            "total_handovers": self.get_total_handover_count(),
            "successful_handovers": self.get_successful_handover_count(),
            "failed_handovers": self.get_failed_handover_count(),
            "success_rate_percent": round(
                self.get_success_rate(), 2
            ),
            "failure_rate_percent": round(
                self.get_failure_rate(), 2
            ),
            "ping_pong_count": self.ping_pong_count,
            "ping_pong_rate_percent": round(
                self.get_ping_pong_rate(), 2
            )
        }
