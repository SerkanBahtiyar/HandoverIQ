
from collections import Counter


class CandidateAnalyzer:
    """
    Tracks and analyzes rejected handover candidates.
    """

    VALID_REASONS = {
        "capacity",
        "signal",
        "hysteresis"
    }

    def __init__(self):
        self.rejection_records: list[dict] = []

    def record_rejection(
        self,
        station_id: str,
        reason: str
    ) -> None:
        """
        Record a rejected candidate and its rejection reason.
        """

        if not station_id:
            raise ValueError("Station ID cannot be empty.")

        if reason not in self.VALID_REASONS:
            raise ValueError(
                f"Invalid rejection reason: {reason}"
            )

        self.rejection_records.append({
            "station_id": station_id,
            "reason": reason
        })

    def get_total_rejections(self) -> int:
        return len(self.rejection_records)

    def get_rejections_by_reason(self) -> dict:
        counts = Counter(
            record["reason"]
            for record in self.rejection_records
        )

        return {
            "capacity_rejections": counts["capacity"],
            "signal_rejections": counts["signal"],
            "hysteresis_rejections": counts["hysteresis"]
        }

    def generate_report(self) -> dict:
        return {
            "total_rejections": self.get_total_rejections(),
            **self.get_rejections_by_reason()
        }
