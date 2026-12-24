
from dataclasses import dataclass
import math


@dataclass
class HandoverEvent:
    device_id: str
    source_station_id: str
    target_station_id: str
    timestamp_ms: float


class PingPongDetector:
    """
    Detects ping-pong handovers within a configurable time window.
    """

    def __init__(self, time_window_ms: float = 3000.0):

        if (
            not math.isfinite(time_window_ms)
            or time_window_ms <= 0
        ):
            raise ValueError(
                "Time window must be a positive finite number."
            )

        self.time_window_ms = time_window_ms

        self.handover_history: dict[
            str, list[HandoverEvent]
        ] = {}

    def record_handover(
        self,
        device_id: str,
        source_station_id: str,
        target_station_id: str,
        timestamp_ms: float
    ) -> None:

        if not device_id:
            raise ValueError("Device ID cannot be empty.")

        if not source_station_id or not target_station_id:
            raise ValueError("Station IDs cannot be empty.")

        if (
            not math.isfinite(timestamp_ms)
            or timestamp_ms < 0
        ):
            raise ValueError(
                "Timestamp must be a non-negative finite number."
            )

        if source_station_id == target_station_id:
            raise ValueError(
                "Source and target stations must differ."
            )

        history = self.handover_history.get(
            device_id, []
        )

        if history and timestamp_ms < history[-1].timestamp_ms:
            raise ValueError(
                "Handover timestamps must be chronological."
            )

        event = HandoverEvent(
            device_id=device_id,
            source_station_id=source_station_id,
            target_station_id=target_station_id,
            timestamp_ms=timestamp_ms
        )

        self.handover_history.setdefault(
            device_id, []
        ).append(event)

        self._remove_expired_events(
            device_id,
            timestamp_ms
        )

    def _remove_expired_events(
        self,
        device_id: str,
        current_time_ms: float
    ) -> None:

        cutoff_time = (
            current_time_ms - self.time_window_ms
        )

        self.handover_history[device_id] = [
            event
            for event in self.handover_history[device_id]
            if event.timestamp_ms >= cutoff_time
        ]

    def detect(
        self,
        device_id: str,
        current_time_ms: float
    ) -> bool:

        if (
            not math.isfinite(current_time_ms)
            or current_time_ms < 0
        ):
            raise ValueError(
                "Current time must be a non-negative finite number."
            )

        self._remove_expired_events(
            device_id,
            current_time_ms
        ) if device_id in self.handover_history else None

        history = self.handover_history.get(
            device_id, []
        )

        if len(history) < 2:
            return False

        previous = history[-2]
        latest = history[-1]

        is_reverse_handover = (
            previous.source_station_id
            == latest.target_station_id
            and
            previous.target_station_id
            == latest.source_station_id
        )

        is_within_window = (
            latest.timestamp_ms - previous.timestamp_ms
            <= self.time_window_ms
        )

        return (
            is_reverse_handover
            and is_within_window
        )

    def get_history(
        self,
        device_id: str
    ) -> list[HandoverEvent]:

        return self.handover_history.get(
            device_id, []
        )
