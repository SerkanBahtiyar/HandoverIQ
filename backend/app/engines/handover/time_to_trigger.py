
import math


class TimeToTrigger:
    """
    Tracks how long a handover condition remains continuously valid.
    Timers can be tracked per device-target pair.
    """

    def __init__(self, trigger_time_ms: int = 160):
        if (
            not isinstance(trigger_time_ms, (int, float))
            or isinstance(trigger_time_ms, bool)
            or not math.isfinite(trigger_time_ms)
            or trigger_time_ms < 0
        ):
            raise ValueError(
                "Trigger time must be finite and non-negative."
            )

        self.trigger_time_ms = trigger_time_ms
        self.elapsed_time_ms: dict[
            tuple[str, str | None], float
        ] = {}
        self.active_targets: dict[str, str] = {}

    def update(
        self,
        device_id: str,
        condition_met: bool,
        time_step_ms: float,
        target_station_id: str | None = None
    ) -> bool:

        if (
            not isinstance(time_step_ms, (int, float))
            or isinstance(time_step_ms, bool)
            or not math.isfinite(time_step_ms)
            or time_step_ms < 0
        ):
            raise ValueError(
                "Time step must be finite and non-negative."
            )

        if not device_id:
            raise ValueError(
                "Device ID cannot be empty."
            )

        if target_station_id is not None and not target_station_id:
            raise ValueError(
                "Target station ID cannot be empty."
            )

        if not condition_met:
            if target_station_id is None:
                self.reset(device_id)
            else:
                self.elapsed_time_ms.pop(
                    (device_id, target_station_id),
                    None
                )

                if self.active_targets.get(device_id) == target_station_id:
                    self.active_targets.pop(device_id, None)

            return False

        key = (device_id, target_station_id)

        if target_station_id is not None:
            previous_target = self.active_targets.get(device_id)

            if (
                previous_target is not None
                and previous_target != target_station_id
            ):
                self.elapsed_time_ms.pop(
                    (device_id, previous_target),
                    None
                )

            self.active_targets[device_id] = target_station_id

        elapsed = self.elapsed_time_ms.get(key, 0.0)
        elapsed += time_step_ms

        self.elapsed_time_ms[key] = elapsed

        return elapsed >= self.trigger_time_ms

    def reset(self, device_id: str) -> None:
        keys_to_remove = [
            key for key in self.elapsed_time_ms
            if key[0] == device_id
        ]

        for key in keys_to_remove:
            self.elapsed_time_ms.pop(key, None)

        self.active_targets.pop(device_id, None)

    def get_elapsed_time(
        self,
        device_id: str,
        target_station_id: str | None = None
    ) -> float:
        return self.elapsed_time_ms.get(
            (device_id, target_station_id),
            0.0
        )
