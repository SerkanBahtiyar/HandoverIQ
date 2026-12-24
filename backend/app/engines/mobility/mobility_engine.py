
import math

from app.models.mobile_device import MobileDevice


class MobilityEngine:
    """
    Manages mobile device movement and position updates.
    """

    def __init__(self):
        self.devices: dict[str, MobileDevice] = {}
        self.position_history: dict[str, list[tuple[float, float]]] = {}

    def add_device(self, device: MobileDevice) -> None:
        if device.id in self.devices:
            raise ValueError(
                f"Device '{device.id}' already exists."
            )

        self.devices[device.id] = device
        self.position_history[device.id] = [
            (device.x, device.y)
        ]

    def get_device(self, device_id: str) -> MobileDevice:
        device = self.devices.get(device_id)

        if device is None:
            raise ValueError(
                f"Device '{device_id}' not found."
            )

        return device

    def update_position(
        self,
        device_id: str,
        time_step_s: float
    ) -> MobileDevice:
        """
        Update device position based on speed and direction.

        Coordinates:
            0 degrees   = East
            90 degrees  = North
            180 degrees = West
            270 degrees = South
        """

        if not math.isfinite(time_step_s) or time_step_s < 0:
            raise ValueError(
                "Time step must be finite and non-negative."
            )

        device = self.get_device(device_id)

        angle_rad = math.radians(device.direction_deg)

        distance = device.speed_mps * time_step_s

        delta_x = distance * math.cos(angle_rad)
        delta_y = distance * math.sin(angle_rad)

        device.x += delta_x
        device.y += delta_y

        self.position_history[device_id].append(
            (device.x, device.y)
        )

        return device

    def get_position_history(
        self,
        device_id: str
    ) -> list[tuple[float, float]]:

        if device_id not in self.position_history:
            raise ValueError(
                f"Device '{device_id}' not found."
            )

        return self.position_history[device_id]

    def list_devices(self) -> list[MobileDevice]:
        return list(self.devices.values())
