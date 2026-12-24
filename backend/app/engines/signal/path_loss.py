
import math


class PathLossModel:
    """
    Log-Distance Path Loss propagation model.

    Estimates signal attenuation based on distance
    and environmental propagation characteristics.
    """

    def __init__(
        self,
        reference_distance_m: float = 1.0,
        reference_path_loss_db: float = 40.0,
        path_loss_exponent: float = 3.0
    ):
        if reference_distance_m <= 0:
            raise ValueError("Reference distance must be positive.")

        if path_loss_exponent <= 0:
            raise ValueError("Path loss exponent must be positive.")

        self.reference_distance_m = reference_distance_m
        self.reference_path_loss_db = reference_path_loss_db
        self.path_loss_exponent = path_loss_exponent

    def calculate(self, distance_m: float) -> float:
        """
        Calculate path loss in dB.
        """

        if distance_m < 0:
            raise ValueError("Distance cannot be negative.")

        distance_m = max(distance_m, self.reference_distance_m)

        path_loss_db = (
            self.reference_path_loss_db
            + 10
            * self.path_loss_exponent
            * math.log10(
                distance_m / self.reference_distance_m
            )
        )

        return path_loss_db
