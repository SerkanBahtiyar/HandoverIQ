
from app.engines.signal.path_loss import PathLossModel


class RSRPModel:
    """
    Estimates received reference signal power.
    """

    def __init__(
        self,
        path_loss_model: PathLossModel | None = None
    ):
        self.path_loss_model = (
            path_loss_model or PathLossModel()
        )

    def calculate(
        self,
        transmit_power_dbm: float,
        distance_m: float,
        antenna_gain_db: float = 0.0,
        additional_losses_db: float = 0.0
    ) -> float:
        """
        Calculate simplified received signal power in dBm.
        """

        if additional_losses_db < 0:
            raise ValueError(
                "Additional losses cannot be negative."
            )

        path_loss_db = self.path_loss_model.calculate(
            distance_m
        )

        rsrp_dbm = (
            transmit_power_dbm
            + antenna_gain_db
            - path_loss_db
            - additional_losses_db
        )

        return rsrp_dbm
