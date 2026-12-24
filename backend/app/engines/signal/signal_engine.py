
from app.engines.signal.path_loss import PathLossModel
from app.engines.signal.rsrp import RSRPModel
from app.engines.signal.rsrq import RSRQModel
from app.engines.signal.sinr import SINRModel


class SignalEngine:
    """
    Central engine for cellular signal propagation
    and signal quality calculations.
    """

    def __init__(self):
        self.path_loss_model = PathLossModel()
        self.rsrp_model = RSRPModel(self.path_loss_model)
        self.rsrq_model = RSRQModel()
        self.sinr_model = SINRModel()

    def calculate_path_loss(self, distance_m: float) -> float:
        return self.path_loss_model.calculate(distance_m)

    def calculate_rsrp(
        self,
        transmit_power_dbm: float,
        distance_m: float,
        antenna_gain_db: float = 0.0,
        additional_losses_db: float = 0.0
    ) -> float:

        return self.rsrp_model.calculate(
            transmit_power_dbm=transmit_power_dbm,
            distance_m=distance_m,
            antenna_gain_db=antenna_gain_db,
            additional_losses_db=additional_losses_db
        )

    def calculate_rsrq(
        self,
        rsrp_dbm: float,
        rssi_dbm: float,
        resource_blocks: int
    ) -> float:

        return self.rsrq_model.calculate(
            rsrp_dbm,
            rssi_dbm,
            resource_blocks
        )

    def calculate_sinr(
        self,
        signal_power_dbm: float,
        interference_powers_dbm: list[float],
        noise_power_dbm: float
    ) -> float:

        return self.sinr_model.calculate(
            signal_power_dbm,
            interference_powers_dbm,
            noise_power_dbm
        )
