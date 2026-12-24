
import math


class SINRModel:
    """
    Calculates Signal-to-Interference-plus-Noise Ratio (SINR).

    All power inputs are provided in dBm.
    The calculation is performed in linear power (mW).
    """

    @staticmethod
    def dbm_to_mw(power_dbm: float) -> float:
        if not math.isfinite(power_dbm):
            raise ValueError("Power must be a finite value.")

        return 10 ** (power_dbm / 10)

    @staticmethod
    def mw_to_db(power_mw: float) -> float:
        if not math.isfinite(power_mw) or power_mw <= 0:
            raise ValueError("Power must be positive and finite.")

        return 10 * math.log10(power_mw)

    def calculate(
        self,
        signal_power_dbm: float,
        interference_powers_dbm: list[float],
        noise_power_dbm: float
    ) -> float:
        """
        Calculate SINR in dB.

        SINR = Signal / (Interference + Noise)
        """

        signal_mw = self.dbm_to_mw(signal_power_dbm)
        noise_mw = self.dbm_to_mw(noise_power_dbm)

        interference_mw = sum(
            self.dbm_to_mw(power)
            for power in interference_powers_dbm
        )

        total_interference_mw = (
            interference_mw + noise_mw
        )

        sinr_linear = signal_mw / total_interference_mw

        return self.mw_to_db(sinr_linear)
