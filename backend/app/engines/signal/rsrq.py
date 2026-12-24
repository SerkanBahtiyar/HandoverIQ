
import math


class RSRQModel:
    """
    Calculates Reference Signal Received Quality (RSRQ).

    LTE RSRQ formula:

    RSRQ(dB) = RSRP(dBm) - RSSI(dBm) + 10 * log10(N)

    Where:
        RSRP: Reference Signal Received Power
        RSSI: Received Signal Strength Indicator
        N: Number of resource blocks
    """

    def calculate(
        self,
        rsrp_dbm: float,
        rssi_dbm: float,
        resource_blocks: int
    ) -> float:

        if not math.isfinite(rsrp_dbm):
            raise ValueError("RSRP must be a finite value.")

        if not math.isfinite(rssi_dbm):
            raise ValueError("RSSI must be a finite value.")

        if resource_blocks <= 0:
            raise ValueError(
                "Resource blocks must be positive."
            )

        rsrq_db = (
            rsrp_dbm
            - rssi_dbm
            + 10 * math.log10(resource_blocks)
        )

        return rsrq_db
