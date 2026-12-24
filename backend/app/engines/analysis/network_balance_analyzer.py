
import numpy as np

from app.models.base_station import BaseStation


class NetworkBalanceAnalyzer:
    """
    Analyzes load distribution across base stations
    and measures network balance improvements.
    """

    def analyze(self, stations: list[BaseStation]) -> dict:
        if not stations:
            raise ValueError(
                "At least one base station is required."
            )

        loads = []

        for station in stations:
            if station.max_capacity <= 0:
                raise ValueError(
                    f"Invalid capacity for station {station.id}."
                )

            if station.active_users > station.max_capacity:
                raise ValueError(
                    f"Active users exceed capacity for station {station.id}."
                )

            load_percent = (
                station.active_users / station.max_capacity
            ) * 100

            loads.append(load_percent)

        load_array = np.array(loads, dtype=float)

        return {
            "station_count": len(stations),
            "average_load_percent": round(
                float(np.mean(load_array)), 2
            ),
            "standard_deviation_percent": round(
                float(np.std(load_array)), 2
            ),
            "variance": round(
                float(np.var(load_array)), 2
            ),
            "maximum_load_percent": round(
                float(np.max(load_array)), 2
            ),
            "minimum_load_percent": round(
                float(np.min(load_array)), 2
            ),
            "load_range_percent": round(
                float(np.max(load_array) - np.min(load_array)), 2
            ),
            "station_loads": {
                station.id: round(float(load), 2)
                for station, load in zip(stations, loads)
            }
        }

    def compare(
        self,
        before_stations: list[BaseStation],
        after_stations: list[BaseStation]
    ) -> dict:

        before = self.analyze(before_stations)
        after = self.analyze(after_stations)

        standard_deviation_change = (
            before["standard_deviation_percent"]
            - after["standard_deviation_percent"]
        )

        variance_change = (
            before["variance"] - after["variance"]
        )

        maximum_load_change = (
            before["maximum_load_percent"]
            - after["maximum_load_percent"]
        )

        if standard_deviation_change > 0:
            status = "improved"
        elif standard_deviation_change < 0:
            status = "worsened"
        else:
            status = "unchanged"

        return {
            "before": before,
            "after": after,
            "comparison": {
                "status": status,
                "standard_deviation_reduction_percent": round(
                    standard_deviation_change, 2
                ),
                "variance_reduction": round(
                    variance_change, 2
                ),
                "maximum_load_reduction_percent": round(
                    maximum_load_change, 2
                )
            }
        }
