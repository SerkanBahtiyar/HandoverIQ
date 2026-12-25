from app.engines.network.network_engine import NetworkEngine
from app.engines.simulation.simulation_engine import SimulationEngine
from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice


def test_simulation_step_updates_device_position():
    network = NetworkEngine()

    network.add_base_station(
        BaseStation(
            id="BS-001",
            x=0,
            y=0,
            coverage_radius_m=500,
        )
    )

    network.add_base_station(
        BaseStation(
            id="BS-002",
            x=400,
            y=0,
            coverage_radius_m=500,
        )
    )

    network.add_device(
        MobileDevice(
            id="UE-001",
            x=100,
            y=50,
            speed_mps=15,
            direction_deg=0,
        )
    )

    engine = SimulationEngine(network)

    result = engine.step(time_step_ms=1000)

    assert result["elapsed_time_ms"] == 1000
    assert len(result["devices"]) == 1

    device_result = result["devices"][0]

    assert device_result["device_id"] == "UE-001"
    assert device_result["position"]["x"] == 115
    assert device_result["position"]["y"] == 50
    assert device_result["connected_station_id"] is not None
