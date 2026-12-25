import uuid

from app.api.schemas import SimulationCreateRequest
from app.engines.network.network_engine import NetworkEngine
from app.engines.simulation.simulation_engine import SimulationEngine


class SimulationService:
    def __init__(self):
        self.simulations: dict[str, dict] = {}

    def create_simulation(self, request: SimulationCreateRequest) -> dict:
        network = NetworkEngine()

        for station in request.base_stations:
            network.add_base_station(station)

        for device in request.devices:
            network.add_device(device)

        engine = SimulationEngine(
            network=network,
            handover_parameters=request.handover_parameters,
            adaptive_enabled=request.adaptive_enabled,
        )

        simulation_id = str(uuid.uuid4())

        simulation = {
            "simulation_id": simulation_id,
            "name": request.name,
            "status": "created",
            "network": network,
            "engine": engine,
            "handover_parameters": request.handover_parameters,
            "adaptive_enabled": request.adaptive_enabled,
        }

        self.simulations[simulation_id] = simulation

        return {
            "simulation_id": simulation_id,
            "name": request.name,
            "status": "created",
            "base_station_count": len(request.base_stations),
            "device_count": len(request.devices),
        }

    def get_simulation(self, simulation_id: str) -> dict | None:
        return self.simulations.get(simulation_id)

    def step_simulation(
        self,
        simulation_id: str,
        time_step_ms: int = 1000,
    ) -> dict | None:
        simulation = self.get_simulation(simulation_id)

        if simulation is None:
            return None

        result = simulation["engine"].step(time_step_ms)

        simulation["status"] = "running"

        return result


simulation_service = SimulationService()
