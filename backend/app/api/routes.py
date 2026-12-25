from fastapi import APIRouter, HTTPException, Query

from app.api.schemas import (
    SimulationCreateRequest,
    SimulationCreateResponse,
)
from app.api.simulation_service import simulation_service


router = APIRouter(prefix="/api/simulations", tags=["Simulations"])


@router.post("", response_model=SimulationCreateResponse, status_code=201)
def create_simulation(request: SimulationCreateRequest):
    try:
        return simulation_service.create_simulation(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/{simulation_id}")
def get_simulation(simulation_id: str):
    simulation = simulation_service.get_simulation(simulation_id)

    if simulation is None:
        raise HTTPException(status_code=404, detail="Simulation not found.")

    network = simulation["network"]

    return {
        "simulation_id": simulation["simulation_id"],
        "name": simulation["name"],
        "status": simulation["status"],
        "base_station_count": len(network.list_base_stations()),
        "device_count": len(network.list_devices()),
    }


@router.post("/{simulation_id}/step")
def step_simulation(simulation_id: str, time_step_ms: int = Query(default=1000, gt=0)):
    result = simulation_service.step_simulation(simulation_id, time_step_ms)

    if result is None:
        raise HTTPException(status_code=404, detail="Simulation not found.")

    return result
