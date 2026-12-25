from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_create_simulation():
    response = client.post(
        "/api/simulations",
        json={
            "name": "API Test Simulation",
            "base_stations": [
                {
                    "id": "BS-001",
                    "x": 0,
                    "y": 0,
                    "max_capacity": 100
                },
                {
                    "id": "BS-002",
                    "x": 400,
                    "y": 0,
                    "max_capacity": 100
                }
            ],
            "devices": [
                {
                    "id": "UE-001",
                    "x": 100,
                    "y": 50,
                    "speed_mps": 15,
                    "direction_deg": 0
                }
            ]
        }
    )

    assert response.status_code == 201

    data = response.json()
    assert data["name"] == "API Test Simulation"
    assert data["status"] == "created"
    assert data["base_station_count"] == 2
    assert data["device_count"] == 1




def test_get_simulation():
    create_response = client.post(
        "/api/simulations",
        json={
            "name": "GET Test",
            "base_stations": [
                {"id": "BS-GET", "x": 0, "y": 0}
            ],
            "devices": [
                {"id": "UE-GET", "x": 10, "y": 10}
            ]
        }
    )

    simulation_id = create_response.json()["simulation_id"]

    response = client.get(f"/api/simulations/{simulation_id}")

    assert response.status_code == 200
    assert response.json()["simulation_id"] == simulation_id
    assert response.json()["base_station_count"] == 1
    assert response.json()["device_count"] == 1


def test_get_nonexistent_simulation():
    response = client.get(
        "/api/simulations/nonexistent-simulation"
    )

    assert response.status_code == 404


def test_create_simulation_with_duplicate_station_ids():
    response = client.post(
        "/api/simulations",
        json={
            "name": "Invalid Simulation",
            "base_stations": [
                {"id": "BS-001", "x": 0, "y": 0},
                {"id": "BS-001", "x": 100, "y": 100}
            ],
            "devices": [
                {"id": "UE-001", "x": 10, "y": 10}
            ]
        }
    )

    assert response.status_code == 422

