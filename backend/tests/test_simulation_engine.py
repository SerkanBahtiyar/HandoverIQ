
import pytest

from app.engines.network.network_engine import NetworkEngine
from app.engines.simulation.simulation_engine import SimulationEngine
from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.models.handover import HandoverParameters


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


def test_initial_connection_selects_station_with_available_capacity():
    network = NetworkEngine()

    network.add_base_station(
        BaseStation(
            id="BS-001",
            x=0,
            y=0,
            coverage_radius_m=500,
            max_capacity=1,
            active_users=1,
        )
    )

    network.add_base_station(
        BaseStation(
            id="BS-002",
            x=400,
            y=0,
            coverage_radius_m=500,
            max_capacity=10,
            active_users=0,
        )
    )

    network.add_device(
        MobileDevice(
            id="UE-001",
            x=100,
            y=50,
            speed_mps=0,
            direction_deg=0,
        )
    )

    SimulationEngine(network)

    device = network.get_device("UE-001")

    assert device.connected_station_id == "BS-002"
    assert network.get_base_station("BS-001").active_users == 1
    assert network.get_base_station("BS-002").active_users == 1


def test_initial_connection_fails_when_all_stations_are_full():
    network = NetworkEngine()

    network.add_base_station(
        BaseStation(
            id="BS-001",
            x=0,
            y=0,
            coverage_radius_m=500,
            max_capacity=1,
            active_users=1,
        )
    )

    network.add_base_station(
        BaseStation(
            id="BS-002",
            x=400,
            y=0,
            coverage_radius_m=500,
            max_capacity=1,
            active_users=1,
        )
    )

    network.add_device(
        MobileDevice(
            id="UE-001",
            x=100,
            y=50,
            speed_mps=0,
            direction_deg=0,
        )
    )

    with pytest.raises(
        ValueError,
        match="No base station with available capacity in coverage",
    ):
        SimulationEngine(network)


def test_step_reports_rsrp_of_currently_connected_station():
    network = NetworkEngine()

    network.add_base_station(
        BaseStation(
            id="BS-001",
            x=0,
            y=0,
            transmit_power_dbm=30,
            coverage_radius_m=1000,
        )
    )

    network.add_base_station(
        BaseStation(
            id="BS-002",
            x=300,
            y=0,
            transmit_power_dbm=43,
            coverage_radius_m=1000,
        )
    )

    network.add_device(
        MobileDevice(
            id="UE-001",
            x=100,
            y=50,
            speed_mps=0,
            direction_deg=0,
        )
    )

    engine = SimulationEngine(network)

    result = engine.step(time_step_ms=1000)
    device_result = result["devices"][0]

    current_station = network.get_base_station(
        device_result["connected_station_id"]
    )

    expected_rsrp = engine._calculate_rsrp(
        network.get_device("UE-001"),
        current_station,
    )

    assert device_result["rsrp_dbm"] == pytest.approx(expected_rsrp)


def test_successful_handover_reports_target_station_rsrp():
    network = NetworkEngine()

    network.add_base_station(
        BaseStation(
            id="BS-001",
            x=0,
            y=0,
            transmit_power_dbm=43,
            coverage_radius_m=15000,
        )
    )

    network.add_base_station(
        BaseStation(
            id="BS-002",
            x=12000,
            y=0,
            transmit_power_dbm=43,
            coverage_radius_m=15000,
        )
    )

    network.add_device(
        MobileDevice(
            id="UE-001",
            x=5000,
            y=0,
            speed_mps=2000,
            direction_deg=0,
        )
    )

    engine = SimulationEngine(
        network,
        handover_parameters=HandoverParameters(
            rsrp_threshold_dbm=-110,
            hysteresis_db=3,
            time_to_trigger_ms=160,
        ),
    )

    assert network.get_device("UE-001").connected_station_id == "BS-001"

    result = engine.step(time_step_ms=1000)

    device_result = result["devices"][0]

    assert len(result["handover_events"]) == 1

    handover_event = result["handover_events"][0]

    assert handover_event["status"] == "success"
    assert handover_event["source_station_id"] == "BS-001"
    assert handover_event["target_station_id"] == "BS-002"

    assert device_result["connected_station_id"] == "BS-002"

    target_station = network.get_base_station("BS-002")

    expected_rsrp = engine._calculate_rsrp(
        network.get_device("UE-001"),
        target_station,
    )

    assert device_result["rsrp_dbm"] == pytest.approx(expected_rsrp)
