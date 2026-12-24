
import pytest

from app.models.base_station import BaseStation
from app.models.mobile_device import MobileDevice
from app.engines.network.assignment_capacity import AssignmentCapacity


def create_stations():
    return [
        BaseStation(
            id="BS-001",
            x=0,
            y=0,
            max_capacity=10,
            active_users=5
        ),
        BaseStation(
            id="BS-002",
            x=100,
            y=0,
            max_capacity=10,
            active_users=3
        ),
    ]


def create_devices():
    return [
        MobileDevice(
            id="UE-001",
            x=10,
            y=0,
            connected_station_id="BS-001"
        ),
        MobileDevice(
            id="UE-002",
            x=20,
            y=0,
            connected_station_id="BS-001"
        ),
    ]


def test_preserves_unoptimized_users():
    stations = create_stations()
    devices = create_devices()

    assignments = {
        "UE-001": "BS-002",
        "UE-002": "BS-002",
    }

    counts = AssignmentCapacity.calculate_user_counts(
        stations,
        devices,
        assignments
    )

    assert counts == {
        "BS-001": 3,
        "BS-002": 5,
    }


def test_calculates_capacity_correctly():
    stations = create_stations()
    devices = create_devices()

    assignments = {
        "UE-001": "BS-002",
        "UE-002": "BS-002",
    }

    counts = AssignmentCapacity.calculate_user_counts(
        stations,
        devices,
        assignments
    )

    assert AssignmentCapacity.is_capacity_valid(
        stations,
        counts
    )


def test_rejects_capacity_overflow():
    stations = create_stations()

    stations[1].max_capacity = 4

    devices = create_devices()

    assignments = {
        "UE-001": "BS-002",
        "UE-002": "BS-002",
    }

    counts = AssignmentCapacity.calculate_user_counts(
        stations,
        devices,
        assignments
    )

    assert not AssignmentCapacity.is_capacity_valid(
        stations,
        counts
    )


def test_rejects_missing_assignment():
    stations = create_stations()
    devices = create_devices()

    assignments = {
        "UE-001": "BS-002",
    }

    with pytest.raises(ValueError):
        AssignmentCapacity.calculate_user_counts(
            stations,
            devices,
            assignments
        )


def test_rejects_unknown_target_station():
    stations = create_stations()
    devices = create_devices()

    assignments = {
        "UE-001": "BS-999",
        "UE-002": "BS-002",
    }

    with pytest.raises(ValueError):
        AssignmentCapacity.calculate_user_counts(
            stations,
            devices,
            assignments
        )


def test_rejects_unknown_source_station():
    stations = create_stations()
    devices = create_devices()

    devices[0].connected_station_id = "BS-999"

    assignments = {
        "UE-001": "BS-002",
        "UE-002": "BS-002",
    }

    with pytest.raises(ValueError):
        AssignmentCapacity.calculate_user_counts(
            stations,
            devices,
            assignments
        )
