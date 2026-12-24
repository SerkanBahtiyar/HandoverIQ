
from app.engines.handover.time_to_trigger import TimeToTrigger


def test_same_target_accumulates_time():
    ttt = TimeToTrigger(160)

    assert not ttt.update("UE-001", True, 50, "BS-002")
    assert not ttt.update("UE-001", True, 50, "BS-002")
    assert ttt.update("UE-001", True, 60, "BS-002")

    assert ttt.get_elapsed_time("UE-001", "BS-002") == 160


def test_target_change_resets_previous_timer():
    ttt = TimeToTrigger(160)

    assert not ttt.update("UE-001", True, 100, "BS-002")

    assert not ttt.update("UE-001", True, 50, "BS-003")

    assert ttt.get_elapsed_time("UE-001", "BS-002") == 0
    assert ttt.get_elapsed_time("UE-001", "BS-003") == 50


def test_target_change_does_not_trigger_early():
    ttt = TimeToTrigger(160)

    ttt.update("UE-001", True, 120, "BS-002")

    assert not ttt.update("UE-001", True, 100, "BS-003")

    assert ttt.get_elapsed_time("UE-001", "BS-003") == 100


def test_condition_failure_resets_timer():
    ttt = TimeToTrigger(160)

    ttt.update("UE-001", True, 100, "BS-002")

    assert not ttt.update("UE-001", False, 50, "BS-002")

    assert ttt.get_elapsed_time("UE-001", "BS-002") == 0


def test_reset_clears_all_device_targets():
    ttt = TimeToTrigger(160)

    ttt.update("UE-001", True, 50, "BS-002")
    ttt.update("UE-002", True, 80, "BS-003")

    ttt.reset("UE-001")

    assert ttt.get_elapsed_time("UE-001", "BS-002") == 0
    assert ttt.get_elapsed_time("UE-002", "BS-003") == 80
