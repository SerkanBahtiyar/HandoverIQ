
import pytest

from app.engines.handover.group_performance_tracker import (
    GroupPerformance,
    GroupPerformanceTracker,
)


@pytest.fixture
def tracker():
    return GroupPerformanceTracker()


def test_record_calculates_signal_loss(tracker):
    result = tracker.record("normal", -70.0, -75.0)

    assert result.mean_signal_loss_db == pytest.approx(5.0)
    assert result.sample_count == 1


def test_incremental_mean_is_correct(tracker):
    tracker.record("normal", -70.0, -74.0)
    tracker.record("normal", -70.0, -76.0)

    result = tracker.get_group_performance("normal")

    assert result.mean_signal_loss_db == pytest.approx(5.0)


def test_maximum_signal_loss_is_tracked(tracker):
    tracker.record("normal", -70.0, -73.0)
    tracker.record("normal", -70.0, -80.0)
    tracker.record("normal", -70.0, -75.0)

    result = tracker.get_group_performance("normal")

    assert result.max_signal_loss_db == pytest.approx(10.0)


def test_latest_signal_loss_is_updated(tracker):
    tracker.record("normal", -70.0, -80.0)
    tracker.record("normal", -70.0, -74.0)

    result = tracker.get_group_performance("normal")

    assert result.latest_signal_loss_db == pytest.approx(4.0)


def test_groups_are_tracked_independently(tracker):
    tracker.record("normal", -70.0, -75.0)
    tracker.record("limited_signal", -70.0, -82.0)

    normal = tracker.get_group_performance("normal")
    limited = tracker.get_group_performance("limited_signal")

    assert normal.mean_signal_loss_db == pytest.approx(5.0)
    assert limited.mean_signal_loss_db == pytest.approx(12.0)


def test_minimum_sample_threshold_excludes_unreliable_groups(tracker):
    for _ in range(4):
        tracker.record("high_signal_need", -70.0, -75.0)

    tracker.record("normal", -70.0, -73.0)

    losses = tracker.get_group_signal_losses()

    assert "high_signal_need" not in losses
    assert "normal" not in losses


def test_group_is_included_after_minimum_samples(tracker):
    for _ in range(5):
        tracker.record("normal", -70.0, -75.0)

    losses = tracker.get_group_signal_losses()

    assert "normal" in losses
    assert losses["normal"] == pytest.approx(5.0)


def test_custom_minimum_sample_threshold():
    custom_tracker = GroupPerformanceTracker(min_samples=2)

    custom_tracker.record("normal", -70.0, -75.0)

    assert custom_tracker.get_group_signal_losses() == {}

    custom_tracker.record("normal", -70.0, -77.0)

    losses = custom_tracker.get_group_signal_losses()

    assert losses["normal"] == pytest.approx(6.0)


def test_custom_threshold_can_be_passed_to_snapshot(tracker):
    tracker.record("normal", -68.0, -72.0)
    tracker.record("normal", -68.0, -74.0)

    losses = tracker.get_group_signal_losses(min_samples=2)

    assert losses["normal"] == pytest.approx(5.0)


def test_zero_signal_loss_is_supported(tracker):
    result = tracker.record("normal", -70.0, -70.0)

    assert result.mean_signal_loss_db == pytest.approx(0.0)
    assert result.max_signal_loss_db == pytest.approx(0.0)


def test_assigned_signal_cannot_exceed_best_signal(tracker):
    with pytest.raises(ValueError):
        tracker.record("normal", -70.0, -65.0)


@pytest.mark.parametrize(
    "best, assigned",
    [
        (float("nan"), -70.0),
        (-70.0, float("nan")),
        (float("inf"), -70.0),
        (-70.0, float("-inf")),
    ],
)
def test_non_finite_signal_values_are_rejected(
    tracker,
    best,
    assigned,
):
    with pytest.raises(ValueError):
        tracker.record("normal", best, assigned)


@pytest.mark.parametrize(
    "best, assigned",
    [
        ("-70", -75.0),
        (-70.0, "-75"),
        (True, -75.0),
        (-70.0, False),
    ],
)
def test_non_numeric_signal_values_are_rejected(
    tracker,
    best,
    assigned,
):
    with pytest.raises(TypeError):
        tracker.record("normal", best, assigned)


@pytest.mark.parametrize(
    "group_name",
    [
        "",
        "   ",
        None,
        123,
    ],
)
def test_invalid_group_names_are_rejected(tracker, group_name):
    with pytest.raises(ValueError):
        tracker.record(group_name, -70.0, -75.0)


def test_unknown_group_raises_key_error(tracker):
    with pytest.raises(KeyError):
        tracker.get_group_performance("unknown")


def test_sample_counts_are_correct(tracker):
    tracker.record("normal", -70.0, -75.0)
    tracker.record("normal", -70.0, -76.0)
    tracker.record("limited_signal", -70.0, -80.0)

    counts = tracker.get_sample_counts()

    assert counts == {
        "normal": 2,
        "limited_signal": 1,
    }


def test_all_performance_returns_snapshot(tracker):
    tracker.record("normal", -70.0, -75.0)
    tracker.record("limited_signal", -70.0, -80.0)

    snapshot = tracker.get_all_performance()

    assert len(snapshot) == 2
    assert isinstance(snapshot["normal"], GroupPerformance)
    assert snapshot["normal"].sample_count == 1


def test_reset_single_group(tracker):
    tracker.record("normal", -70.0, -75.0)
    tracker.record("limited_signal", -70.0, -80.0)

    tracker.reset("normal")

    assert "normal" not in tracker.get_sample_counts()
    assert "limited_signal" in tracker.get_sample_counts()


def test_reset_all_groups(tracker):
    tracker.record("normal", -70.0, -75.0)
    tracker.record("limited_signal", -70.0, -80.0)

    tracker.reset()

    assert tracker.get_sample_counts() == {}
    assert tracker.get_all_performance() == {}


@pytest.mark.parametrize(
    "min_samples",
    [
        0,
        -1,
        1.5,
        True,
    ],
)
def test_invalid_minimum_sample_count_is_rejected(min_samples):
    with pytest.raises(ValueError):
        GroupPerformanceTracker(min_samples=min_samples)


def test_invalid_snapshot_threshold_is_rejected(tracker):
    tracker.record("normal", -70.0, -75.0)

    with pytest.raises(ValueError):
        tracker.get_group_signal_losses(min_samples=0)


def test_tracker_uses_incremental_mean_for_many_samples(tracker):
    for _ in range(1000):
        tracker.record("normal", -70.0, -75.0)

    result = tracker.get_group_performance("normal")

    assert result.sample_count == 1000
    assert result.mean_signal_loss_db == pytest.approx(5.0)
