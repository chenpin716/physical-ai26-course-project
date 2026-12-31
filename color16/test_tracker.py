import numpy as np
import pytest

from color16.controller import Episode, Item, frame
from color16.overlay import CYAN, slot_mask
from tracker import Candidate, RGBTracker, masks_for_cue

SHAPE = (64, 80)


def disk(color, x, y=20, radius=2):
    yy, xx = np.ogrid[: SHAPE[0], : SHAPE[1]]
    return Candidate(color, (xx - x) ** 2 + (yy - y) ** 2 <= radius**2)


def ids_at_x(visible):
    return {observation.x: uid for uid, observation in visible.items()}


def test_initial_and_later_order_do_not_change_ids():
    trackers = [RGBTracker(SHAPE), RGBTracker(SHAPE)]
    start = [disk("orange", x) for x in (10, 25, 40, 55)]
    first = trackers[0].update(start)
    assert len(first) == 4
    assert ids_at_x(first) == ids_at_x(trackers[1].update(reversed(start)))
    moved = [disk("orange", x) for x in (12, 24, 42, 53)]
    expected = dict(zip((12, 24, 42, 53), ids_at_x(first).values()))
    assert ids_at_x(trackers[0].update(moved)) == expected
    assert ids_at_x(trackers[1].update(moved[1:] + moved[:1])) == expected


@pytest.mark.parametrize("max_step_px", [8, 20])
def test_assignment_uses_all_tracks_instead_of_claiming_the_nearest_candidate(max_step_px):
    tracker = RGBTracker(SHAPE, max_step_px=max_step_px)
    starts = ids_at_x(tracker.update([disk("white", 15), disk("white", 25)]))
    moved = tracker.update([disk("white", 21), disk("white", 8)])
    assert ids_at_x(moved) == {8: starts[15], 21: starts[25]}


def test_missing_uid_and_mask_are_withheld_until_a_short_reappearance():
    tracker = RGBTracker(SHAPE, max_missed=2)
    starts = ids_at_x(tracker.update([disk("white", 15), disk("white", 45)]))
    for _ in range(2):
        assert set(tracker.update([disk("white", 46)])) == {starts[45]}
    recovered = tracker.update([disk("white", 16), disk("white", 46)])
    assert ids_at_x(recovered) == {16: starts[15], 46: starts[45]}
    for _ in range(3):
        assert tracker.update([]) == {}
    assert set(tracker.update([disk("white", 16)])).isdisjoint(starts.values())


def test_near_ties_withhold_affected_ids_and_keep_independent_match():
    tracker = RGBTracker(SHAPE, ambiguity_px=3)
    starts = ids_at_x(tracker.update([disk("orange", x) for x in (15, 25, 50)]))
    almost_tied = [disk("orange", 20, 16), disk("orange", 21, 24), disk("orange", 51)]
    assert set(tracker.update(almost_tied)) == {starts[50]}
    recovered = tracker.update([disk("orange", x) for x in (25, 15, 51)])
    assert ids_at_x(recovered) == {15: starts[15], 25: starts[25], 51: starts[50]}


def test_single_candidate_equidistant_between_tracks_is_not_a_birth_or_match():
    tracker = RGBTracker(SHAPE)
    tracker.update([disk("white", 15), disk("white", 25)])
    assert tracker.update([disk("white", 20)]) == {}


def test_overlapping_candidates_in_any_color_are_withheld():
    tracker = RGBTracker(SHAPE)
    assert tracker.update([disk("white", 15), disk("gray", 17)]) == {}
    visible = tracker.update([disk("white", 15), disk("gray", 23)])
    by_color = {observation.color: uid for uid, observation in visible.items()}
    assert set(by_color) == {"white", "gray"}
    assert tracker.update([disk("gray", 18), disk("white", 15)]) == {}
    restored = tracker.update([disk("gray", 23), disk("white", 15)])
    assert {observation.color: uid for uid, observation in restored.items()} == by_color


def test_merged_or_partial_masks_do_not_update_track_geometry():
    tracker = RGBTracker(SHAPE)
    starts = ids_at_x(tracker.update([disk("black", 15), disk("black", 22)]))
    merged_mask = np.zeros(SHAPE, dtype=bool)
    merged_mask[20, 9:24] = True
    # This mask is closer to the first anchor and has a comparable area, but spans both.
    assert tracker.update([Candidate("black", merged_mask)]) == {}
    assert tracker.update([disk("black", 15, radius=1)]) == {}
    recovered = tracker.update([disk("black", 22), disk("black", 15)])
    assert ids_at_x(recovered) == starts


def test_mask_snapshots_and_invalid_frames_preserve_state():
    tracker = RGBTracker(SHAPE, max_missed=0)
    candidate = disk("white", 15)
    visible = tracker.update([candidate])
    uid, observation = next(iter(visible.items()))
    expected = candidate.mask.copy()
    candidate.mask[:] = False
    assert np.array_equal(observation.mask, expected)
    assert not observation.mask.flags.writeable
    for invalid in (
        candidate,
        Candidate("white", np.zeros(SHAPE, dtype=np.uint8)),
        Candidate("white", np.ones((4, 4), dtype=bool)),
        disk("blue", 15),
    ):
        with pytest.raises(ValueError):
            tracker.update([invalid])
    assert list(tracker.update([disk("white", 16)])) == [uid]


def test_excess_candidates_have_no_color_matches_or_births():
    tracker = RGBTracker(SHAPE)
    initial = tracker.update([disk("white", 15)])
    candidates = [disk("white", x) for x in (15, 27, 39, 51, 63)]
    visible = tracker.update([*candidates, disk("orange", 15, 40)])
    assert {observation.color for observation in visible.values()} == {"orange"}
    assert ids_at_x(tracker.update([disk("white", 15)])) == ids_at_x(initial)


def test_real_controller_uses_current_uid_then_slot_and_placed_bowl():
    tracker = RGBTracker(SHAPE)
    visible = tracker.update([disk("gray", 20, radius=5), disk("gray", 46, radius=5)])
    ids = ids_at_x(visible)
    episode = Episode(
        [Item(ids[20], "gray", 7.0, 2.95), Item(ids[46], "gray", 7.0, 2.95, level=1)]
    )
    front = np.zeros((*SHAPE, 3), dtype=np.uint8)
    cue = episode.cue()
    assert cue.uid == cue.target == ids[46]
    assert np.array_equal(frame(front, cue, masks_for_cue(cue, visible))[20, 51], CYAN)

    absent = tracker.update([disk("gray", 20, radius=5)])
    assert masks_for_cue(cue, absent) == {}
    with pytest.raises(ValueError, match="missing target"):
        frame(front, cue, masks_for_cue(cue, absent))

    episode.confirm_pick(cue.uid)
    cue = episode.cue()
    slot = slot_mask(SHAPE, (46, 41), 4)
    assert cue.uid == ids[46] and cue.target == cue.slot
    assert masks_for_cue(cue, absent) == {}
    assert masks_for_cue(cue, visible, {cue.slot: slot})[cue.slot] is slot
    for y in (28, 36, 41):
        visible = tracker.update([disk("gray", 20, radius=5), disk("gray", 46, y, 5)])
    episode.confirm_place(cue.uid, cue.slot, cue.level, True)
    episode.confirm_pick(episode.cue().uid)
    stacked = episode.cue()
    assert stacked.uid == ids[20] and stacked.target == ids[46]
    masks = masks_for_cue(stacked, visible)
    assert masks[stacked.target] is visible[ids[46]].mask
    assert np.array_equal(frame(front, stacked, masks)[41, 51], CYAN)
    assert masks_for_cue(stacked, absent) == {}
