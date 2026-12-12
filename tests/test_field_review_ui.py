import gc
from copy import deepcopy

import pytest
from PIL import Image

from aitwin import capture
from aitwin.visual_memory import GAZE_VISUAL_MEMORY, encode_visual

tk = pytest.importorskip("tkinter")
field_review_ui = pytest.importorskip("aitwin.field_review_ui")


@pytest.fixture(scope="module")
def display():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"A Tk display is required for field review checks: {exc}")
    root.withdraw()
    yield root
    root.destroy()
    gc.collect()


@pytest.fixture
def review(display):
    root = tk.Toplevel(display)
    root.withdraw()
    events = []
    status = tk.StringVar(root)
    panel = field_review_ui.FieldReviewPanel(
        root, lambda *decision: events.append(decision), status
    )
    panel.pack(expand=True, fill="both")
    try:
        yield panel, status, events
    finally:
        panel.clear()
        root.destroy()
        gc.collect()


def _draft():
    return capture.observation(
        "Synthetic private caption",
        modality="episode",
        occurred_at="2026-01-01T12:00:00+00:00",
        tags=["transient tag"],
        features={
            "aria_coverage_us": 100_000,
            "aria_wall_time_basis": "recording_rgb_anchor",
            "aria_wall_time_uncertainty_us": 0,
            "audio_memory": {"version": 1, "bands": [0, 20, 0, 0, 0, 0]},
            "episode": {
                "description_line_slots": [[1]],
                "max_distance_from_representative": {"audio_cosine": 0.1, "visual": 0.2},
                "boundary": {"distances": {"audio_cosine": 0.3}},
            },
        },
        encoder="field-test",
    )


def _contents(widget):
    return widget.get("1.0", "end-1c")


def test_save_reviews_a_copy_and_emits_an_explicit_owner_decision(review):
    panel, _, events = review
    draft = _draft()
    original = deepcopy(draft)
    panel.present(draft, slots=(1, 2))
    assert not any(flag.get() for flag in panel.permissions.values())
    assert _contents(panel.description) == draft["description"]
    assert "160 to 320 Hz" in panel.sound.cget("text")
    panel.description.delete("1.0", "end")
    panel.description.insert("1.0", "Owner description")
    panel.tags.insert("1.0", "walk\n")
    panel.reaction.set("negative")
    panel.permissions["recall"].set(True)
    panel.remove_sound_button.invoke()
    assert "audio_memory" not in _contents(panel.features)
    assert panel.remove_sound_button.instate(["disabled"])
    panel.save_button.invoke()

    [(action, edited)] = events
    assert action == "save" and draft == original
    assert edited["description"] == "Owner description"
    assert edited["tags"] == ["walk", "transient tag"]
    assert edited["reaction"] == "negative" and edited["uses"] == ["recall"]
    assert edited["encoder"] == original["encoder"]
    episode = edited["features"]["episode"]
    assert episode["description_line_slots"] == []
    assert episode["max_distance_from_representative"] == {"visual": 0.2}
    assert episode["boundary"]["distances"] == {}
    assert panel._draft is None and not _contents(panel.description)


def test_split_carries_current_permissions_and_redaction(review):
    panel, _, events = review
    draft = _draft()
    slots = {2: capture.observation("First sample"), 8: capture.observation("Split sample")}
    panel.present(draft, slots=slots)
    assert panel.split_sample.get() == "Sample 9"
    assert _contents(panel.source) == "Split sample"
    panel.clear_features_button.invoke()
    panel.permissions["create"].set(True)
    panel.split_button.invoke()

    [(action, (split, reviewed))] = events
    assert action == "split" and split == 8
    assert reviewed["uses"] == ["create"]
    assert reviewed["features"] == capture.capture_timing(draft["features"])
    assert panel.split_sample.get() == "" and _contents(panel.source) == ""


def test_gaze_region_summary_and_selective_removal_in_field_review(review):
    panel, _, decisions = review
    draft = _draft()
    draft["features"][GAZE_VISUAL_MEMORY] = encode_visual(Image.new("RGB", (8, 8), "blue"))
    glance_checks = []

    def disclose(render):
        glance_checks.append(True)
        render()
        return True

    panel.present(draft, disclose=disclose)
    assert "Wearer gaze region appearance" in panel.sound.cget("text")
    assert "blue" in panel.sound.cget("text").lower()
    assert GAZE_VISUAL_MEMORY not in _contents(panel.features)
    panel.remove_gaze_button.invoke()
    assert glance_checks == [True]
    assert "Wearer gaze region appearance" not in panel.sound.cget("text")
    assert "160 to 320 Hz" in panel.sound.cget("text")
    assert panel.remove_gaze_button.instate(["disabled"])
    panel.save_button.invoke()

    [(action, saved)] = decisions
    assert action == "save" and saved["uses"] == []
    assert GAZE_VISUAL_MEMORY in draft["features"]
    assert GAZE_VISUAL_MEMORY not in saved["features"]
    assert saved["features"]["audio_memory"] == draft["features"]["audio_memory"]
    assert saved["features"]["aria_coverage_us"] == draft["features"]["aria_coverage_us"]
    assert not panel.sound.cget("text")


def test_veto_clears_private_state_and_disables_all_decisions(review):
    panel, _, events = review
    draft = _draft()
    panel.present(draft, slots={0: draft, 1: draft}, notice="Session private notice")
    panel.permissions["create"].set(True)
    panel.clear()
    for button in (
        panel.save_button,
        panel.discard_button,
        panel.finish_button,
        panel.split_button,
    ):
        button.invoke()
    assert events == [] and panel._draft is None and panel._source_descriptions == {}
    assert all(
        not _contents(widget)
        for widget in (panel.description, panel.tags, panel.features, panel.source)
    )
    assert not panel.notice.get() and not panel.details.get() and not panel.reaction.get()
    assert not panel.sound.cget("text") and not any(
        flag.get() for flag in panel.permissions.values()
    )


def test_invalid_edit_can_be_corrected_and_callback_can_present_the_next_draft(review):
    panel, status, events = review
    next_draft = capture.observation("Next draft")

    def decide(*result):
        events.append(result)
        panel.present(next_draft, slots=(1,))

    panel.on_decision = decide
    panel.present(_draft(), slots=(0,))
    panel.description.delete("1.0", "end")
    panel.save_button.invoke()
    assert not events and "Enter a description" in status.get()
    assert not panel.save_button.instate(["disabled"])
    panel.discard_button.invoke()
    assert events == [("discard", None)]
    assert _contents(panel.description) == "Next draft"


def test_selecting_split_source_rechecks_authority_before_disclosure(review):
    panel, status, events = review
    outcomes = iter((True, False))

    def disclose(render):
        assert _contents(panel.source) == ""
        if next(outcomes):
            render()
            return True
        status.set("Recording protection changed.")
        return False

    slots = {
        0: capture.observation("First sample"),
        1: capture.observation("Second sample"),
        2: capture.observation("Third sample"),
    }
    panel.present(_draft(), slots=slots, disclose=disclose)
    assert _contents(panel.source) == "Second sample"
    panel.split_input.current(1)
    panel._select_source()
    assert _contents(panel.source) == "Third sample"
    panel.split_input.current(0)
    panel._select_source()
    assert _contents(panel.source) == _contents(panel.description) == ""
    assert status.get() == "Recording protection changed." and events == []


@pytest.mark.parametrize("change", [None, "negative", "unspecified", "clear_features"])
def test_live_reaction_requires_review_and_drops_timing_if_changed(review, change):
    panel, _, events = review
    mark = {"value": "positive", "slot": 2, "offset_ms": 250}
    draft = capture.observation(
        "Wooded stream", reaction="positive", features={"field_reaction": mark}
    )
    panel.present(draft, slots=(2,), notice="Synthetic host time notice")
    assert not events and not any(flag.get() for flag in panel.permissions.values())
    assert panel.reaction.get() == "positive"
    assert "Synthetic host time notice" in panel.notice.get()
    assert "Marked during capture for sample 3, 0.250 s" in panel.notice.get()
    assert panel.split_button.instate(["disabled"])

    if change == "clear_features":
        panel.clear_features_button.invoke()
        assert panel.notice.get() == "Synthetic host time notice"
    elif change is not None:
        panel.reaction.set(change)
        assert "Saving the changed reaction clears its capture timing." in panel.notice.get()
    panel.save_button.invoke()

    [(action, saved)] = events
    assert action == "save" and saved["uses"] == []
    assert saved["reaction"] == ("positive" if change in (None, "clear_features") else change)
    assert saved["features"] == ({"field_reaction": mark} if change is None else {})
    assert draft["features"] == {"field_reaction": mark} and not panel.notice.get()
