import gc

import pytest

from aitwin import field_aria

tk = pytest.importorskip("tkinter")
setup = pytest.importorskip("aitwin.field_setup_ui")


@pytest.fixture(scope="module")
def display():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"A Tk display is required to test field setup: {exc}")
    root.withdraw()
    yield root
    root.destroy()
    gc.collect()


@pytest.fixture
def configured(display):
    window = tk.Toplevel(display)
    window.geometry("680x475+0+0")
    window.attributes("-alpha", 0)
    prepared, events = [], []

    def mark_reaction(value):
        events.append(value)
        return True

    panel = setup.FieldSetupPanel(
        window,
        prepared.append,
        lambda: events.append("stop"),
        lambda: events.append("discard"),
        on_begin=lambda: events.append("begin"),
        on_reconnect=lambda: events.append("reconnect"),
        on_reaction=mark_reaction,
    )
    panel.pack(fill="both", expand=True)
    try:
        yield panel, window, prepared, events
    finally:
        window.destroy()
        gc.collect()


def test_prepare_never_starts_sampling_and_owner_controls_follow_phases(configured):
    panel, _, prepared, events = configured
    panel.mode.set("Camera and microphone")
    panel.camera.set("2")
    panel.microphone.set("4")
    panel.recover.set(True)
    panel.episodes.set(True)
    panel.audio_memory.set(True)
    panel.visual_memory.set(True)
    panel.start_button.invoke()
    panel.prepare_button.invoke()
    (args,) = prepared
    assert args.mode == "paired" and args.camera_index == 2 and args.microphone_index == 4
    assert args.episodes and args.audio_memory and args.visual_memory and args.recover_devices
    assert args.bystander_control and args.use == [] and not events

    panel.set_state("preparing")
    panel.start_button.invoke()
    assert not events and panel.discard_button.instate(["!disabled"])
    panel.set_state("ready")
    assert "public stop control" in panel.message.get()
    panel.start_button.invoke()
    assert events == ["begin"]

    panel.set_state("capturing")
    panel.show_progress("Slot 3/6 completed.", completed=3, total=6)
    assert "Slot 3/6" in panel.message.get() and "Elapsed" in panel.elapsed.get()
    assert int(float(panel.progress["value"])) == 3
    assert int(float(panel.progress["maximum"])) == 6
    panel.stop_button.invoke()

    panel.set_state("reconnect")
    panel.reconnect_button.invoke()
    panel.discard_button.invoke()
    assert events == ["begin", "stop", "reconnect", "discard"]

    panel.set_state("review")
    panel.show_progress("late capture status")
    assert "late" not in panel.message.get() and not panel.elapsed.get()


def test_disabled_camera_mode_values_never_change_the_session(configured):
    panel, _, prepared, _ = configured
    panel.microphone.set("invalid old microphone index")
    panel.clip.set("invalid old audio duration")
    panel.audio_memory.set(True)
    panel.prepare_button.invoke()
    (args,) = prepared
    assert args.mode == "image" and args.microphone_index is None and not args.audio_memory


def test_configuration_validates_replay_and_clears_identifying_inputs(configured, tmp_path):
    panel, _, prepared, events = configured
    panel.source.set(setup.REPLAY)
    panel.prepare_button.invoke()
    assert "Choose a local VRS recording" in panel.message.get() and not prepared
    recording = tmp_path / "synthetic walk with spaces.vrs"
    recording.touch()
    panel.recording.set(str(recording))
    panel.replay_origin.set("2026-01-07T12:00:00Z")
    panel.replay_rate.set("16000")
    panel.replay_channel.set("7")
    panel.recover.set(True)
    assert not panel.gaze_memory.get()
    panel.gaze_memory_button.invoke()
    panel.prepare_button.invoke()
    (args,) = prepared
    aria = field_aria.source_from_args(args)
    assert (aria.replay, aria.rate, aria.channel) == (recording.resolve(), 16000, 7)
    assert aria.anchor.isoformat() == "2026-01-07T12:00:00+00:00"
    assert aria.gaze_memory
    assert args.mode == "paired" and not args.recover_devices and not events

    panel.source.set(setup.GLASSES)
    assert not panel.gaze_memory.get()
    panel.serial.set("fixture-device")
    panel.profile.set("fixture profile")
    panel.certificate.set("synthetic certificate")
    panel.glasses_rate.set("48000")
    panel.live_origin.set("2026-01-02T10:00:00+02:00")
    panel.live_counter.set("72000")
    panel.prepare_button.invoke()
    glasses = field_aria.source_from_args(prepared[1])
    assert (glasses.serial, glasses.profile, glasses.cert_name) == (
        "fixture-device",
        "fixture profile",
        "synthetic certificate",
    )
    assert glasses.anchor.isoformat() == "2026-01-02T08:00:00+00:00"
    assert glasses.anchor_ns == 72000 and not events

    panel.clear()
    assert panel.source.get() == setup.LOCAL and panel.bystander.get()
    assert not any(var.get() for var in (panel.recording, panel.serial, panel.certificate))


def test_only_a_ready_live_worker_accepts_an_explicit_owner_reaction(configured, monkeypatch):
    panel, window, _, events = configured
    positive = panel.reaction_buttons["positive"]
    for phase in ("idle", "preparing", "ready", "reconnect", "stopping", "review"):
        panel.set_state(phase)
        panel.set_reaction_available(True)
        window.update()
        positive.invoke()
        assert not positive.winfo_ismapped() and not events

    panel.set_state("capturing")
    positive.invoke()
    assert not events
    panel.set_reaction_available(True)
    window.update()
    positive.invoke()
    assert events == ["positive"] and panel.reaction_feedback.get() == "Positive marked."
    panel.show_progress("Slot 3/6 completed.", completed=3, total=6)
    assert panel.reaction_feedback.get() == "Positive marked."

    monkeypatch.setattr(panel, "_on_reaction", lambda _: False)
    panel.reaction_buttons["negative"].invoke()
    assert panel.reaction_feedback.get() == "Reaction mark unavailable."
    panel.set_state("reconnect")
    panel.set_state("capturing")
    window.update()
    positive.invoke()
    assert events == ["positive"] and not panel.reaction_feedback.get()
    panel.source.set(setup.REPLAY)
    panel.set_reaction_available(True)
    window.update()
    positive.invoke()
    assert not positive.winfo_ismapped() and events == ["positive"]


def test_reaction_shortcut_is_limited_to_the_visible_owner_setup(configured):
    panel, window, _, events = configured
    panel.set_state("capturing")
    panel.set_reaction_available(True)
    window.update()
    panel.stop_button.focus_force()
    window.update()
    panel.stop_button.event_generate("<KeyPress-2>")
    assert events == ["neutral"]
    outside = tk.Button(window, text="Other owner view")
    outside.place(x=5, y=5)
    window.update()
    outside.focus_force()
    window.update()
    outside.event_generate("<KeyPress-3>")
    assert events == ["neutral"]

    panel.pack_forget()
    window.update()
    panel.reaction_buttons["negative"].invoke()
    panel.stop_button.event_generate("<KeyPress-3>")
    assert events == ["neutral"] and not panel.reaction_feedback.get()


@pytest.mark.parametrize("source", [setup.LOCAL, setup.REPLAY, setup.GLASSES])
def test_setup_visible_at_minimum_workspace_size(configured, source):
    panel, window, _, _ = configured
    panel.source.set(source)
    panel.set_state("ready", "Place the public stop control where others can reach it.")
    window.update()
    assert panel.start_button.winfo_ismapped()
    assert panel.progress.winfo_ismapped()
    gaze = panel.gaze_memory_button
    assert bool(gaze.winfo_ismapped()) == (source != setup.LOCAL)
    if source != setup.LOCAL:
        assert gaze.winfo_width() == gaze.winfo_reqwidth()
        assert (
            gaze.winfo_rootx() + gaze.winfo_width() <= window.winfo_rootx() + window.winfo_width()
        )
    bottom = panel.progress.winfo_rooty() + panel.progress.winfo_height()
    right = panel.start_button.winfo_rootx() + panel.start_button.winfo_width()
    assert bottom <= window.winfo_rooty() + window.winfo_height()
    assert right <= window.winfo_rootx() + window.winfo_width()
    if source != setup.REPLAY:
        panel.set_state("capturing")
        panel.set_reaction_available(True)
        window.update()
        negative = panel.reaction_buttons["negative"]
        negative.invoke()
        window.update()
        assert negative.winfo_ismapped()
        assert (
            negative.winfo_rooty() + negative.winfo_height()
            <= window.winfo_rooty() + window.winfo_height()
        )
        assert (
            negative.winfo_rootx() + negative.winfo_width()
            <= window.winfo_rootx() + window.winfo_width()
        )
    if source == setup.LOCAL:
        panel.set_state("reconnect")
        window.update()
        right = panel.reconnect_button.winfo_rootx() + panel.reconnect_button.winfo_width()
        assert panel.reconnect_button.winfo_ismapped()
        assert right <= window.winfo_rootx() + window.winfo_width()
