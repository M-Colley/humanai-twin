"""Exercise the SDK 2.6.0 transport contract with deterministic driver doubles."""

from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
import pytest

from aitwin import aria_stream


class Handler:
    def __init__(self, decode):
        self.decode = decode
        self.cleared = False

    def set_rgb_queue_size(self, size):
        self.capacity = size

    def register_rgb_callback(self, callback):
        self.rgb = callback

    def register_audio_callback(self, callback):
        self.audio = callback

    def clear_callbacks(self):
        self.cleared = True


class ReplayFrame:
    def __init__(self, *, decoded=False, keyframe=True):
        self.decoded = decoded
        self.keyframe = keyframe
        self.pixels = np.full((4, 8, 3), 121, dtype=np.uint8)

    def is_valid(self):
        return True

    def to_numpy_array(self):
        if not self.decoded:
            raise RuntimeError("Encoded H.265 samples do not expose pixels yet")
        return self.pixels


class Replay:
    def __init__(self, config, handler, events, image):
        self.config = config
        self.handler = handler
        self.events = events
        self.done = False
        self.deliver_pending = None
        self.record = SimpleNamespace(capture_timestamp_ns=100_500_302, camera_id=64)
        handler.rgb(image, self.record)
        handler.audio("pcm", "pcm dates", 3)

    def is_finished(self):
        return self.done

    def stop(self):
        self.events.append("native replay stop")
        if self.deliver_pending is not None:
            self.deliver_pending()


class Device:
    def __init__(self, events):
        self.events = events
        self.recording = self.streaming = self.fail_start = self.stuck_stop = False
        self.start_time_ms = 891
        self.profile_name = "lab-rgb-mic"
        self.streaming_interface = "USB_NCM"

    def serial(self):
        return "A9"

    def is_streaming(self):
        return self.streaming

    def is_recording(self):
        return self.recording

    def get_streaming_info(self):
        return SimpleNamespace(
            is_streaming=self.streaming,
            start_time_ms=self.start_time_ms,
            profile_name=self.profile_name,
            streaming_interface=self.streaming_interface,
        )

    def device_profiles(self):
        profile = SimpleNamespace(name="lab-rgb-mic", type="stream")
        return {"approved": SimpleNamespace(profiles=[profile])}

    def set_streaming_config(self, config):
        self.config = config

    def start_streaming(self, *, record):
        assert record is False
        self.events.append("native live start")
        self.streaming = True
        if self.fail_start:
            raise RuntimeError("Ambiguous native start")

    def stop_streaming(self):
        self.events.append("native live stop")
        if not self.stuck_stop:
            self.streaming = False


class Sdk:
    StreamDataInterface = Handler
    ReplaySourceConfig = SimpleNamespace
    ProfileType = SimpleNamespace(STREAMING="stream")
    StreamingInterface = SimpleNamespace(USB_NCM=object())

    def __init__(self, events):
        self.events = events
        self.device = Device(events)
        self.targets = [SimpleNamespace(serial="A9", ip="169.254.25.40")]
        self.image = ReplayFrame()

    def create_replay_source(self, config, handler):
        self.session = Replay(config, handler, self.events, self.image)
        return self.session

    def DeviceClient(self):
        def connect(target):
            assert target is self.targets[0]
            return self.device

        return SimpleNamespace(
            usb_network_devices=lambda: self.targets,
            connect=connect,
            disconnect=lambda device: self.events.append("disconnect"),
        )

    def HttpServerConfig(self):
        return SimpleNamespace(certificate=SimpleNamespace())

    def HttpStreamingConfig(self):
        return SimpleNamespace(
            advanced_config=SimpleNamespace(endpoint=SimpleNamespace()),
            security_options=SimpleNamespace(),
        )

    def AriaGen2HttpServer(self, config, factory):
        self.server_config = config
        self.handler = factory()
        self.second_connection = factory()
        self.handler.rgb("premature", "time", device_id="A9")
        return SimpleNamespace(
            stop=lambda: self.events.append("server stop"),
            join=lambda: self.events.append("server joined"),
        )


@pytest.fixture
def transport(tmp_path, monkeypatch):
    events, payloads = [], []
    sdk = Sdk(events)
    monkeypatch.setattr(aria_stream, "_sdk", lambda: sdk)
    monkeypatch.setattr(aria_stream, "_usb_address", lambda target: "169.254.25.41")
    sdk.decoded = []
    sdk.provider_calls = []
    sdk.opened = []
    sdk.provider_frames = {}

    def lookup(stream, timestamp, domain, query):
        sdk.provider_calls.append((stream, timestamp, domain, query))
        return sdk.provider_frames.get(timestamp, (None, None))

    def provide(source):
        sdk.opened.append(source)
        return SimpleNamespace(
            get_stream_id_from_label=lambda label: label,
            get_num_data=lambda stream: 3,
            get_first_time_ns=lambda stream, domain: 100_500_302,
            get_image_data_by_time_ns=lookup,
        )

    monkeypatch.setattr(aria_stream.aria, "_sdk", lambda: (provide, "device", "after"))

    def decode(image, record):
        sdk.decoded.append((image, record))
        if isinstance(image, ReplayFrame):
            image.decoded = image.keyframe
            return image.decoded
        return image != "non-keyframe"

    monkeypatch.setattr(
        aria_stream,
        "_image_decoder",
        lambda: SimpleNamespace(
            decode_image=decode, cleanup=lambda: events.append("decoder closed")
        ),
    )
    monkeypatch.setattr(aria_stream.Path, "home", lambda: tmp_path)
    cert_dir = tmp_path / ".aria" / "streaming-certs" / "persistent"
    cert_dir.mkdir(parents=True)
    for name, value in (
        ("root_ca.pem", "ca"),
        ("subscriber.pem", "cert"),
        ("subscriber-key.pem", "key"),
        ("publisher-cert-name", "fixture_tls\n"),
    ):
        (cert_dir / name).write_text(value, encoding="ascii")
    path = tmp_path / "recorded.vrs"
    path.touch()
    source = SimpleNamespace(
        replay=None, speed=0.0, serial="A9", profile="lab-rgb-mic", cert_name="fixture_tls"
    )
    options = {
        "on_rgb": lambda *args: payloads.append(args),
        "on_audio": lambda *args: payloads.append(args),
        "stop": Event(),
        "status": events.append,
    }
    return sdk, path, source, options, events, payloads


def test_native_replay_forwards_same_callbacks_and_real_recording_anchor(transport, monkeypatch):
    sdk, path, source, options, events, payloads = transport
    source.replay = path
    now = [42.0]
    monkeypatch.setattr(aria_stream, "monotonic", lambda: now[0])
    with aria_stream.open_source(source, **options) as replay:
        assert replay.first_rgb_ns == 100_500_302
        assert sdk.session.config.filename == str(path.resolve())
        assert sdk.session.config.speed_multiplier == 0.0
        assert sdk.session.handler.decode and 1 <= sdk.session.handler.capacity <= 8
        assert not replay.finished()
        sdk.session.done = True
        assert not replay.finished()
        now[0] += 1
        assert replay.finished()
    assert sdk.session.handler.cleared
    assert payloads == [(sdk.image, sdk.session.record), ("pcm", "pcm dates", 3)]
    assert sdk.decoded == [(sdk.image, sdk.session.record)]
    assert sdk.opened == [str(path.resolve())] and sdk.provider_calls == []
    assert sdk.image.to_numpy_array().shape == (4, 8, 3)
    assert events == ["replay_started", "native replay stop", "replay_stopped", "decoder closed"]


def test_native_replay_waits_for_callback_quiet_before_native_stop(transport, monkeypatch):
    sdk, path, source, options, events, payloads = transport
    source.replay = path
    now = [42.0]
    monkeypatch.setattr(aria_stream, "monotonic", lambda: now[0])
    pending_rgb = ReplayFrame(decoded=True)
    pending_meta = SimpleNamespace(capture_timestamp_ns=100_600_302)
    with aria_stream.open_source(source, **options) as replay:
        sdk.session.done = True
        assert not replay.finished()
        now[0] = 42.07
        sdk.session.handler.rgb(pending_rgb, pending_meta)
        assert payloads[-1] == (pending_rgb, pending_meta)
        now[0] = 42.12
        assert not replay.finished()
        sdk.session.handler.audio("queued audio", "dates", 3)
        now[0] = 42.2
        assert not replay.finished()
        assert "native replay stop" not in events
        sdk.session.deliver_pending = lambda: sdk.session.handler.audio("too late", "dates", 3)
        now[0] = 42.24
        assert replay.finished()
        assert payloads[-1] == ("queued audio", "dates", 3)
    assert events.count("native replay stop") == 1


@pytest.mark.parametrize("stream", ["rgb", "audio"])
def test_native_replay_does_not_stop_while_a_callback_is_in_flight(
    transport, monkeypatch, stream
):
    sdk, path, source, options, events, payloads = transport
    source.replay = path
    now = [42.0]
    monkeypatch.setattr(aria_stream, "monotonic", lambda: now[0])
    entered, release = Event(), Event()
    pending = (
        (ReplayFrame(decoded=True), SimpleNamespace(capture_timestamp_ns=100_600_302))
        if stream == "rgb"
        else ("pending pcm", "dates", 3)
    )

    def collect(*args):
        if args[0] is pending[0]:
            entered.set()
            release.wait(2.0)
        payloads.append(args)

    options[f"on_{stream}"] = collect
    with aria_stream.open_source(source, **options) as replay:
        worker = Thread(target=getattr(sdk.session.handler, stream), args=pending)
        worker.start()
        try:
            assert entered.wait(1.0)
            sdk.session.done = True
            assert not replay.finished()
            now[0] = 43.0
            assert not replay.finished()
            assert "native replay stop" not in events
        finally:
            release.set()
            worker.join(2.0)
        assert not worker.is_alive()
        assert payloads[-1] == pending
        assert not replay.finished()
        now[0] = 43.2
        assert replay.finished()
    assert events.count("native replay stop") == 1


def test_native_replay_closes_callback_admission_on_early_stop(transport):
    sdk, path, source, options, events, payloads = transport
    source.replay = path
    with aria_stream.open_source(source, **options):
        sdk.session.deliver_pending = lambda: sdk.session.handler.rgb(
            ReplayFrame(decoded=True), SimpleNamespace(capture_timestamp_ns=100_600_302)
        )
    assert events.count("native replay stop") == 1
    assert payloads == [(sdk.image, sdk.session.record), ("pcm", "pcm dates", 3)]


def test_native_replay_reuses_decoded_frames_and_discards_unreadable_frames(transport):
    sdk, path, source, options, _, payloads = transport
    source.replay = path
    sdk.image = ReplayFrame(decoded=True)
    missing = ReplayFrame(keyframe=False)
    with aria_stream.open_source(source, **options):
        sdk.session.handler.rgb(missing, sdk.session.record)
    assert payloads == [(sdk.image, sdk.session.record), ("pcm", "pcm dates", 3)]
    assert sdk.decoded == [(missing, sdk.session.record)]


def test_native_replay_materializes_unreadable_frame_at_exact_callback_time(transport):
    sdk, path, source, options, _, payloads = transport
    source.replay = path
    sdk.image = ReplayFrame(keyframe=False)
    from_vrs = ReplayFrame(decoded=True)
    first_ns = 100_500_302
    provider_record = SimpleNamespace(capture_timestamp_ns=first_ns)
    sdk.provider_frames[first_ns] = from_vrs, provider_record
    with aria_stream.open_source(source, **options) as replay:
        assert replay.first_rgb_ns == first_ns
    assert sdk.opened == [str(path.resolve())]
    assert sdk.provider_calls == [("camera-rgb", first_ns, "device", "after")]
    assert payloads[0] == (from_vrs, sdk.session.record)
    assert payloads[0][1] is not provider_record


def test_native_replay_never_uses_neighbor_or_unverified_rgb_time(transport):
    sdk, path, source, options, _, payloads = transport
    source.replay = path
    sdk.image = ReplayFrame(keyframe=False)
    first_ns = 100_500_302
    sdk.provider_frames[first_ns] = (
        ReplayFrame(decoded=True),
        SimpleNamespace(capture_timestamp_ns=first_ns + 1),
    )
    sdk.provider_frames[first_ns + 1] = (
        ReplayFrame(keyframe=False),
        SimpleNamespace(capture_timestamp_ns=first_ns + 1),
    )
    with aria_stream.open_source(source, **options):
        sdk.session.handler.rgb(
            ReplayFrame(decoded=True), SimpleNamespace(capture_timestamp_ns=str(first_ns))
        )
        sdk.session.handler.rgb(
            ReplayFrame(decoded=True), SimpleNamespace(capture_timestamp_ns=first_ns - 1)
        )
        sdk.session.handler.rgb(
            ReplayFrame(keyframe=False), SimpleNamespace(capture_timestamp_ns=first_ns + 1)
        )
    assert sdk.provider_calls == [
        ("camera-rgb", first_ns, "device", "after"),
        ("camera-rgb", first_ns + 1, "device", "after"),
    ]
    assert payloads == [("pcm", "pcm dates", 3)]


def test_native_replay_stops_before_reading_a_changed_file(transport):
    sdk, path, source, options, _, payloads = transport
    source.replay = path
    with aria_stream.open_source(source, **options) as replay:
        path.write_bytes(b"Changed since replay opened")
        sdk.session.handler.rgb(ReplayFrame(keyframe=False), sdk.session.record)
        with pytest.raises(RuntimeError, match="Aria capture callback failed"):
            replay.finished()
    assert sdk.provider_calls == []
    assert len(payloads) == 2


def test_usb_tls_selected_profile_forwarding_and_confirmed_stop(transport):
    sdk, _, source, options, events, payloads = transport
    with aria_stream.open_source(source, **options) as live:
        assert live.first_rgb_ns is None and not live.finished()
        config = sdk.device.config
        assert config.profile_name == source.profile
        assert config.streaming_cert_name == source.cert_name
        assert config.streaming_interface is sdk.StreamingInterface.USB_NCM
        assert config.advanced_config.endpoint.verify_server_certificates is True
        assert config.advanced_config.endpoint.url == "https://oatmeal_server.local:6768"
        assert not config.security_options.use_ephemeral_certs
        assert not config.keep_streaming_on_disconnection
        assert sdk.server_config.use_ssl and sdk.server_config.address == "169.254.25.41"
        assert sdk.server_config.ca_root.endswith("root_ca.pem")
        assert sdk.server_config.certificate.cert.endswith("subscriber.pem")
        assert sdk.server_config.certificate.key.endswith("subscriber-key.pem")
        assert not sdk.handler.decode
        assert not hasattr(sdk.second_connection, "rgb")
        sdk.handler.rgb("foreign", "time", device_id="B8")
        sdk.handler.rgb("no serial", "time")
        sdk.handler.rgb("non-keyframe", "time", device_id="A9")
        sdk.handler.rgb("rgb", "time", device_id="A9")
        sdk.handler.audio("pcm", "dates", 3, device_id="A9")
        options["stop"].set()
        sdk.handler.rgb("vetoed", "time", device_id="A9")
        assert live.finished()
    sdk.handler.rgb("after close", "time", device_id="A9")
    assert sdk.decoded == [("non-keyframe", "time"), ("rgb", "time")]
    assert payloads == [("rgb", "time"), ("pcm", "dates", 3)]
    assert sdk.handler.cleared
    assert events == [
        "live_starting",
        "native live start",
        "live_started",
        "native live stop",
        "live_stopped",
        "server stop",
        "server joined",
        "decoder closed",
        "disconnect",
    ]


@pytest.mark.parametrize("active", ["recording", "streaming"])
def test_native_capture_leaves_existing_device_activity_alone(transport, active):
    sdk, _, source, options, events, payloads = transport
    setattr(sdk.device, active, True)
    with (
        pytest.raises(ValueError, match="idle glasses"),
        aria_stream.open_source(source, **options),
    ):
        pytest.fail("The existing session must continue unchanged")
    assert getattr(sdk.device, active) is True
    assert events == ["live_not_started", "disconnect"]
    assert not payloads


def test_ambiguous_start_never_closes_an_unowned_stream(transport):
    sdk, _, source, options, events, payloads = transport
    sdk.device.fail_start = True
    with (
        pytest.raises(RuntimeError, match="Ambiguous native start"),
        aria_stream.open_source(source, **options),
    ):
        pytest.fail("An ambiguous startup must abort")
    assert sdk.device.streaming
    assert events == [
        "live_starting",
        "native live start",
        "live_stop_unconfirmed",
        "server stop",
        "server joined",
        "decoder closed",
        "disconnect",
    ]
    assert not payloads


def test_unconfirmed_device_stop_is_distinct_from_host_cleanup(transport):
    sdk, _, source, options, events, _ = transport
    sdk.device.stuck_stop = True
    with aria_stream.open_source(source, **options):
        pass
    assert events[-6:] == [
        "native live stop",
        "live_stop_unconfirmed",
        "server stop",
        "server joined",
        "decoder closed",
        "disconnect",
    ]


@pytest.mark.parametrize(
    "changed",
    [
        {"start_time_ms": 902},
        {"profile_name": "other-profile"},
        {"streaming_interface": "WIFI_STA"},
        {"start_time_ms": None},
        {"streaming": None},
    ],
)
def test_live_leaves_a_replacement_or_uncertain_stream_untouched(transport, changed):
    sdk, _, source, options, events, _ = transport
    with aria_stream.open_source(source, **options):
        for field, value in changed.items():
            setattr(sdk.device, field, value)
    assert "native live stop" not in events
    assert "live_stop_unconfirmed" in events
    assert "live_stopped" not in events


def test_live_accepts_explicit_idle_state_without_sending_stop(transport):
    sdk, _, source, options, events, _ = transport
    with aria_stream.open_source(source, **options):
        sdk.device.streaming = False
    assert "native live stop" not in events
    assert "live_stopped" in events


@pytest.mark.parametrize("start_time_ms, profile_name", [(None, "lab-rgb-mic"), (89, "other")])
def test_live_requires_attributable_stream_before_enabling_callbacks(
    transport, start_time_ms, profile_name
):
    sdk, _, source, options, events, payloads = transport
    sdk.device.start_time_ms = start_time_ms
    sdk.device.profile_name = profile_name
    with (
        pytest.raises(RuntimeError, match="requested stream identity"),
        aria_stream.open_source(source, **options),
    ):
        pytest.fail("A stream with an unverified identity cannot supply images or sound")
    assert "live_started" not in events
    assert "native live stop" not in events
    assert "live_stop_unconfirmed" in events
    assert payloads == []


def test_live_does_not_own_same_profile_wifi_stream_at_startup(transport, monkeypatch):
    sdk, _, source, options, events, payloads = transport
    original_start = sdk.device.start_streaming

    def start_with_takeover(*, record):
        original_start(record=record)
        sdk.device.start_time_ms += 1
        sdk.device.streaming_interface = "WIFI_STA"

    monkeypatch.setattr(sdk.device, "start_streaming", start_with_takeover)
    with (
        pytest.raises(RuntimeError, match="requested stream identity"),
        aria_stream.open_source(source, **options),
    ):
        pytest.fail("A Wi-Fi session cannot authorize the configured USB callbacks")
    assert sdk.device.profile_name == source.profile and sdk.device.streaming
    assert "live_stop_unconfirmed" in events
    assert not {"live_started", "native live stop", "live_stopped"}.intersection(events)
    assert payloads == []


@pytest.mark.parametrize("misconfigured", ["cert_name", "serial", "profile"])
def test_live_requires_matching_existing_credentials_route_and_profile(transport, misconfigured):
    _, _, source, options, events, _ = transport
    setattr(source, misconfigured, "unknown")
    with pytest.raises(ValueError), aria_stream.open_source(source, **options):
        pytest.fail("An unavailable device configuration must not start streaming")
    assert "live_not_started" in events
    assert not {"live_starting", "native live stop"} & set(events)


def test_callback_failure_aborts_replay_without_private_diagnostics(transport):
    sdk, path, source, options, events, payloads = transport
    source.replay = path

    def failed(*args):
        raise ValueError("Private sensor values")

    options["on_rgb"] = failed
    with pytest.raises(RuntimeError, match=r"^An Aria capture callback failed\.$"):
        with aria_stream.open_source(source, **options) as replay:
            replay.finished()
    assert not payloads
    assert sdk.session.handler.cleared
    assert events == ["replay_started", "native replay stop", "replay_stopped", "decoder closed"]
