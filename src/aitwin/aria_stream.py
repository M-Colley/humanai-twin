"""Open bounded Aria Gen 2 callbacks from native replay or authenticated USB."""

import platform
import socket
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from threading import Event, Lock
from time import monotonic

import numpy as np

from . import aria
from .capture import MAX_PIXELS

_PORT = 6768
_HOST = "oatmeal_server"
_RGB_QUEUE = 4
_GAZE_QUEUE = 32
_REPLAY_DRAIN_SECONDS = 0.1


def _sdk():
    try:
        if version("projectaria-client-sdk") != "2.6.0":
            raise ValueError("Use Project Aria Client SDK 2.6.0 for native callback capture.")
        from aria import sdk_gen2
    except (ImportError, OSError) as exc:
        raise ValueError(
            "Install Project Aria Client SDK 2.6.0 on a supported Linux or macOS host."
        ) from exc
    return sdk_gen2


def _image_decoder():
    from aria.image_decoder import ImageDecoder

    return ImageDecoder(hw_accel=platform.system() == "Darwin")


def _readable_rgb(image):
    try:
        if not image.is_valid():
            return False
        rgb = image.to_numpy_array()
        return (
            rgb.ndim == 3
            and rgb.shape[2] == 3
            and rgb.dtype == np.uint8
            and 0 < rgb.shape[0] * rgb.shape[1] <= MAX_PIXELS
        )
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


class _ReplayRgb:
    """Read callback-authorized RGB frames from one unchanged recording."""

    def __init__(self, path):
        self.path = path
        self.stamp = tuple(
            aria._source_stamp(chunk.stat()) for chunk in aria._source_chunks(path)
        )
        create_provider, self.device_time, self.after = aria._sdk()
        self.provider = create_provider(str(path))
        provider = self.provider
        self.stream = (
            provider.get_stream_id_from_label("camera-rgb") if provider is not None else None
        )
        if self.stream is None or provider.get_num_data(self.stream) < 1:
            raise ValueError("The replay needs a nonempty camera-rgb stream.")
        self.first_ns = provider.get_first_time_ns(self.stream, self.device_time)
        if type(self.first_ns) is not int or self.first_ns < 0:
            raise ValueError("The replay needs a valid first RGB device timestamp.")
        aria._require_same_source(path, self.stamp)

    def materialize(self, image, record, decoder):
        timestamp = getattr(record, "capture_timestamp_ns", None)
        if type(timestamp) is not int or timestamp < self.first_ns:
            return None
        if _readable_rgb(image):
            return image
        with suppress(AttributeError, RuntimeError, TypeError, ValueError):
            if image.is_valid() and decoder.decode_image(image, record) and _readable_rgb(image):
                return image
        aria._require_same_source(self.path, self.stamp)
        decoded, metadata = self.provider.get_image_data_by_time_ns(
            self.stream, timestamp, self.device_time, self.after
        )
        aria._require_same_source(self.path, self.stamp)
        actual = getattr(metadata, "capture_timestamp_ns", None)
        if type(actual) is int and actual == timestamp and _readable_rgb(decoded):
            return decoded
        return None


@dataclass(frozen=True)
class _OpenSource:
    first_rgb_ns: int | None
    done: Callable[[], bool]
    callback_error: Event

    def finished(self):
        if self.callback_error.is_set():
            raise RuntimeError("An Aria capture callback failed.")
        return self.done()


class _ReplayLifetime:
    def __init__(self, native, callbacks):
        self.native = native
        self.callbacks = callbacks
        self.stop_attempted = False
        self.stopped = False
        self.eof_at = None

    def stop(self):
        if not self.stop_attempted:
            self.stop_attempted = True
            self.native.stop()
            self.stopped = True
        return self.stopped

    def finished(self):
        if self.eof_at is None:
            if not self.native.is_finished():
                return False
            self.eof_at = monotonic()
        # EOF describes the reader. The SDK can still have RGB or audio callbacks queued.
        if self.callbacks.quiesce(self.eof_at):
            return self.stop()
        return False


class _Callbacks:
    def __init__(self, stop, on_rgb, on_audio, serial, gaze=None):
        self.stop, self.on_rgb, self.on_audio, self.serial = stop, on_rgb, on_audio, serial
        self.gaze_buffer = gaze
        self.enabled = Event()
        self.closed = Event()
        self.error = Event()
        self.decoder = None
        self.replay_rgb = None
        self.progress = Lock()
        self.in_flight = 0
        self.last_completion = float("-inf")

    def active(self, device_id):
        return (
            self.enabled.is_set()
            and not self.closed.is_set()
            and not self.stop.is_set()
            and not self.error.is_set()
            and (self.serial is None or self.serial == device_id)
        )

    def begin(self, device_id):
        if self.replay_rgb is None:
            return self.active(device_id)
        with self.progress:
            if not self.active(device_id):
                return False
            self.in_flight += 1
            return True

    def end(self):
        if self.replay_rgb is not None:
            with self.progress:
                self.in_flight -= 1
                self.last_completion = monotonic()

    def quiesce(self, eof_at):
        with self.progress:
            quiet_since = max(eof_at, self.last_completion)
            if self.in_flight or monotonic() - quiet_since < _REPLAY_DRAIN_SECONDS:
                return False
            self.closed.set()
            return True

    def rgb(self, image, record, device_id=None):
        if self.begin(device_id):
            try:
                if self.replay_rgb is not None:
                    image = self.replay_rgb.materialize(image, record, self.decoder)
                elif not self.decoder.decode_image(image, record):
                    return
                if image is not None and self.active(device_id):
                    self.on_rgb(image, record)
            except Exception:
                self.error.set()
            finally:
                self.end()

    def audio(self, data, record, num_channels, device_id=None):
        if self.begin(device_id):
            try:
                self.on_audio(data, record, num_channels)
            except Exception:
                self.error.set()
            finally:
                self.end()

    def gaze(self, data, device_id=None):
        if self.begin(device_id):
            try:
                self.gaze_buffer.gaze(data)
            except Exception:
                self.error.set()
            finally:
                self.end()

    def calibration(self, data, device_id=None):
        if self.serial is not None:
            # The authenticated handshake can deliver calibration before RGB is enabled.
            if self.serial == device_id and not self.closed.is_set() and not self.stop.is_set():
                self.gaze_buffer.calibration(data)
        elif self.begin(device_id):
            try:
                self.gaze_buffer.calibration(data)
            except Exception:
                self.error.set()
            finally:
                self.end()

    def register(self, sdk):
        # Match the SDK replay example. Live HTTP uses its Python decoder instead.
        handler = sdk.StreamDataInterface(self.replay_rgb is not None)
        handler.set_rgb_queue_size(_RGB_QUEUE)
        if self.serial is None:
            handler.register_rgb_callback(lambda image, record: self.rgb(image, record))
            handler.register_audio_callback(
                lambda data, record, channels: self.audio(data, record, channels)
            )
        else:
            handler.register_rgb_callback(self.rgb)
            handler.register_audio_callback(self.audio)
        if self.gaze_buffer is not None:
            handler.set_eye_gaze_queue_size(_GAZE_QUEUE)
            if self.serial is None:
                handler.register_eye_gaze_callback(lambda data: self.gaze(data))
                handler.register_device_calib_callback(lambda data: self.calibration(data))
            else:
                handler.register_eye_gaze_callback(self.gaze)
                handler.register_device_calib_callback(self.calibration)
        return handler


@contextmanager
def _replay(sdk, source, callbacks, status):
    if type(source.speed) not in (int, float) or source.speed not in (0.0, 1.0):
        raise ValueError("Replay speed must be 0 for unpaced or 1 for real time.")
    path = Path(source.replay).resolve(strict=True)
    if not path.is_file() or path.suffix.casefold() != ".vrs":
        raise ValueError("Choose a local Aria VRS recording for replay.")
    callbacks.replay_rgb = _ReplayRgb(path)
    first = callbacks.replay_rgb.first_ns
    config = sdk.ReplaySourceConfig()
    config.filename = str(path)
    config.speed_multiplier = source.speed
    replay = None
    with ExitStack() as cleanup:
        callbacks.decoder = _image_decoder()
        cleanup.callback(callbacks.decoder.cleanup)
        handler = callbacks.register(sdk)
        cleanup.callback(handler.clear_callbacks)
        try:
            if callbacks.stop.is_set():
                yield _OpenSource(first, callbacks.stop.is_set, callbacks.error)
                return
            callbacks.enabled.set()
            native = sdk.create_replay_source(config, handler)
            if native is None:
                raise ValueError("Project Aria could not open the replay source.")
            replay = _ReplayLifetime(native, callbacks)
            status("replay_started")
            yield _OpenSource(first, replay.finished, callbacks.error)
        finally:
            callbacks.closed.set()
            if replay is not None and replay.stop():
                status("replay_stopped")


def _certificates(cert_name):
    root = Path.home() / ".aria" / "streaming-certs" / "persistent"
    ca, cert, key, name = (
        root / basename
        for basename in (
            "root_ca.pem",
            "subscriber.pem",
            "subscriber-key.pem",
            "publisher-cert-name",
        )
    )
    if not all(path.is_file() for path in (ca, cert, key, name)):
        raise ValueError("Provision the Aria streaming certificates before starting capture.")
    if name.read_text(encoding="ascii").strip() != cert_name:
        raise ValueError(
            "Use the installed Aria streaming certificate name for these host files."
        )
    return ca, cert, key


def _usb_address(ip):
    try:
        family, kind, protocol, _, destination = socket.getaddrinfo(
            ip, _PORT, type=socket.SOCK_DGRAM, flags=socket.AI_NUMERICHOST
        )[0]
        # Connecting a datagram socket selects the interface without sending a datagram.
        with socket.socket(family, kind, protocol) as route:
            route.connect(destination)
            address = route.getsockname()
    except (OSError, IndexError) as exc:
        raise ValueError(
            "The host could not resolve the direct USB route to these glasses."
        ) from exc
    scope = address[3] if family == socket.AF_INET6 else 0
    return f"{address[0]}%{scope}" if scope else address[0]


def _server_config(sdk, address, certificates):
    ca, cert, key = certificates
    config = sdk.HttpServerConfig()
    config.address = address
    config.port = _PORT
    config.mdns_hostname = _HOST
    config.use_ssl = True
    config.ca_root = str(ca)
    certificate = config.certificate
    certificate.cert = str(cert)
    certificate.key = str(key)
    config.certificate = certificate
    return config


def _device_config(sdk, source):
    config = sdk.HttpStreamingConfig()
    config.profile_name = source.profile
    config.streaming_cert_name = source.cert_name
    config.streaming_interface = sdk.StreamingInterface.USB_NCM
    config.keep_streaming_on_disconnection = False
    security = config.security_options
    security.use_ephemeral_certs = False
    config.security_options = security
    advanced = config.advanced_config
    endpoint = advanced.endpoint
    endpoint.url = f"https://{_HOST}.local:{_PORT}"
    endpoint.verify_server_certificates = True
    advanced.endpoint = endpoint
    config.advanced_config = advanced
    return config


def _require_idle(device):
    if device.is_recording() or device.is_streaming():
        raise ValueError("Choose idle glasses. They already have an active recording or stream.")


def _stream_identity(info):
    when, profile, interface = info.start_time_ms, info.profile_name, info.streaming_interface
    if (
        info.is_streaming is True
        and type(when) is int
        and when > 0
        and isinstance(profile, str)
        and profile.strip()
        and isinstance(interface, str)
        and interface.strip()
    ):
        return when, profile, interface
    return None


def _stop_live(device, identity):
    try:
        current = device.get_streaming_info()
        if current.is_streaming is False:
            return "live_stopped"
        if identity is not None and _stream_identity(current) == identity:
            with suppress(OSError, RuntimeError):
                device.stop_streaming()
            if device.get_streaming_info().is_streaming is False:
                return "live_stopped"
    except (OSError, RuntimeError):
        pass
    return "live_stop_unconfirmed"


@contextmanager
def _live(sdk, source, callbacks, status):
    attempted = False
    identity = None
    handlers = []
    handler_lock = Lock()

    def factory():
        with handler_lock:
            if callbacks.closed.is_set() or handlers:
                return sdk.StreamDataInterface(False)
            handler = callbacks.register(sdk)
            handlers.append(handler)
            return handler

    with ExitStack() as cleanup:
        try:
            if not all(
                isinstance(value, str) and value.strip()
                for value in (source.serial, source.profile, source.cert_name)
            ):
                raise ValueError(
                    "Specify the glasses serial, streaming profile and certificate name."
                )
            certificates = _certificates(source.cert_name)
            client = sdk.DeviceClient()
            targets = [
                target
                for target in client.usb_network_devices()
                if target.serial == source.serial
            ]
            if len(targets) != 1 or not targets[0].ip:
                raise ValueError(
                    "Connect the specified glasses by USB and authenticate them first."
                )
            target = targets[0]
            device = client.connect(target)
            cleanup.callback(client.disconnect, device)
            if device.serial() != source.serial:
                raise ValueError("The connected glasses do not match the requested serial.")
            _require_idle(device)
            profiles = device.device_profiles()
            if not any(
                item.name == source.profile and item.type == sdk.ProfileType.STREAMING
                for group in profiles.values()
                for item in group.profiles
            ):
                raise ValueError("Choose a streaming profile installed on these glasses.")
            device.set_streaming_config(_device_config(sdk, source))
            callbacks.decoder = _image_decoder()
            cleanup.callback(callbacks.decoder.cleanup)
            address = _usb_address(target.ip)
            server = sdk.AriaGen2HttpServer(_server_config(sdk, address, certificates), factory)
            cleanup.callback(server.join)
            cleanup.callback(server.stop)
            _require_idle(device)
            if callbacks.stop.is_set():
                yield _OpenSource(None, callbacks.stop.is_set, callbacks.error)
                return
            status("live_starting")
            if callbacks.stop.is_set():
                yield _OpenSource(None, callbacks.stop.is_set, callbacks.error)
                return
            attempted = True
            device.start_streaming(record=False)
            current = _stream_identity(device.get_streaming_info())
            # The SDK's StreamingInfo uses the uppercase interface name from the protocol.
            if current is None or current[1:] != (source.profile, "USB_NCM"):
                raise RuntimeError("The glasses did not confirm the requested stream identity.")
            identity = current
            callbacks.enabled.set()
            status("live_started")
            yield _OpenSource(None, callbacks.stop.is_set, callbacks.error)
        finally:
            with handler_lock:
                callbacks.closed.set()
            # Require the current identity before stopping a stream.
            try:
                status(_stop_live(device, identity) if attempted else "live_not_started")
            finally:
                for handler in handlers:
                    handler.clear_callbacks()


@contextmanager
def open_source(source, *, on_rgb, on_audio, stop, status, gaze=None):
    """Deliver native objects during callbacks. The receiver must copy retained data."""
    callbacks = _Callbacks(
        stop, on_rgb, on_audio, source.serial if source.replay is None else None, gaze
    )
    if stop.is_set():
        if source.replay is None:
            status("live_not_started")
        yield _OpenSource(None, stop.is_set, callbacks.error)
        return
    try:
        sdk = _sdk()
    except ValueError:
        if source.replay is None:
            status("live_not_started")
        raise
    source_context = _replay if source.replay is not None else _live
    with source_context(sdk, source, callbacks, status) as handle:
        yield handle
