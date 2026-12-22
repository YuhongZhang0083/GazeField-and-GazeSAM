"""
Mac <-> iPhone control link over the USB-C cable.

The iPhone runs the HeadPoseDistance app, which is the *session master*: the
operator presses Start/Stop there, and the glasses follow. iOS gives a
third-party app no way to reach the Aria SDK, so the Mac relays: it holds a TCP
connection to a listener inside the app and executes the commands against
`aria.sdk`.

Transport is **usbmux**, the multiplexer Apple already runs on every Mac with
Xcode / Apple Mobile Device support (`/var/run/usbmuxd`) -- the same channel
Xcode uses to talk to an attached device. Speaking its plist protocol directly
keeps this module pure standard library: no libimobiledevice, no `brew install`,
no Wi-Fi, and nothing to configure on a lab machine.

Consequence of using the cable: usbmux only dials *into* the phone, so the Mac
is the TCP client and the phone is the TCP server, even though the phone drives
the session. The Mac redials until the app answers.

Wire format once connected: UTF-8 line-delimited JSON, one object per '\\n'.
See PROTOCOL.md for the message vocabulary.
"""

from __future__ import annotations

import json
import plistlib
import queue
import socket
import struct
import threading
import time
from typing import Any, Callable, Optional

USBMUXD_SOCKET = "/var/run/usbmuxd"

# usbmux header: length, version, message type, tag (little-endian uint32 x4).
_HEADER = struct.Struct("<IIII")
_VERSION_PLIST = 1
_TYPE_PLIST = 8

# usbmux "Result" codes.
_RESULT_OK = 0
_RESULT_BAD_COMMAND = 1
_RESULT_BAD_DEVICE = 2
_RESULT_CONNECTION_REFUSED = 3
_RESULT_TEXT = {
    _RESULT_BAD_COMMAND: "bad command",
    _RESULT_BAD_DEVICE: "device not connected",
    _RESULT_CONNECTION_REFUSED: "port refused (is the app in the foreground?)",
    5: "bad version",
}

# Default TCP port the iPhone app listens on. Must match PhoneLinkServer.swift.
DEFAULT_PORT = 51703

PROTOCOL_VERSION = 1


class UsbmuxError(RuntimeError):
    """usbmuxd refused a request, or is not reachable."""


# --------------------------------------------------------------------------- #
# usbmux plist protocol
# --------------------------------------------------------------------------- #
def _send_plist(sock: socket.socket, payload: dict, tag: int) -> None:
    body = plistlib.dumps(payload)
    sock.sendall(_HEADER.pack(len(body) + _HEADER.size, _VERSION_PLIST,
                              _TYPE_PLIST, tag) + body)


def _recv_exactly(sock: socket.socket, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise UsbmuxError("usbmuxd closed the connection unexpectedly")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_plist(sock: socket.socket) -> dict:
    length, _version, _msgtype, _tag = _HEADER.unpack(
        _recv_exactly(sock, _HEADER.size))
    if length < _HEADER.size:
        raise UsbmuxError(f"nonsensical usbmux frame length {length}")
    return plistlib.loads(_recv_exactly(sock, length - _HEADER.size))


def _open_usbmuxd(timeout: float) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(USBMUXD_SOCKET)
    except OSError as exc:
        sock.close()
        raise UsbmuxError(
            f"cannot reach usbmuxd at {USBMUXD_SOCKET}: {exc}. It ships with "
            "macOS/Xcode device support -- plug in an iPhone and make sure "
            "Finder sees it.") from exc
    return sock


def _request_fields(extra: dict) -> dict:
    fields = {
        "ClientVersionString": "aria-gaze-capture phone_link",
        "ProgName": "aria_dual_stream",
        "kLibUSBMuxVersion": 3,
    }
    fields.update(extra)
    return fields


def list_devices(timeout: float = 2.0) -> list[dict]:
    """Return the attached devices usbmuxd knows about, USB ones first."""
    sock = _open_usbmuxd(timeout)
    try:
        _send_plist(sock, _request_fields({"MessageType": "ListDevices"}), tag=1)
        reply = _recv_plist(sock)
    finally:
        sock.close()

    devices = []
    for entry in reply.get("DeviceList", []):
        props = entry.get("Properties", {})
        devices.append({
            "device_id": entry.get("DeviceID"),
            "serial": props.get("SerialNumber"),
            "connection": props.get("ConnectionType"),
        })
    devices.sort(key=lambda d: d["connection"] != "USB")
    return devices


def connect_device_port(device_id: int, port: int,
                        timeout: float = 5.0) -> socket.socket:
    """
    Dial a TCP port *on the phone* through the USB cable.

    On success the returned socket is a raw byte pipe to that port -- the
    usbmux framing is only used for the handshake.
    """
    sock = _open_usbmuxd(timeout)
    try:
        # usbmux wants the port in network byte order inside a host-order field.
        swapped = ((port << 8) & 0xFF00) | (port >> 8)
        _send_plist(sock, _request_fields({
            "MessageType": "Connect",
            "DeviceID": int(device_id),
            "PortNumber": swapped,
        }), tag=2)
        reply = _recv_plist(sock)
    except Exception:
        sock.close()
        raise

    number = reply.get("Number")
    if number != _RESULT_OK:
        sock.close()
        raise UsbmuxError(
            f"usbmux refused port {port}: "
            f"{_RESULT_TEXT.get(number, f'result {number}')}")
    return sock


# --------------------------------------------------------------------------- #
# Line-delimited JSON link
# --------------------------------------------------------------------------- #
class PhoneLink:
    """
    Background reader that keeps a link to the phone app alive.

    Threading contract, which matters because the Aria SDK is driven from the
    capture script's single main loop:

    * `ping` is answered **inline on the reader thread**. Round-trip time is
      what pins the two clocks together, so it must not sit behind a frame's
      worth of main-loop latency.
    * every other command is pushed onto a queue and returned by `poll()`, so
      the main loop makes all SDK calls itself.

    `send()` is safe from any thread.
    """

    def __init__(self, port: int = DEFAULT_PORT,
                 on_state_change: Optional[Callable[[bool], None]] = None,
                 retry_interval: float = 1.0):
        self.port = port
        self.retry_interval = retry_interval
        self._on_state_change = on_state_change
        self._commands: "queue.Queue[dict]" = queue.Queue()
        self._sock: Optional[socket.socket] = None
        self._send_lock = threading.Lock()
        self._stop = threading.Event()
        self._connected = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_error: Optional[str] = None

    # -- lifecycle --
    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="phone-link",
                                        daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._drop_socket()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    # -- main-loop interface --
    def poll(self) -> list[dict]:
        """Drain commands received since the last call. Never blocks."""
        drained = []
        while True:
            try:
                drained.append(self._commands.get_nowait())
            except queue.Empty:
                return drained

    def send(self, message: dict) -> bool:
        """Send one JSON object. False if the link is down or the write fails."""
        sock = self._sock
        if sock is None:
            return False
        payload = (json.dumps({"v": PROTOCOL_VERSION, **message}) + "\n").encode()
        try:
            with self._send_lock:
                sock.sendall(payload)
            return True
        except OSError as exc:
            self._note_error(f"send failed: {exc}")
            self._drop_socket()
            return False

    def reply(self, command: dict, ok: bool, **fields: Any) -> bool:
        """Acknowledge a command, echoing its sequence number."""
        return self.send({"type": "ack", "seq": command.get("seq"),
                          "ok": ok, "host_unix_s": time.time(), **fields})

    # -- internals --
    def _run(self) -> None:
        while not self._stop.is_set():
            sock = self._dial()
            if sock is None:
                self._stop.wait(self.retry_interval)
                continue
            self._sock = sock
            self._set_connected(True)
            try:
                self._read_loop(sock)
            except Exception as exc:                              # noqa: BLE001
                # A shutdown closes the socket under the blocking recv; that
                # error is expected and must not look like a cable fault.
                if not self._stop.is_set():
                    self._note_error(str(exc))
            finally:
                self._drop_socket()
                if not self._stop.is_set():
                    self._stop.wait(self.retry_interval)

    def _dial(self) -> Optional[socket.socket]:
        try:
            devices = [d for d in list_devices() if d["connection"] == "USB"]
        except UsbmuxError as exc:
            self._note_error(str(exc))
            return None
        if not devices:
            self._note_error("no iPhone attached over USB")
            return None
        try:
            sock = connect_device_port(devices[0]["device_id"], self.port)
        except UsbmuxError as exc:
            # The usual case: cable fine, app not in the foreground yet.
            self._note_error(str(exc))
            return None
        sock.settimeout(None)
        self._last_error = None
        return sock

    def _read_loop(self, sock: socket.socket) -> None:
        buffer = b""
        while not self._stop.is_set():
            chunk = sock.recv(4096)
            if not chunk:
                raise ConnectionError("phone closed the link")
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                self._handle_line(line)

    def _handle_line(self, line: bytes) -> None:
        text = line.strip()
        if not text:
            return
        try:
            message = json.loads(text)
        except json.JSONDecodeError:
            self._note_error(f"unparseable line: {text[:120]!r}")
            return
        if not isinstance(message, dict):
            return

        # Answer clock-sync probes here; anything else is the main loop's job.
        if message.get("type") == "ping":
            self.send({"type": "pong", "seq": message.get("seq"),
                       "host_unix_s": time.time()})
            return
        self._commands.put(message)

    def _set_connected(self, value: bool) -> None:
        was = self._connected.is_set()
        if value:
            self._connected.set()
        else:
            self._connected.clear()
        if was != value and self._on_state_change is not None:
            try:
                self._on_state_change(value)
            except Exception:                                     # noqa: BLE001
                pass

    def _drop_socket(self) -> None:
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        self._set_connected(False)

    def _note_error(self, message: str) -> None:
        if message != self._last_error:
            self._last_error = message
            print(f"[link] {message}")
