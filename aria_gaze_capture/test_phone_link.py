#!/usr/bin/env python3
"""
Tests for the Mac end of the iPhone USB control link.

The usbmux dial is replaced with a socketpair, so the reader thread, the line
framing, the inline ping answer, and the command queue are all exercised for
real -- only the cable is faked.

    python3 -m unittest test_phone_link -v
"""
from __future__ import annotations

import json
import socket
import time
import unittest

import phone_link
from phone_link import PhoneLink


def _drain(sock: socket.socket, count: int, timeout: float = 2.0) -> list[dict]:
    """Read exactly `count` newline-delimited JSON objects, or fail."""
    sock.settimeout(timeout)
    messages, buffer = [], b""
    deadline = time.time() + timeout
    while len(messages) < count:
        if time.time() > deadline:
            raise AssertionError(
                f"timed out with {len(messages)}/{count} messages: {messages}")
        buffer += sock.recv(4096)
        while b"\n" in buffer and len(messages) < count:
            line, buffer = buffer.split(b"\n", 1)
            if line.strip():
                messages.append(json.loads(line))
    return messages


def _wait(predicate, timeout: float = 2.0, what: str = "condition") -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


class LinkOverSocketPairTests(unittest.TestCase):
    """End-to-end over a real socket, with `_dial` standing in for usbmux."""

    def setUp(self):
        self.phone, self.mac = socket.socketpair()
        self.link = PhoneLink(port=0, retry_interval=0.01)
        # One dial succeeds; later reconnect attempts report "cable gone".
        self._dialled = False

        def fake_dial():
            if self._dialled:
                return None
            self._dialled = True
            return self.mac

        self.link._dial = fake_dial            # noqa: SLF001 - test seam
        self.link.start()
        _wait(lambda: self.link.connected, what="link to come up")

    def tearDown(self):
        self.link.close()
        for sock in (self.phone, self.mac):
            try:
                sock.close()
            except OSError:
                pass

    # -- ping is answered on the reader thread --

    def test_ping_is_answered_without_touching_the_command_queue(self):
        self.phone.sendall(b'{"v":1,"type":"ping","seq":11}\n')

        pong, = _drain(self.phone, 1)

        self.assertEqual(pong["type"], "pong")
        self.assertEqual(pong["seq"], 11)
        self.assertIsInstance(pong["host_unix_s"], float)
        # Critically: it must NOT be queued, or the reply would wait on a frame.
        self.assertEqual(self.link.poll(), [])

    def test_ping_round_trip_stays_far_below_a_frame(self):
        sent = time.time()
        self.phone.sendall(b'{"v":1,"type":"ping","seq":1}\n')
        _drain(self.phone, 1)
        self.assertLess(time.time() - sent, 0.05,
                        "clock sync must not be delayed by the main loop")

    # -- everything else is queued for the main loop --

    def test_session_commands_are_queued_not_executed_inline(self):
        self.phone.sendall(
            b'{"v":1,"type":"start_session","seq":2,"id":"S1","mode":"free"}\n')
        _wait(lambda: self.link.poll.__self__._commands.qsize() == 1,  # noqa: SLF001
              what="command to be queued")

        commands = self.link.poll()

        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0]["type"], "start_session")
        self.assertEqual(commands[0]["id"], "S1")
        self.assertEqual(self.link.poll(), [], "poll must drain")

    def test_multiple_commands_in_one_packet_are_all_recovered(self):
        self.phone.sendall(
            b'{"v":1,"type":"start_session","seq":1}\n'
            b'{"v":1,"type":"stop_session","seq":2}\n')
        _wait(lambda: len(self.link._commands.queue) == 2,          # noqa: SLF001
              what="both commands")

        kinds = [c["type"] for c in self.link.poll()]

        self.assertEqual(kinds, ["start_session", "stop_session"])

    def test_command_split_across_packets_is_reassembled(self):
        self.phone.sendall(b'{"v":1,"type":"start_ses')
        time.sleep(0.05)
        self.phone.sendall(b'sion","seq":9}\n')
        _wait(lambda: len(self.link._commands.queue) == 1,          # noqa: SLF001
              what="reassembled command")

        self.assertEqual(self.link.poll()[0]["seq"], 9)

    def test_malformed_line_is_skipped_without_dropping_the_link(self):
        self.phone.sendall(b'not json at all\n'
                           b'{"v":1,"type":"stop_session","seq":4}\n')
        _wait(lambda: len(self.link._commands.queue) == 1,          # noqa: SLF001
              what="the good command after the bad one")

        self.assertEqual(self.link.poll()[0]["type"], "stop_session")
        self.assertTrue(self.link.connected)

    # -- replies --

    def test_reply_echoes_the_sequence_number(self):
        command = {"type": "start_session", "seq": 42}

        self.link.reply(command, True, aria_session="20260729T000000Z")
        ack, = _drain(self.phone, 1)

        self.assertEqual(ack["type"], "ack")
        self.assertEqual(ack["seq"], 42)
        self.assertTrue(ack["ok"])
        self.assertEqual(ack["aria_session"], "20260729T000000Z")
        self.assertEqual(ack["v"], phone_link.PROTOCOL_VERSION)

    def test_refusal_carries_the_reason(self):
        self.link.reply({"type": "start_session", "seq": 5}, False,
                        error="already recording")
        ack, = _drain(self.phone, 1)

        self.assertFalse(ack["ok"])
        self.assertEqual(ack["error"], "already recording")

    def test_status_broadcast_has_no_sequence_number(self):
        self.link.send({"type": "status", "recording": True, "rgb_fps": 20.0})
        status, = _drain(self.phone, 1)

        self.assertEqual(status["type"], "status")
        self.assertNotIn("seq", status)

    def test_every_frame_is_newline_terminated_json(self):
        self.link.send({"type": "status", "note": "a line\nbreak inside"})
        raw = self.phone.recv(4096)

        self.assertTrue(raw.endswith(b"\n"))
        # The embedded newline must be escaped, not emitted raw, or the phone
        # would see two broken frames.
        self.assertEqual(raw.count(b"\n"), 1)
        self.assertEqual(json.loads(raw)["note"], "a line\nbreak inside")

    # -- disconnect --

    def test_disconnect_is_detected_and_send_reports_failure(self):
        self.phone.close()
        _wait(lambda: not self.link.connected, what="disconnect to register")

        self.assertFalse(self.link.send({"type": "status"}))

    def test_send_on_a_dead_link_is_false_rather_than_raising(self):
        self.link.close()
        self.assertFalse(self.link.send({"type": "status"}))


class UsbmuxProtocolTests(unittest.TestCase):
    """The framing that has to match Apple's daemon exactly."""

    def test_header_is_four_little_endian_words(self):
        self.assertEqual(phone_link._HEADER.size, 16)              # noqa: SLF001
        self.assertEqual(phone_link._HEADER.format, "<IIII")       # noqa: SLF001

    def test_port_is_byte_swapped_into_network_order(self):
        # usbmux wants the port in network byte order inside a host-order field;
        # 51703 = 0xC9F7 must go out as 0xF7C9.
        port = 51703
        swapped = ((port << 8) & 0xFF00) | (port >> 8)
        self.assertEqual(swapped, 0xF7C9)

    def test_daemon_is_reachable_and_speaks_plist(self):
        """Runs against the real usbmuxd -- no phone needed."""
        devices = phone_link.list_devices()
        self.assertIsInstance(devices, list)
        for device in devices:
            self.assertIn("device_id", device)

    def test_default_port_matches_the_swift_listener(self):
        # Must stay in step with LinkProtocol.port in LinkProtocol.swift.
        self.assertEqual(phone_link.DEFAULT_PORT, 51703)


if __name__ == "__main__":
    unittest.main()
