import XCTest
@testable import HeadPoseDistance

/// Framing and clock-maths tests for the USB relay. These are the parts that
/// must agree byte-for-byte with `aria_gaze_capture/phone_link.py`, so they are
/// tested without a socket.
final class LinkProtocolTests: XCTestCase {

    // MARK: - Framing

    func testEncodedCommandIsOneNewlineTerminatedLine() throws {
        var command = LinkCommand(type: .startSession, seq: 7)
        command.id = "ABC-123"
        command.mode = "freeExploration"

        let data = try LinkCodec.encode(command)

        XCTAssertEqual(data.last, 0x0A, "the frame terminator must be present")
        let body = data.dropLast()
        XCTAssertFalse(body.contains(0x0A),
                       "a bare newline inside the body would split the frame")

        let json = try XCTUnwrap(
            JSONSerialization.jsonObject(with: body) as? [String: Any])
        XCTAssertEqual(json["type"] as? String, "start_session")
        XCTAssertEqual(json["seq"] as? Int, 7)
        XCTAssertEqual(json["id"] as? String, "ABC-123")
        XCTAssertEqual(json["v"] as? Int, LinkProtocol.version)
        XCTAssertNotNil(json["phone_unix_s"], "the Mac stamps this into the manifest")
    }

    func testCommandKeysUseTheSnakeCaseWireNames() throws {
        var command = LinkCommand(type: .startSession, seq: 1)
        command.clockOffsetSeconds = 0.25
        command.clockRTTSeconds = 0.004

        let json = try XCTUnwrap(JSONSerialization.jsonObject(
            with: try LinkCodec.encode(command).dropLast()) as? [String: Any])

        XCTAssertEqual(json["clock_offset_s"] as? Double, 0.25)
        XCTAssertEqual(json["clock_rtt_s"] as? Double, 0.004)
        XCTAssertNil(json["clockOffsetSeconds"], "Python reads snake_case only")
    }

    func testOptionalFieldsAreOmittedWhenUnset() throws {
        let json = try XCTUnwrap(JSONSerialization.jsonObject(
            with: try LinkCodec.encode(LinkCommand(type: .ping, seq: 2)).dropLast())
            as? [String: Any])

        XCTAssertNil(json["id"])
        XCTAssertNil(json["mode"])
        XCTAssertNil(json["clock_offset_s"])
    }

    // MARK: - Stream splitting

    func testSplitReturnsCompleteLinesAndCarriesThePartialTail() {
        let buffer = Data(#"{"type":"a"}"# .utf8)
            + Data("\n".utf8)
            + Data(#"{"type":"b"}"#.utf8)
            + Data("\n".utf8)
            + Data(#"{"type":"par"#.utf8)

        let (lines, remainder) = LinkCodec.split(buffer: buffer)

        XCTAssertEqual(lines.count, 2)
        XCTAssertEqual(String(data: lines[0], encoding: .utf8), #"{"type":"a"}"#)
        XCTAssertEqual(String(data: lines[1], encoding: .utf8), #"{"type":"b"}"#)
        XCTAssertEqual(String(data: remainder, encoding: .utf8), #"{"type":"par"#,
                       "an incomplete frame must survive to the next read")
    }

    /// A TCP read can land mid-object; reassembly must not lose or duplicate.
    func testSplitReassemblesAcrossArbitraryChunkBoundaries() {
        let whole = Data(#"{"type":"status","seq":1}"#.utf8) + Data("\n".utf8)
            + Data(#"{"type":"ack","seq":2}"#.utf8) + Data("\n".utf8)

        for cut in 1..<whole.count {
            var buffer = Data()
            var collected: [Data] = []
            for chunk in [whole.prefix(cut), whole.suffix(from: cut)] {
                buffer.append(chunk)
                let (lines, remainder) = LinkCodec.split(buffer: buffer)
                collected.append(contentsOf: lines)
                buffer = remainder
            }
            XCTAssertEqual(collected.count, 2, "lost a frame when split at \(cut)")
            XCTAssertTrue(buffer.isEmpty, "leftover bytes when split at \(cut)")
        }
    }

    func testSplitToleratesCRLF() {
        let (lines, _) = LinkCodec.split(buffer: Data("{\"a\":1}\r\n".utf8))
        XCTAssertEqual(String(data: lines[0], encoding: .utf8), #"{"a":1}"#)
    }

    func testEmptyLinesDecodeToNilRatherThanCrashing() {
        XCTAssertNil(LinkCodec.decode(line: Data()))
        XCTAssertNil(LinkCodec.decode(line: Data("not json".utf8)))
    }

    // MARK: - Reply decoding

    func testDecodesAnAckFromTheRelay() throws {
        let line = Data(#"""
        {"v":1,"type":"ack","seq":3,"ok":true,"host_unix_s":1770000000.5,"aria_session":"20260729T101112Z"}
        """#.utf8)

        let reply = try XCTUnwrap(LinkCodec.decode(line: line))

        XCTAssertEqual(reply.type, "ack")
        XCTAssertEqual(reply.seq, 3)
        XCTAssertEqual(reply.ok, true)
        XCTAssertEqual(reply.ariaSession, "20260729T101112Z")
        XCTAssertEqual(reply.hostUnixSeconds ?? 0, 1770000000.5, accuracy: 1e-6)
    }

    func testDecodesAStatusBroadcast() throws {
        let line = Data(#"""
        {"v":1,"type":"status","recording":true,"rgb_fps":20.1,"eye_fps":19.8,"rgb_frames":402,"eye_frames":399}
        """#.utf8)

        let reply = try XCTUnwrap(LinkCodec.decode(line: line))

        XCTAssertEqual(reply.recording, true)
        XCTAssertEqual(reply.rgbFPS ?? 0, 20.1, accuracy: 1e-6)
        XCTAssertEqual(reply.eyeFrames, 399)
        XCTAssertNil(reply.seq, "broadcasts are unsolicited")
    }

    /// A newer relay must not be able to kill the link with a field we do not
    /// know about.
    func testUnknownFieldsAndTypesDecodeWithoutFailing() throws {
        let line = Data(#"{"v":1,"type":"future_thing","brand_new":42}"#.utf8)
        let reply = try XCTUnwrap(LinkCodec.decode(line: line))
        XCTAssertEqual(reply.type, "future_thing")
    }

    // MARK: - Clock agreement

    func testOffsetIsRecoveredFromASymmetricRoundTrip() {
        // Phone is 10 s behind the Mac; 4 ms round trip, evenly split.
        let agreement = ClockAgreement(sent: 100.000,
                                       hostReplied: 110.002,
                                       received: 100.004)

        XCTAssertEqual(agreement.offsetSeconds, 10.0, accuracy: 1e-9)
        XCTAssertEqual(agreement.roundTripSeconds, 0.004, accuracy: 1e-9)
        XCTAssertEqual(agreement.uncertaintySeconds, 0.002, accuracy: 1e-9)
    }

    func testOffsetConvertsPhoneTimeToHostTime() {
        // 10 ms round trip, so the pong is taken to have been stamped 5 ms
        // after it was sent: offset = 742.5 - (500 + 0.005) = 242.495.
        let agreement = ClockAgreement(sent: 500, hostReplied: 742.5, received: 500.010)
        XCTAssertEqual(agreement.offsetSeconds, 242.495, accuracy: 1e-9)

        // host ≈ phone + offset, which is how session.json documents it.
        let phoneSampleTime = 512.25
        XCTAssertEqual(phoneSampleTime + agreement.offsetSeconds, 754.745, accuracy: 1e-6)
    }

    func testIdenticalClocksGiveZeroOffset() {
        let agreement = ClockAgreement(sent: 10, hostReplied: 10.001, received: 10.002)
        XCTAssertEqual(agreement.offsetSeconds, 0, accuracy: 1e-9)
    }

    /// Clamped rather than negative, so a backwards clock cannot produce a
    /// nonsense uncertainty that later reads as high confidence.
    func testNonMonotonicRoundTripClampsToZero() {
        let agreement = ClockAgreement(sent: 10, hostReplied: 10, received: 9.5)
        XCTAssertEqual(agreement.roundTripSeconds, 0)
        XCTAssertGreaterThanOrEqual(agreement.uncertaintySeconds, 0)
    }

    // MARK: - Pairing reaches the export

    func testPairedMetadataExportsTheAriaSessionAndOffset() throws {
        let pairing = AriaPairing(sessionID: UUID(),
                                  ariaSession: "20260729T101112Z",
                                  clockOffsetSeconds: -1.75,
                                  clockRTTSeconds: 0.003)
        var metadata = SessionMetadata()
        metadata.sessionID = pairing.sessionID
        metadata.ariaSession = pairing.ariaSession
        metadata.ariaClockOffsetSeconds = pairing.clockOffsetSeconds
        metadata.ariaClockRTTSeconds = pairing.clockRTTSeconds

        let json = try XCTUnwrap(JSONSerialization.jsonObject(
            with: try JSONEncoder().encode(metadata)) as? [String: Any])

        // The Aria manifest names this same ID, so the halves find each other.
        XCTAssertEqual(json["sessionID"] as? String, pairing.sessionID.uuidString)
        XCTAssertEqual(json["ariaSession"] as? String, "20260729T101112Z")
        XCTAssertEqual(json["ariaClockOffsetSeconds"] as? Double, -1.75)
    }

    func testUnpairedMetadataOmitsTheAriaFields() throws {
        let json = try XCTUnwrap(JSONSerialization.jsonObject(
            with: try JSONEncoder().encode(SessionMetadata())) as? [String: Any])

        XCTAssertNil(json["ariaSession"],
                     "a phone-only session must not look paired")
        XCTAssertNil(json["ariaClockOffsetSeconds"])
    }
}
