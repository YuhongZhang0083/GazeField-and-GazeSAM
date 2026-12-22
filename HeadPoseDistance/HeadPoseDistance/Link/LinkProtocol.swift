import Foundation

/// Wire vocabulary for the USB control link to the Mac (`aria_gaze_capture/
/// phone_link.py`). One JSON object per line, UTF-8, newline-terminated.
///
/// The phone is the session master: it sends `startSession` / `stopSession`
/// and the Mac drives the Aria SDK on its behalf. The Mac is nonetheless the
/// TCP *client*, because usbmux can only dial into the phone over the cable.
enum LinkProtocol {
    static let version = 1

    /// Must match `DEFAULT_PORT` in phone_link.py.
    static let port: UInt16 = 51703
}

// MARK: - Phone -> Mac

/// A command the phone sends. Encoded with a monotonically increasing `seq`
/// so the matching ack can be identified.
struct LinkCommand: Encodable {
    enum Kind: String, Encodable {
        case hello
        case ping
        case startSession = "start_session"
        case stopSession = "stop_session"
        /// A chunk of head-pose samples, saved by the Mac next to the eye
        /// video for the offline gaze-field scripts. Raw transforms, not
        /// finished angles, so the labelling geometry lives only in
        /// `gaze_labels.py` and cannot drift between two copies.
        case samples
    }

    var v: Int = LinkProtocol.version
    var type: Kind
    var seq: Int
    var phoneUnixSeconds: Double = Date().timeIntervalSince1970

    /// `startSession` / `stopSession`: the iPhone session this pairs with.
    var id: String?
    /// `startSession`: which recording protocol is running.
    var mode: String?
    /// `startSession`: clock agreement measured by the most recent ping, so the
    /// Aria manifest can convert phone time to host time without guessing.
    var clockOffsetSeconds: Double?
    var clockRTTSeconds: Double?
    /// `hello`: identifies the handset in the Aria manifest.
    var device: String?

    /// `samples`: one chunk of the recording, shaped like the JSON export's
    /// `samples` array so the offline `gaze_labels.py` reads it unchanged.
    var rows: [SampleUpload]?
    /// `samples`: sent with the first chunk — the dot position and clock offset
    /// the labeler needs.
    var metadata: SampleUploadMetadata?

    enum CodingKeys: String, CodingKey {
        case v, type, seq, id, mode, device, rows, metadata
        case phoneUnixSeconds = "phone_unix_s"
        case clockOffsetSeconds = "clock_offset_s"
        case clockRTTSeconds = "clock_rtt_s"
    }
}

/// One head pose, in the shape `gaze_labels.label_session` expects.
struct SampleUpload: Encodable {
    var timestampUnix: Double
    var cameraFromFaceTransform: [Float]
    var headReferenceDistanceMeters: Double?
    var protocolPhase: String?
}

/// The subset of `SessionMetadata` the labeler reads.
struct SampleUploadMetadata: Encodable {
    var dotCameraFrameXMeters: Double
    var dotCameraFrameYMeters: Double
    var dotCameraFrameZMeters: Double
    var ariaClockOffsetSeconds: Double?
}

// MARK: - Mac -> Phone

/// Anything the Mac sends back. A single permissive struct rather than an
/// enum: an older Mac script talking to a newer app should degrade to
/// "unknown message", never to a decode failure that kills the link.
struct LinkReply: Decodable {
    var type: String
    var seq: Int?
    var ok: Bool?
    var error: String?
    var hostUnixSeconds: Double?

    /// `ack` to a `startSession`: the Aria capture directory now recording.
    var ariaSession: String?

    /// `status` broadcasts.
    var recording: Bool?
    var rgbFPS: Double?
    var eyeFPS: Double?
    var rgbFrames: Int?
    var eyeFrames: Int?

    enum CodingKeys: String, CodingKey {
        case type, seq, ok, error, recording
        case hostUnixSeconds = "host_unix_s"
        case ariaSession = "aria_session"
        case rgbFPS = "rgb_fps"
        case eyeFPS = "eye_fps"
        case rgbFrames = "rgb_frames"
        case eyeFrames = "eye_frames"
    }
}

// MARK: - Codec

/// Line-delimited JSON framing, factored out so it can be tested without a
/// socket. Encoding never emits a bare newline (JSONEncoder escapes them
/// inside strings), so '\n' is an unambiguous frame terminator.
enum LinkCodec {
    static func encode(_ command: LinkCommand) throws -> Data {
        var data = try JSONEncoder().encode(command)
        data.append(0x0A)
        return data
    }

    static func decode(line: Data) -> LinkReply? {
        guard !line.isEmpty else { return nil }
        return try? JSONDecoder().decode(LinkReply.self, from: line)
    }

    /// Splits a running byte stream into complete lines, returning the lines
    /// and whatever partial tail should be carried into the next read.
    static func split(buffer: Data) -> (lines: [Data], remainder: Data) {
        var lines: [Data] = []
        var rest = buffer
        while let index = rest.firstIndex(of: 0x0A) {
            let line = rest[rest.startIndex..<index]
            // Tolerate CRLF from any future non-macOS relay.
            if line.last == 0x0D {
                lines.append(Data(line.dropLast()))
            } else {
                lines.append(Data(line))
            }
            rest = Data(rest[rest.index(after: index)...])
        }
        return (lines, rest)
    }
}

// MARK: - Clock agreement

/// Result of one ping/pong exchange: how far the Mac's clock sits from the
/// phone's, and how tightly that is bounded.
///
/// `host ≈ phone + offset`, assuming a symmetric round trip — over USB the
/// round trip is short enough that the asymmetry is well under a frame.
struct ClockAgreement: Equatable {
    var offsetSeconds: Double
    var roundTripSeconds: Double

    /// - Parameters:
    ///   - sent: phone clock when the ping left.
    ///   - hostReplied: Mac clock stamped into the pong.
    ///   - received: phone clock when the pong landed.
    init(sent: Double, hostReplied: Double, received: Double) {
        roundTripSeconds = max(0, received - sent)
        offsetSeconds = hostReplied - (sent + roundTripSeconds / 2)
    }

    /// Worst-case error in `offsetSeconds` given an unknown path asymmetry.
    var uncertaintySeconds: Double { roundTripSeconds / 2 }
}
