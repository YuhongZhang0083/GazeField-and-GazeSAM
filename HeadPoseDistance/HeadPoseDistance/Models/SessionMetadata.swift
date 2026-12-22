import Foundation

/// Anonymous, non-biometric session metadata exported with every session.
struct SessionMetadata: Codable {
    var sessionID: UUID = UUID()
    var deviceModelIdentifier: String = DeviceInfo.modelIdentifier
    var systemVersion: String = DeviceInfo.systemVersion
    var appVersion: String = DeviceInfo.appVersion

    /// Usable screen size in points and the display scale.
    var screenWidthPoints: Double = 0
    var screenHeightPoints: Double = 0
    var screenScale: Double = 0
    var interfaceOrientation: String = "portrait"

    /// Center of the fixed red fixation dot, in screen points (global
    /// coordinate space).
    var dotCenterXPoints: Double = 0
    var dotCenterYPoints: Double = 0

    /// The same dot expressed in the **camera-space frame** that
    /// `cameraFromFaceTransform` translations live in, in metres.
    ///
    /// This is what the offline gaze labeler needs: with the dot and the head
    /// pose in one frame, the eye→dot direction — the actual ground-truth gaze
    /// angle — falls out directly, with no need to re-derive ARKit's axis
    /// conventions or to approximate it as the negative of the head rotation.
    var dotCameraFrameXMeters: Double = 0
    var dotCameraFrameYMeters: Double = 0
    var dotCameraFrameZMeters: Double = 0

    /// Which recording protocol produced this session, so a CSV is always
    /// self-describing when the two modes are compared.
    var recordingMode: String = RecordingMode.freeExploration.rawValue

    var startedAt: Date = Date()
    var durationSeconds: Double = 0

    /// Whether per-pixel TrueDepth surface distance was ever available during
    /// the session.
    var trueDepthSurfaceAvailable: Bool = false

    /// Device-specific camera-behind-screen offset in effect (meters) and
    /// whether it came from the one-point user calibration (false = default
    /// 0.0, "uncalibrated").
    var cameraBehindScreenOffsetMeters: Double = 0
    var screenOffsetCalibrated: Bool = false

    /// Aria capture directory this session was recorded alongside (nil when
    /// recorded without the Mac relay). The same string names the folder under
    /// `aria_gaze_capture/captures/`, so the two halves find each other.
    var ariaSession: String?

    /// Clock agreement with the Mac at the moment recording started:
    /// `host_time = timestamp_unix + ariaClockOffsetSeconds`. The RTT bounds
    /// the error — over the USB cable it is typically a couple of milliseconds.
    var ariaClockOffsetSeconds: Double?
    var ariaClockRTTSeconds: Double?
}

/// Links an iPhone recording to the Aria capture the Mac started for it.
/// Built by the view model before recording begins, because the session ID has
/// to be known in time to send it to the Mac.
struct AriaPairing {
    var sessionID: UUID
    var ariaSession: String?
    var clockOffsetSeconds: Double?
    var clockRTTSeconds: Double?
}
