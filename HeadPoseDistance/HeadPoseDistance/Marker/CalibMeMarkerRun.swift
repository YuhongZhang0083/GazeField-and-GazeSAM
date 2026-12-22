import Foundation

/// One run of the plain CalibMe marker mode: what was shown, and when.
///
/// Deliberately small. This mode records no head pose and no TrueDepth data —
/// the calibration labels come from detecting the marker in the Aria RGB
/// video, exactly as in CalibMe — so the phone's only job is to show the
/// marker and to say when it was showing.
struct CalibMeMarkerRun: Codable, Identifiable, Equatable {

    /// Sent to the Mac as the recording mode, and stored in the Aria capture's
    /// `session.json` as `recording_mode`.
    static let modeName = "calibme_marker"

    var sessionID: UUID = UUID()
    var recordingMode: String = CalibMeMarkerRun.modeName
    var deviceModelIdentifier: String = DeviceInfo.modelIdentifier
    var systemVersion: String = DeviceInfo.systemVersion
    var appVersion: String = DeviceInfo.appVersion

    /// Usable screen size in points and the display scale.
    var screenWidthPoints: Double = 0
    var screenHeightPoints: Double = 0
    var screenScale: Double = 0

    // The marker as shown.
    var markerDictionary: String = ""
    var markerID: Int = 0
    /// Black border width in cells; the detector's `markerBorderBits`.
    var markerBorderBits: Int = 0
    var markerCellsPerSide: Int = 0
    var markerRequestedSideMillimeters: Double = 0
    /// Side of the black square as shown. Approximate: see
    /// `CalibMeMarkerLayout` for where the millimetres come from.
    var markerSideMillimeters: Double = 0
    var markerSidePoints: Double = 0
    var markerSidePixels: Int = 0
    /// Marker centre in screen points (global coordinate space).
    var markerCenterXPoints: Double = 0
    var markerCenterYPoints: Double = 0
    var pointsPerInchAssumed: Double = 0

    var startedAt: Date = Date()
    /// Phone clock, seconds since 1970, like `timestamp_unix` elsewhere.
    var startedUnixSeconds: Double = 0
    var endedUnixSeconds: Double = 0
    var durationSeconds: Double = 0
    /// True when the run was ended by the app leaving the foreground rather
    /// than by the participant.
    var interrupted: Bool = false

    /// Aria capture directory recorded alongside (nil without the Mac relay),
    /// and the clock agreement at the start:
    /// `host_time = phone_time + ariaClockOffsetSeconds`.
    var ariaSession: String?
    var ariaClockOffsetSeconds: Double?
    var ariaClockRTTSeconds: Double?

    var id: UUID { sessionID }
}

extension CalibMeMarkerRun {
    /// A run that has just started, describing the marker as placed.
    static func make(sessionID: UUID,
                     placement: CalibMeMarkerPlacement,
                     startedAt: Date) -> CalibMeMarkerRun {
        var run = CalibMeMarkerRun()
        run.sessionID = sessionID
        run.screenWidthPoints = placement.screenWidthPoints
        run.screenHeightPoints = placement.screenHeightPoints
        run.screenScale = placement.layout.scale
        run.markerDictionary = placement.marker.dictionaryName
        run.markerID = placement.marker.id
        run.markerBorderBits = placement.marker.borderBits
        run.markerCellsPerSide = placement.marker.cellsPerSide
        run.markerRequestedSideMillimeters = placement.layout.requestedSideMillimeters
        run.markerSideMillimeters = placement.layout.sideMillimeters
        run.markerSidePoints = placement.layout.sidePoints
        run.markerSidePixels = placement.layout.sidePixels
        run.markerCenterXPoints = Double(placement.centerGlobal.x)
        run.markerCenterYPoints = Double(placement.centerGlobal.y)
        run.pointsPerInchAssumed = placement.layout.pointsPerInch
        run.startedAt = startedAt
        run.startedUnixSeconds = startedAt.timeIntervalSince1970
        return run
    }
}

/// JSON export of the runs made since the screen was opened.
struct CalibMeMarkerExportDocument: Codable {
    var note: String = "Plain CalibMe marker mode: the phone shows the marker and "
        + "logs when. Labels come from detecting the marker in the Aria RGB video."
    var runs: [CalibMeMarkerRun]
}

enum CalibMeMarkerExporter {

    static func data(for runs: [CalibMeMarkerRun]) throws -> Data {
        try JSONExporter.encoder().encode(CalibMeMarkerExportDocument(runs: runs))
    }

    static func write(runs: [CalibMeMarkerRun],
                      to directory: URL,
                      filename: String) throws -> URL {
        let url = directory.appendingPathComponent(filename)
        try data(for: runs).write(to: url, options: .atomic)
        return url
    }
}
