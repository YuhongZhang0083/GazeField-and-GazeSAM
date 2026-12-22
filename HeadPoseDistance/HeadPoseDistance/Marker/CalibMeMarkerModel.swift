import Foundation
import CoreGraphics
import Combine

/// State of the plain CalibMe marker screen: start, stop, and the list of
/// finished runs.
///
/// Kept apart from `MeasurementViewModel` on purpose. That view model owns the
/// AR session and the measurement pipeline; this mode uses neither, and
/// threading it through them would put a mode with no head pose into code
/// whose every branch assumes one.
///
/// ## What "plain" means here
///
/// As in CalibMe, the participant starts and stops the run themselves. There is
/// no guidance, no sample gating, and no coverage rule, so nothing in this type
/// looks at where the head is.
@MainActor
final class CalibMeMarkerModel: ObservableObject {

    enum Stage: Equatable {
        case idle
        /// Waiting for the Mac to confirm that the Aria capture started.
        case starting
        case recording
    }

    @Published private(set) var stage: Stage = .idle
    @Published private(set) var runs: [CalibMeMarkerRun] = []
    @Published private(set) var exportedFiles: [ExportedFile] = []
    /// Start of the run in progress, for the on-screen timer.
    @Published private(set) var recordingStartedAt: Date?
    /// Relay or export problem, shown to the operator.
    @Published var message: String?

    private var activeRun: CalibMeMarkerRun?
    /// ID the Mac is mirroring, so stop names the session start opened.
    private var activeAriaSessionID: UUID?
    /// Set when the app leaves the foreground while the Mac's answer to Start
    /// is still pending, so the run is cancelled instead of beginning unseen.
    private var startAbandoned = false
    private var cachedImage: (borderBits: Int, pixelsPerCell: Int, image: CGImage)?
    private let now: () -> Date

    /// - Parameter now: the clock; injected so tests can control durations.
    init(now: @escaping () -> Date = { Date() }) {
        self.now = now
    }

    // MARK: - Marker image

    /// The marker at an exact pixel size, cached because the view body asks for
    /// it on every render and the size changes only when the stepper moves.
    func markerImage(_ marker: ArUcoMarker, pixelsPerCell: Int) -> CGImage? {
        if let cached = cachedImage,
           cached.borderBits == marker.borderBits,
           cached.pixelsPerCell == pixelsPerCell {
            return cached.image
        }
        guard let image = marker.makeImage(pixelsPerCell: pixelsPerCell) else { return nil }
        cachedImage = (marker.borderBits, pixelsPerCell, image)
        return image
    }

    // MARK: - Start / stop

    /// Starts a run. With the Aria relay on, the run begins only once the Mac
    /// confirms the glasses are recording — the same rule as the head-pose
    /// modes, and for the same reason: a marker run with no RGB video has no
    /// labels at all.
    func start(placement: CalibMeMarkerPlacement, link: PhoneLinkServer, useAria: Bool) {
        guard stage == .idle else { return }
        message = nil
        startAbandoned = false
        // The ID has to exist before the command goes out, so both recordings
        // can name each other.
        let sessionID = UUID()
        guard useAria else {
            begin(sessionID: sessionID, placement: placement, pairing: nil)
            return
        }

        stage = .starting
        Task {
            do {
                let ariaSession = try await link.startSession(
                    id: sessionID.uuidString, mode: CalibMeMarkerRun.modeName)
                if self.startAbandoned {
                    // The marker is no longer on screen. Close the capture the
                    // Mac just opened rather than record time with nothing shown.
                    self.startAbandoned = false
                    _ = try? await link.stopSession(id: sessionID.uuidString)
                    self.message = "Start cancelled — the app left the foreground."
                    self.stage = .idle
                    return
                }
                self.activeAriaSessionID = sessionID
                let pairing = AriaPairing(
                    sessionID: sessionID,
                    ariaSession: ariaSession.isEmpty ? nil : ariaSession,
                    clockOffsetSeconds: link.clock?.offsetSeconds,
                    clockRTTSeconds: link.clock?.roundTripSeconds)
                self.begin(sessionID: sessionID, placement: placement, pairing: pairing)
            } catch {
                // Deliberately no fallback to a phone-only run.
                //
                // A late answer can mean the Mac did start. Ask it to stop, so
                // the glasses are not left recording into an orphaned capture;
                // if it never started, its refusal is harmless. Start stays
                // disabled until this has been tried.
                if (error as? LinkError) == .timedOut {
                    _ = try? await link.stopSession(id: sessionID.uuidString)
                }
                self.message = "Aria did not start — nothing was recorded. "
                    + error.localizedDescription
                self.stage = .idle
            }
        }
    }

    private func begin(sessionID: UUID, placement: CalibMeMarkerPlacement, pairing: AriaPairing?) {
        let started = now()
        var run = CalibMeMarkerRun.make(sessionID: sessionID,
                                        placement: placement,
                                        startedAt: started)
        run.ariaSession = pairing?.ariaSession
        run.ariaClockOffsetSeconds = pairing?.clockOffsetSeconds
        run.ariaClockRTTSeconds = pairing?.clockRTTSeconds
        activeRun = run
        recordingStartedAt = started
        stage = .recording
    }

    /// Called when the app leaves the foreground. A start still waiting on the
    /// Mac is marked so it is cancelled when the answer arrives.
    func abandonPendingStart() {
        if stage == .starting {
            startAbandoned = true
        }
    }

    /// Ends the run. The phone side always finishes, even if the Mac cannot be
    /// reached: the run's times are already known, and a relay problem must not
    /// lose them.
    func stop(link: PhoneLinkServer, interrupted: Bool = false) {
        guard stage == .recording, var run = activeRun else { return }
        let ended = now()
        run.endedUnixSeconds = ended.timeIntervalSince1970
        run.durationSeconds = max(0, ended.timeIntervalSince(run.startedAt))
        run.interrupted = interrupted
        runs.append(run)
        activeRun = nil
        recordingStartedAt = nil
        exportedFiles = []
        stage = .idle

        guard let sessionID = activeAriaSessionID else { return }
        activeAriaSessionID = nil
        Task {
            do {
                try await link.stopSession(id: sessionID.uuidString)
            } catch {
                self.message = "Aria may still be recording — check the Mac. "
                    + error.localizedDescription
            }
        }
    }

    // MARK: - Export

    /// Writes every finished run to one JSON file for the share sheet.
    func export() {
        guard let first = runs.first else { return }
        let stamp = ISO8601DateFormatter().string(from: first.startedAt)
            .replacingOccurrences(of: ":", with: "-")
        let filename = "CalibMeMarker_\(stamp)_\(runs.count)runs.json"
        do {
            let url = try CalibMeMarkerExporter.write(
                runs: runs,
                to: FileManager.default.temporaryDirectory,
                filename: filename)
            exportedFiles = [ExportedFile(url: url, label: "JSON (\(runs.count) runs)")]
        } catch {
            message = "Export failed: \(error.localizedDescription)"
        }
    }
}
