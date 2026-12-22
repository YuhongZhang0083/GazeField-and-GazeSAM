import Foundation
import SwiftUI
import AVFoundation
import ARKit
import Combine

/// Files produced by an export, ready for the share sheet.
struct ExportedFile: Identifiable {
    let id = UUID()
    let url: URL
    let label: String
}

/// Main-actor view model. Owns the AR manager, motion monitor, and pipeline;
/// forwards control actions onto the pipeline queue and publishes pipeline
/// snapshots to SwiftUI.
@MainActor
final class MeasurementViewModel: ObservableObject {

    // MARK: Published UI state
    @Published private(set) var snapshot = MeasurementSnapshot.initial
    @Published var appPhase: AppPhase = .deviceCheck
    @Published private(set) var cameraPermission: CameraPermissionState = .notDetermined
    @Published private(set) var lastSession: RecordedSession?
    @Published var neutralCaptureMessage: String?
    @Published var offsetCalibrationMessage: String?
    @Published private(set) var screenOffsetMeters: Double = 0
    @Published private(set) var screenOffsetCalibrated = false
    @Published var showDebugView = false
    @Published var showCalibrationSheet = false
    /// Protocol used for the next recording. Defaults to free exploration —
    /// the coverage-driven protocol the gaze-field fit needs; the eight-spoke
    /// protocol remains selectable as a comparison / validation set.
    @Published var recordingMode: RecordingMode = .freeExploration
    @Published private(set) var exportedFiles: [ExportedFile] = []
    @Published var exportErrorMessage: String?

    /// Drive the Aria glasses from this app, relayed by the Mac over USB.
    /// When on, a recording will not start unless the Mac confirms the Aria
    /// capture started — a phone session with no matching eye data is dead
    /// weight in the dataset, so it is better to fail loudly at the start.
    @Published var ariaLinkEnabled = false {
        didSet {
            guard ariaLinkEnabled != oldValue else { return }
            ariaLinkEnabled ? phoneLink.start() : phoneLink.stop()
        }
    }
    /// Set while waiting on the Mac, so the UI can disable the start button.
    @Published private(set) var isAwaitingAria = false
    /// Surfaced to the operator when the relay refuses or times out.
    @Published var ariaLinkMessage: String?

    let phoneLink = PhoneLinkServer()

    /// Speaks the guidance the participant cannot read while fixating.
    let spokenGuidance = SpokenGuidance()

    /// Mirrored here rather than bound through `spokenGuidance` directly: a
    /// nested ObservableObject does not republish through its parent, so a
    /// Toggle bound straight to it would not refresh the view.
    @Published var speechEnabled = true {
        didSet { spokenGuidance.isEnabled = speechEnabled }
    }

    /// Draw the eyes on the virtual head. On by default: they carry the roll
    /// and pitch cues the bare ellipsoid reads poorly, and they show the
    /// eye-in-head angle the session is sampling. Off for anyone who finds the
    /// moving pupils distracting next to the fixation dot.
    @Published var showsEyes = UserDefaults.standard
        .object(forKey: "virtualHead.showsEyes") as? Bool ?? true {
        didSet {
            UserDefaults.standard.set(showsEyes, forKey: "virtualHead.showsEyes")
        }
    }

    /// ID of the recording the Mac is currently mirroring, so the stop command
    /// names the same session the start command opened.
    private var activeAriaSessionID: UUID?

    // MARK: Device capabilities (fixed at launch)
    let isFaceTrackingSupported = ARFaceTrackingManager.isFaceTrackingSupported
    let isRunningOnSimulator: Bool = {
        #if targetEnvironment(simulator)
        true
        #else
        false
        #endif
    }()

    let config = MeasurementConfig.default

    // MARK: Private components
    private let sessionQueue = DispatchQueue(label: "com.headposedistance.arsession")
    private let motionMonitor = DeviceMotionMonitor()
    private let manager: ARFaceTrackingManager
    private let pipeline: MeasurementPipeline
    private let haptics = UIImpactFeedbackGenerator(style: .medium)
    private let targetHaptics = UINotificationFeedbackGenerator()

    /// Live camera preview renderer — DEBUG VIEW ONLY, disabled by default.
    /// The normal measurement workflow never displays the camera image.
    /// Nil when Metal is unavailable (e.g. some simulators).
    let previewRenderer = CameraPreviewRenderer.make()

    /// Directions whose completion haptic has already fired this recording.
    private var lastCompletedCount = 0
    /// Phase currently in the on-target zone (entry haptic already fired).
    private var lastHapticPhase: ProtocolPhase?
    /// Coverage-cell count at the last haptic tick, so a tick fires once per
    /// newly completed cell even though snapshots arrive at ~15 Hz.
    private var lastCoveredCellCount = 0

    init() {
        manager = ARFaceTrackingManager(callbackQueue: sessionQueue)
        pipeline = MeasurementPipeline(queue: sessionQueue,
                                       config: config,
                                       motionMonitor: motionMonitor)
        pipeline.previewRenderer = previewRenderer
        let stored = ScreenDistanceCalibrator.loadOffset()
        screenOffsetMeters = stored.offsetMeters
        screenOffsetCalibrated = stored.calibrated
        wirePipeline()
        refreshCameraPermission()
    }

    private func wirePipeline() {
        let pipeline = self.pipeline
        manager.onFrame = { [weak pipeline] frame in
            pipeline?.process(frame: frame)
        }
        manager.onEvent = { [weak pipeline] event in
            switch event {
            case .interrupted:
                pipeline?.noteInterruption(true)
            case .interruptionEnded:
                pipeline?.noteInterruption(false)
            case .failed(let message):
                pipeline?.noteSessionError(message)
            case .trackingStateChanged(let description):
                pipeline?.noteTrackingState(description)
            }
        }

        pipeline.onSnapshot = { [weak self] snap in
            guard let self else { return }
            self.snapshot = snap
            self.fireTargetHapticIfNeeded(snap)
            // Corrective cues have to be heard, not read: they arrive while the
            // head is moving and the eyes are holding the dot.
            self.spokenGuidance.update(instruction: snap.guidance?.instruction,
                                       feedback: snap.guidance?.feedbackMessage)
        }
        pipeline.onNeutralResult = { [weak self] result in
            switch result {
            case .success:
                self?.neutralCaptureMessage = nil
            case .failure(let error):
                self?.neutralCaptureMessage = error.errorDescription
            }
        }
        pipeline.onRecordingFinished = { [weak self] session in
            guard let self else { return }
            self.lastSession = session
            self.exportedFiles = []
            self.appPhase = .results
            // Hand the head poses to the Mac so they land beside the eye video
            // for the offline gaze-field scripts. They only exist once
            // recording has finished.
            self.uploadSamplesToMac(session)
        }
        pipeline.onPhaseChange = { [weak self] _ in
            self?.haptics.impactOccurred()
        }
        pipeline.onOffsetCalibrationFinished = { [weak self] result in
            guard let self else { return }
            switch result {
            case .success(let offset):
                ScreenDistanceCalibrator.save(offsetMeters: offset)
                self.screenOffsetMeters = offset
                self.screenOffsetCalibrated = true
                self.offsetCalibrationMessage = String(
                    format: "Offset calibrated: %.1f mm (camera depth minus screen distance).",
                    offset * 1000)
            case .failure(let error):
                self.offsetCalibrationMessage = error.localizedDescription
            }
        }
    }

    // MARK: - Permissions

    func refreshCameraPermission() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: cameraPermission = .granted
        case .notDetermined: cameraPermission = .notDetermined
        default: cameraPermission = .denied
        }
    }

    func requestCameraPermission() {
        AVCaptureDevice.requestAccess(for: .video) { granted in
            Task { @MainActor [weak self] in
                self?.cameraPermission = granted ? .granted : .denied
            }
        }
    }

    // MARK: - Navigation / lifecycle

    func proceedToInstructions() {
        appPhase = .instructions
    }

    /// Opens the plain CalibMe marker mode. It needs neither face tracking nor
    /// the camera, so unlike `beginMeasurement` it starts no session.
    func openCalibMeMarker() {
        appPhase = .calibMeMarker
    }

    func closeCalibMeMarker() {
        appPhase = .instructions
    }

    func beginMeasurement() {
        guard isFaceTrackingSupported, cameraPermission == .granted else { return }
        appPhase = .measurement
        motionMonitor.start()
        manager.start()
    }

    func stopSession() {
        spokenGuidance.endSession()
        manager.stop()
        motionMonitor.stop()
        previewRenderer?.clear()
    }

    func handleScenePhase(_ phase: ScenePhase) {
        switch phase {
        case .background, .inactive:
            sessionQueue.async { [pipeline] in pipeline.noteInterruption(true) }
        case .active:
            sessionQueue.async { [pipeline] in pipeline.noteInterruption(false) }
        @unknown default:
            break
        }
    }

    /// Reports the measured center-dot position and usable screen geometry
    /// (recorded as session metadata).
    func reportScreenGeometry(dotCenterGlobal: CGPoint, screenSize: CGSize, scale: CGFloat) {
        sessionQueue.async { [pipeline] in
            pipeline.updateScreenInfo(widthPoints: Double(screenSize.width),
                                      heightPoints: Double(screenSize.height),
                                      scale: Double(scale),
                                      dotCenter: dotCenterGlobal)
        }
    }

    // MARK: - Protocol control

    func captureNeutral() {
        neutralCaptureMessage = nil
        sessionQueue.async { [pipeline] in pipeline.beginNeutralCapture() }
    }

    func recaptureNeutral() {
        neutralCaptureMessage = nil
        sessionQueue.async { [pipeline] in pipeline.resetNeutral() }
    }

    func startRecording() {
        let mode = recordingMode
        guard ariaLinkEnabled else {
            spokenGuidance.beginSession()
            sessionQueue.async { [pipeline] in pipeline.startRecording(mode: mode) }
            return
        }
        guard !isAwaitingAria else { return }
        // The pipeline silently ignores startRecording outside .neutralReady.
        // Check here too, or a rejected start would still leave the glasses
        // recording with no phone counterpart.
        guard snapshot.stage == .neutralReady else { return }

        // The session ID has to exist before the command goes out, so both
        // recordings can name each other.
        let sessionID = UUID()
        spokenGuidance.beginSession()
        isAwaitingAria = true
        ariaLinkMessage = nil
        Task {
            defer { self.isAwaitingAria = false }
            do {
                let ariaSession = try await self.phoneLink.startSession(
                    id: sessionID.uuidString, mode: mode.rawValue)
                let pairing = AriaPairing(
                    sessionID: sessionID,
                    ariaSession: ariaSession.isEmpty ? nil : ariaSession,
                    clockOffsetSeconds: self.phoneLink.clock?.offsetSeconds,
                    clockRTTSeconds: self.phoneLink.clock?.roundTripSeconds)
                self.activeAriaSessionID = sessionID
                self.sessionQueue.async { [pipeline] in
                    pipeline.startRecording(mode: mode, pairing: pairing)
                }
            } catch {
                // Deliberately do not fall back to a phone-only recording.
                self.ariaLinkMessage = "Aria did not start — nothing was recorded. "
                    + error.localizedDescription
            }
        }
    }

    func pauseRecording() {
        sessionQueue.async { [pipeline] in pipeline.pauseRecording() }
    }

    func resumeRecording() {
        sessionQueue.async { [pipeline] in pipeline.resumeRecording() }
    }

    func stopRecording() {
        // Stop the phone recording regardless: the samples are already
        // captured, and a relay problem must never cost us them.
        spokenGuidance.endSession()
        sessionQueue.async { [pipeline] in pipeline.stopRecording() }
        guard ariaLinkEnabled, let sessionID = activeAriaSessionID else { return }
        activeAriaSessionID = nil
        Task {
            do {
                try await self.phoneLink.stopSession(id: sessionID.uuidString)
            } catch {
                self.ariaLinkMessage = "Aria may still be recording — check the Mac. "
                    + error.localizedDescription
            }
        }
    }

    /// Sends the finished recording's head poses to the Mac, which writes them
    /// into the capture directory next to the eye video. That removes the
    /// manual export/AirDrop step before the offline gaze-field scripts run.
    ///
    /// Raw transforms rather than computed angles: the labelling geometry then
    /// lives only in `gaze_labels.py`. A Swift copy would be a second
    /// implementation of parallax and vergence, free to drift from the one the
    /// offline pipeline uses.
    private func uploadSamplesToMac(_ session: RecordedSession) {
        guard ariaLinkEnabled, phoneLink.state.isConnected else { return }
        // Accepted only: rejected samples failed validation, and feeding them to
        // the field would put poses the protocol already distrusted into the map.
        let rows = session.acceptedSamples.compactMap { sample -> SampleUpload? in
            guard let transform = sample.cameraFromFaceTransform else { return nil }
            return SampleUpload(timestampUnix: sample.timestampUnix,
                                cameraFromFaceTransform: transform,
                                headReferenceDistanceMeters: sample.headReferenceDistanceMeters,
                                protocolPhase: sample.protocolPhase)
        }
        guard !rows.isEmpty else { return }

        let metadata = SampleUploadMetadata(
            dotCameraFrameXMeters: session.metadata.dotCameraFrameXMeters,
            dotCameraFrameYMeters: session.metadata.dotCameraFrameYMeters,
            dotCameraFrameZMeters: session.metadata.dotCameraFrameZMeters,
            ariaClockOffsetSeconds: session.metadata.ariaClockOffsetSeconds)

        Task {
            do {
                try await self.phoneLink.uploadSamples(rows, metadata: metadata)
            } catch {
                // Not fatal: the recording is saved either way, only the
                // on-phone preview is lost.
                self.ariaLinkMessage = "Could not send head poses to the Mac; "
                    + "export the session manually. " + error.localizedDescription
            }
        }
    }

    func restartSession() {
        lastSession = nil
        exportedFiles = []
        appPhase = .measurement
        ariaLinkMessage = nil
        // Discarding the phone recording must also close out the Aria capture,
        // or the glasses keep recording into an orphaned directory.
        if let sessionID = activeAriaSessionID {
            activeAriaSessionID = nil
            Task { try? await self.phoneLink.stopSession(id: sessionID.uuidString) }
        }
        sessionQueue.async { [pipeline] in pipeline.restartSession() }
    }

    // MARK: - Guidance feedback

    /// Haptic confirmations that never require looking away from the dot:
    /// a light tap when the head first enters the target zone (hold started),
    /// and a success buzz when a directional stage genuinely completes.
    private func fireTargetHapticIfNeeded(_ snap: MeasurementSnapshot) {
        guard snap.stage == .recording else {
            if snap.stage == .preview || snap.stage == .finished {
                lastCompletedCount = 0
                lastHapticPhase = nil
                lastCoveredCellCount = 0
            }
            return
        }

        // Free exploration: one tick per newly covered cell. This is the only
        // feedback that does not require looking away from the fixation dot,
        // so it carries the progress signal the coverage grid shows visually.
        if let coverage = snap.guidance?.coverage {
            if coverage.coveredCells > lastCoveredCellCount {
                lastCoveredCellCount = coverage.coveredCells
                haptics.impactOccurred()
            } else if coverage.coveredCells < lastCoveredCellCount {
                lastCoveredCellCount = coverage.coveredCells
            }
        }

        if let guidance = snap.guidance {
            if guidance.state == .holdingTargetPose {
                if lastHapticPhase != snap.currentPhase {
                    lastHapticPhase = snap.currentPhase
                    haptics.impactOccurred()
                }
            } else {
                lastHapticPhase = nil
            }
        }

        if snap.completedDirections.count > lastCompletedCount {
            lastCompletedCount = snap.completedDirections.count
            targetHaptics.notificationOccurred(.success)
        }
    }

    // MARK: - Debug preview (debug view only, disabled by default)

    func setDebugPreview(_ enabled: Bool) {
        previewRenderer?.isEnabled = enabled
        if !enabled { previewRenderer?.clear() }
        sessionQueue.async { [pipeline] in pipeline.setDebugPreviewEnabled(enabled) }
    }

    // MARK: - Screen-offset calibration

    func beginOffsetCalibration(referenceCentimeters: Double) {
        offsetCalibrationMessage = nil
        let meters = referenceCentimeters / 100.0
        sessionQueue.async { [pipeline] in
            pipeline.beginOffsetCalibration(referenceScreenDistanceMeters: meters)
        }
    }

    func resetOffsetCalibration() {
        ScreenDistanceCalibrator.reset()
        screenOffsetMeters = 0
        screenOffsetCalibrated = false
        offsetCalibrationMessage = "Offset reset to 0 (uncalibrated)."
        sessionQueue.async { [pipeline] in pipeline.resetScreenOffset() }
    }

    // MARK: - Export

    /// Writes CSV and JSON exports for the last session and returns them for
    /// the share sheet. Files contain numerical measurements only.
    func exportLastSession(includeRejected: Bool) {
        guard let session = lastSession else { return }
        exportErrorMessage = nil
        let stamp = ISO8601DateFormatter().string(from: session.metadata.startedAt)
            .replacingOccurrences(of: ":", with: "-")
        let baseName = "HeadPoseDistance_\(stamp)_\(session.metadata.sessionID.uuidString.prefix(8))"
        let directory = FileManager.default.temporaryDirectory

        do {
            var files: [ExportedFile] = []
            let cleanCSV = try CSVExporter.write(samples: session.acceptedSamples,
                                                 to: directory,
                                                 filename: "\(baseName).csv")
            files.append(ExportedFile(url: cleanCSV, label: "CSV (accepted samples)"))

            if includeRejected {
                let debugCSV = try CSVExporter.write(
                    samples: session.acceptedSamples + session.rejectedSamples,
                    to: directory,
                    filename: "\(baseName)_debug.csv")
                files.append(ExportedFile(url: debugCSV, label: "CSV (debug, incl. rejected)"))
            }

            let json = try JSONExporter.write(session: session,
                                              includeRejected: includeRejected,
                                              to: directory,
                                              filename: "\(baseName).json")
            files.append(ExportedFile(url: json, label: "JSON (full session)"))
            exportedFiles = files
        } catch {
            exportErrorMessage = "Export failed: \(error.localizedDescription)"
        }
    }
}
