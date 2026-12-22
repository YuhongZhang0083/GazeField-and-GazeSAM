import SwiftUI
import UIKit

/// The plain CalibMe marker mode: one ArUco marker on a white screen.
///
/// Replicates the CalibMe collection step (Santini et al., CHI 2017) on the
/// phone. The participant fixates the centre of the marker and moves the head
/// (or the phone); the Aria RGB camera sees the marker, and its detected centre
/// is the calibration label.
///
/// Design rules:
/// - **Plain.** The participant starts and stops the run. No guidance, no
///   sample gating, no coverage rule, no head tracking — CalibMe has none, and
///   adding any would make this a different procedure.
/// - **Nothing near the marker.** The screen is white and the marker is the
///   only dark shape near the centre. A detector needs white around the black
///   square, so the controls stay at the top and bottom edges.
/// - **While recording, only Stop.** Everything else disappears, so the Aria
///   video shows the marker and little else.
struct CalibMeMarkerView: View {
    @EnvironmentObject private var viewModel: MeasurementViewModel
    @StateObject private var model = CalibMeMarkerModel()
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.displayScale) private var displayScale

    /// Requested side of the black square. Persisted, so a size chosen for one
    /// participant is still there for the next.
    @AppStorage("calibMe.markerSideMillimeters") private var requestedSideMillimeters = 50.0

    private let marker = ArUcoMarker.calibMe()
    private static let sideRange: ClosedRange<Double> = 20...70

    var body: some View {
        GeometryReader { geometry in
            let layout = CalibMeMarkerLayout(
                requestedSideMillimeters: requestedSideMillimeters,
                cellsPerSide: marker.cellsPerSide,
                areaWidthPoints: Double(geometry.size.width),
                areaHeightPoints: Double(geometry.size.height),
                scale: Double(displayScale))
            // Report the ACTUAL on-screen centre (global coordinates), as the
            // measurement screen does for its dot.
            let frame = geometry.frame(in: .global)
            let placement = CalibMeMarkerPlacement(
                marker: marker,
                layout: layout,
                centerGlobal: CGPoint(x: frame.midX, y: frame.midY),
                screenWidthPoints: Double(geometry.size.width),
                screenHeightPoints: Double(geometry.size.height))

            ZStack {
                Color.white.ignoresSafeArea()

                markerImage(layout: layout)
                    .position(x: geometry.size.width / 2, y: geometry.size.height / 2)

                VStack(spacing: 0) {
                    if model.stage == .recording {
                        Spacer(minLength: 0)
                        recordingBar
                    } else {
                        header
                        Spacer(minLength: 0)
                        setupPanel(layout: layout, placement: placement)
                    }
                }
            }
        }
        // The app is dark everywhere else; this screen is white, so its
        // controls have to be drawn for a light background.
        .environment(\.colorScheme, .light)
        .statusBarHidden(true)
        .persistentSystemOverlays(.hidden)
        .onAppear {
            // No AR session runs here, so nothing else keeps the screen awake,
            // and a marker that dims mid-run is a run lost.
            UIApplication.shared.isIdleTimerDisabled = true
        }
        .onDisappear {
            UIApplication.shared.isIdleTimerDisabled = false
        }
        .onChange(of: scenePhase) { _, newPhase in
            // Leaving the foreground hides the marker; close the run rather
            // than log time in which nothing was on screen.
            if newPhase != .active {
                model.abandonPendingStart()
                model.stop(link: viewModel.phoneLink, interrupted: true)
            }
        }
    }

    // MARK: - Marker

    /// Drawn at its natural size: the image is built at exact device pixels and
    /// tagged with the display scale, so it is shown 1:1 and never resampled.
    @ViewBuilder
    private func markerImage(layout: CalibMeMarkerLayout) -> some View {
        if let image = model.markerImage(marker, pixelsPerCell: layout.pixelsPerCell) {
            Image(decorative: image, scale: CGFloat(layout.scale))
                .interpolation(.none)
        } else {
            Text("Marker image unavailable")
                .font(.footnote)
                .foregroundStyle(.red)
        }
    }

    // MARK: - Before a run

    private var header: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Button {
                    viewModel.closeCalibMeMarker()
                } label: {
                    Label("Back", systemImage: "chevron.left")
                }
                .disabled(model.stage != .idle)
                Spacer()
                Text("CalibMe marker")
                    .font(.headline)
                    .foregroundStyle(.black)
            }

            Text("Look at the centre of the marker and keep looking at it. "
                 + "Move your head slowly in a widening spiral. Press Start, "
                 + "and Stop when you have finished.")
                .font(.footnote)
                .foregroundStyle(Color(white: 0.3))

            if viewModel.ariaLinkEnabled {
                AriaLinkStatusView(link: viewModel.phoneLink)
            } else {
                Text("Aria relay off: Start and Stop only log times on the phone. "
                     + "Turn on \"Record Aria glasses too\" on the Instructions "
                     + "screen to drive the glasses from here.")
                    .font(.caption)
                    .foregroundStyle(Color(white: 0.45))
            }
        }
        .padding(.horizontal, 20)
        .padding(.top, 8)
    }

    private func setupPanel(layout: CalibMeMarkerLayout,
                            placement: CalibMeMarkerPlacement) -> some View {
        VStack(spacing: 10) {
            Stepper(value: $requestedSideMillimeters, in: Self.sideRange, step: 5) {
                Text(sizeLabel(layout))
                    .font(.callout.monospacedDigit())
                    .foregroundStyle(.black)
            }
            // The size is recorded when Start is tapped, so it must not change
            // while the Mac's answer is pending.
            .disabled(model.stage != .idle)

            if let message = model.message {
                Text(message)
                    .font(.footnote)
                    .foregroundStyle(.red)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            if let last = model.runs.last {
                Text(String(format: "Run %d finished: %.1f s%@",
                            model.runs.count,
                            last.durationSeconds,
                            last.interrupted ? " (interrupted)" : ""))
                    .font(.footnote.monospacedDigit())
                    .foregroundStyle(Color(white: 0.3))
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            Button {
                UIImpactFeedbackGenerator(style: .medium).impactOccurred()
                model.start(placement: placement,
                            link: viewModel.phoneLink,
                            useAria: viewModel.ariaLinkEnabled)
            } label: {
                Text(model.stage == .starting ? "Starting Aria…" : "Start")
                    .font(.headline)
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .disabled(model.stage != .idle)

            if !model.runs.isEmpty {
                HStack(spacing: 16) {
                    Button {
                        model.export()
                    } label: {
                        Label("Export runs (JSON)", systemImage: "doc.badge.gearshape")
                    }
                    ForEach(model.exportedFiles) { file in
                        ShareLink(item: file.url) {
                            Label(file.label, systemImage: "square.and.arrow.up")
                        }
                    }
                    Spacer(minLength: 0)
                }
                .font(.callout)
            }
        }
        .padding(.horizontal, 20)
        .padding(.bottom, 12)
    }

    private func sizeLabel(_ layout: CalibMeMarkerLayout) -> String {
        let base = String(format: "Marker %.0f mm", layout.sideMillimeters)
        return layout.wasClamped ? base + " (largest that fits)" : base
    }

    // MARK: - During a run

    private var recordingBar: some View {
        VStack(spacing: 8) {
            if let started = model.recordingStartedAt {
                // A self-updating timer: it ticks without re-rendering the
                // marker.
                Text(started, style: .timer)
                    .font(.footnote.monospacedDigit())
                    .foregroundStyle(Color(white: 0.6))
            }
            Button {
                UIImpactFeedbackGenerator(style: .medium).impactOccurred()
                model.stop(link: viewModel.phoneLink)
            } label: {
                Text("Stop")
                    .font(.headline)
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .tint(.red)
        }
        .padding(.horizontal, 20)
        .padding(.bottom, 12)
    }
}
