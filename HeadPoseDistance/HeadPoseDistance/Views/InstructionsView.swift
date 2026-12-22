import SwiftUI

/// Screen 2: experiment instructions (exact wording per protocol).
struct InstructionsView: View {
    @EnvironmentObject private var viewModel: MeasurementViewModel

    /// Rules that hold for both protocols.
    private let instructions: [String] = [
        "Place the phone on a stable stand whenever possible.",
        "Keep the phone stationary and approximately vertical.",
        "Position your face approximately 30–60 cm from the phone.",
        "Look continuously at the red dot in the center of the screen.",
        "Keep your torso approximately still.",
        "Move only your head slowly and smoothly.",
        "Do not move the phone to follow your head."
    ]

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    Text("Instructions")
                        .font(.largeTitle.bold())
                        .padding(.top, 24)

                    ForEach(Array(instructions.enumerated()), id: \.offset) { index, text in
                        HStack(alignment: .top, spacing: 12) {
                            Text("\(index + 1)")
                                .font(.callout.monospacedDigit().bold())
                                .frame(width: 28, height: 28)
                                .background(Circle().fill(Color.accentColor.opacity(0.25)))
                            Text(text)
                                .font(.body)
                        }
                    }

                    protocolSection
                    setupOptionsSection
                    calibMeSection
                }
                .padding(.horizontal, 24)
            }

            Button {
                viewModel.beginMeasurement()
            } label: {
                Text("Begin Measurement")
                    .font(.headline)
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .padding(24)
        }
    }

    /// Protocol chooser plus the instructions specific to it. The choice lives
    /// here as well as on the measurement screen so the participant reads the
    /// steps for the protocol they are actually about to perform — the two
    /// ask for genuinely different movements.
    private var protocolSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Divider().padding(.vertical, 4)

            Text("Recording protocol")
                .font(.headline)

            Picker("Protocol", selection: $viewModel.recordingMode) {
                ForEach(RecordingMode.allCases) { mode in
                    Text(mode.displayName).tag(mode)
                }
            }
            .pickerStyle(.segmented)

            ForEach(Array(protocolSteps.enumerated()), id: \.offset) { _, text in
                HStack(alignment: .top, spacing: 10) {
                    Image(systemName: "circle.fill")
                        .font(.system(size: 5))
                        .padding(.top, 7)
                        .foregroundStyle(.secondary)
                    Text(text).font(.callout)
                }
            }

            Text("The red dot never moves, and it is the only thing you should ever look at. No other fixation targets appear.")
                .font(.footnote)
                .foregroundStyle(.secondary)
                .padding(.top, 2)
                .padding(.bottom, 8)
        }
    }

    /// Setup options: speech, the head-model eyes, and the Aria relay.
    ///
    /// All live on the setup screen because each has to be settled before a run
    /// starts — discovering the relay is down, or that a display choice is
    /// wrong, at the fixation dot wastes a participant.
    private var setupOptionsSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Divider().padding(.vertical, 4)

            Toggle(isOn: $viewModel.speechEnabled) {
                Text("Speak corrections aloud").font(.headline)
            }
            Text("Cues like \"move closer\" appear while you are holding the dot "
                 + "with your eyes, so they cannot be read. They are spoken instead.")
                .font(.footnote)
                .foregroundStyle(.secondary)

            if viewModel.speechEnabled {
                VoicePickerView(speech: viewModel.spokenGuidance)
                    .padding(.bottom, 4)
            }

            Toggle(isOn: $viewModel.showsEyes) {
                Text("Show eyes on the head model").font(.headline)
            }
            Text("The eyes make small tilts of the head far easier to read, and "
                 + "they follow the dot, so they show the eye angle the session "
                 + "is measuring. Turn them off if the moving pupils distract "
                 + "from the fixation dot.")
                .font(.footnote)
                .foregroundStyle(.secondary)
                .padding(.bottom, 4)

            Toggle(isOn: $viewModel.ariaLinkEnabled) {
                Text("Record Aria glasses too").font(.headline)
            }

            if viewModel.ariaLinkEnabled {
                AriaLinkStatusView(link: viewModel.phoneLink)
                Text("Connect the iPhone to the Mac with the USB-C cable and run "
                     + "`aria_dual_stream.py --phone-link`. Start and Stop here will "
                     + "then drive the glasses, and recording will refuse to begin "
                     + "unless the glasses are confirmed rolling.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .padding(.bottom, 8)
            }
        }
    }

    /// Entry to the plain CalibMe marker mode.
    ///
    /// A separate screen rather than a third recording protocol: it shows an
    /// ArUco marker instead of the red dot and records no head pose, so none of
    /// the instructions above apply to it. It sits below the Aria toggle
    /// because it uses the same relay.
    private var calibMeSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Divider().padding(.vertical, 4)

            Text("CalibMe marker mode")
                .font(.headline)

            Text("Shows one ArUco marker (DICT_4X4_250 #128) on a white screen, "
                 + "to replicate the CalibMe collection step. You start and stop "
                 + "it yourself; there is no guidance and no head-pose recording. "
                 + "The calibration labels come from the marker in the Aria RGB "
                 + "video, so turn on \"Record Aria glasses too\" above first.")
                .font(.footnote)
                .foregroundStyle(.secondary)

            Button {
                viewModel.openCalibMeMarker()
            } label: {
                Label("Open CalibMe Marker Mode", systemImage: "qrcode")
            }
            .buttonStyle(.bordered)
            .padding(.bottom, 8)
        }
    }

    private var protocolSteps: [String] {
        switch viewModel.recordingMode {
        case .freeExploration:
            return [
                "Look at the red dot and keep looking at it. Your eyes never leave it — only your head moves.",
                "Slowly circle your nose around the dot, as if drawing rings on the wall behind the phone. Make each circle a little wider than the last.",
                "A small map appears around the red dot showing the field of head directions. It glows green where you have been, and you feel a small tap as each new patch is covered.",
                "The map is small enough to read without looking away from the dot — keep your eyes on the dot and take it in with the same look.",
                "Keep moving until the map is filled in. There is nothing to aim at or match — just cover the whole area. Any correction you need is spoken aloud, so you never have to read anything.",
                "Go slowly. Fast movements are not counted, so rushing fills the map more slowly, not faster.",
                "There is no time limit and no fixed sequence. Any order is fine."
            ]
        case .eightSpoke:
            return [
                "You will be guided to move your head up, down, left, right, and then to the four diagonals.",
                "An arrow shows each direction. Turn your head that way slowly, and hold it there until the ring around the centre fills.",
                "Return your head to centre between every direction, and hold there briefly.",
                "Each direction advances only when you actually reach it — never on a timer."
            ]
        }
    }
}
