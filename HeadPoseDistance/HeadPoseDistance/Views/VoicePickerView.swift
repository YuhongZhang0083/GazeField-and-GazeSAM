import AVFoundation
import SwiftUI

/// Voice choice, with a sample.
///
/// A view of its own, holding `@ObservedObject`, because `SpokenGuidance` is
/// nested inside the view model. A nested ObservableObject does not republish
/// through its parent, so a picker written inline in a view that observes only
/// the view model writes the new value and then re-renders from the stale one —
/// which looks exactly like the selection refusing to take.
///
/// The choice is offered rather than made in code because the gap between a
/// compact and a premium voice is large, entirely subjective, and only the
/// person listening can judge it.
struct VoicePickerView: View {
    @ObservedObject var speech: SpokenGuidance

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Picker("Voice", selection: $speech.selectedVoiceIdentifier) {
                    ForEach(speech.availableVoices, id: \.identifier) { voice in
                        Text(speech.describe(voice))
                            .tag(Optional(voice.identifier))
                    }
                }
                .pickerStyle(.menu)
                Spacer()
                Button("Hear it") { speech.previewSelectedVoice() }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }

            if speech.isUsingNonEnglishVoice {
                Text("This voice is not English, but the cues are. Pick an "
                     + "English voice from the list.")
                    .font(.footnote)
                    .foregroundStyle(.orange)
            }

            if speech.isUsingCompactVoice {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Only basic English voices are visible, which sound robotic.")
                        .foregroundStyle(.orange)
                    Text("If you downloaded a Premium voice and it is not listed, "
                         + "**force-quit and reopen the app** — iOS caches the voice "
                         + "list for the lifetime of a process. **Siri voices do not "
                         + "work in third-party apps**; the voice must come from the "
                         + "plain English list in Settings → Accessibility → Spoken "
                         + "Content → Voices.")
                        .foregroundStyle(.secondary)
                    Text(speech.voiceInventory)
                        .foregroundStyle(.secondary)
                        .font(.caption.monospaced())
                }
                .font(.footnote)
            }
        }
        .onAppear { speech.refreshVoices() }
    }
}
