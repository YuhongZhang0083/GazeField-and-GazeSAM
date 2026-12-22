import Foundation

/// Decides *what* to say and *when*, with no dependency on a speech engine so
/// the timing rules can be tested directly.
///
/// ## Why speech at all
///
/// The corrective cues — "move closer", "move more slowly" — are exactly the
/// ones the participant cannot read. They appear while the head is moving and
/// the eyes are fixating a dot, and reading them means breaking the fixation
/// that the whole recording depends on. The same reasoning already moved the
/// coverage display onto the dot; text that must be read during a sweep is text
/// that cannot be used.
///
/// ## Why the timing rules are the hard part
///
/// A naive "speak the current instruction" reads the state machine aloud at
/// 15 Hz. The rules below exist because a spoken cue has three properties that
/// on-screen text does not: it takes about a second to deliver, it cannot be
/// ignored, and it is *stale by the time it finishes* if the participant has
/// already corrected.
struct SpokenGuidancePolicy {

    /// How long the same phrase must wait before being repeated. Long enough
    /// that a participant who is slow to correct is not nagged every second.
    var repeatInterval: TimeInterval = 4.0

    /// Quiet gap after an utterance ends, before another may start. Short,
    /// because nothing can now be interrupted — this only stops two cues
    /// running together into one breath.
    var minimumGap: TimeInterval = 0.45

    /// A cue is dropped rather than spoken if its condition has already been
    /// true this long — it means the participant is not responding to it, and
    /// repeating it is noise.
    var stalenessLimit: TimeInterval = 12.0

    struct State: Equatable {
        var lastPhrase: String?
        var lastSpokenAt: TimeInterval?
        /// When the last utterance actually finished, so the quiet gap is
        /// measured from the end of speech rather than its start.
        var lastFinishedAt: TimeInterval?
        /// Whether speech was in progress at the previous call, so the end of
        /// an utterance is detected as a transition rather than inferred.
        var wasSpeaking = false
        var conditionSince: TimeInterval?
    }

    enum Decision: Equatable {
        /// Speak this. Nothing is playing, so nothing is cut off.
        case speak(String)
        /// Leave things as they are.
        case nothing
    }

    /// - Parameters:
    ///   - phrase: what the guidance wants said now, or nil/empty for nothing.
    ///   - now: monotonic time.
    ///   - isSpeaking: whether an utterance is still being delivered.
    ///
    /// **Nothing is ever interrupted.** An earlier version cut the current
    /// utterance short whenever the guidance changed, reasoning that a cue
    /// describing a condition the participant had already fixed was worse than
    /// silence. In practice that is not what it sounds like: cues arrive faster
    /// than they can be spoken, so sentences were chopped mid-word and the
    /// result was unintelligible. A cue that finishes a second late is far
    /// better than one that never finishes at all. The re-evaluation happens
    /// after it ends instead.
    func decide(phrase: String?, now: TimeInterval, isSpeaking: Bool,
                state: inout State) -> Decision {
        let wanted = phrase?.trimmingCharacters(in: .whitespacesAndNewlines)

        // Let the current sentence finish, whatever has changed underneath.
        if isSpeaking {
            state.wasSpeaking = true
            state.lastFinishedAt = nil
            return .nothing
        }
        // The quiet gap is anchored to the speaking -> silent *transition*, not
        // to the first silent frame we happen to observe. Inferring it from the
        // latter makes the gap depend on how often this is called, which for a
        // sparse caller restarts the gap long after the audio actually ended.
        if state.wasSpeaking {
            state.wasSpeaking = false
            state.lastFinishedAt = now
        }

        guard let wanted, !wanted.isEmpty else {
            state.lastPhrase = nil
            state.conditionSince = nil
            return .nothing
        }

        let changed = wanted != state.lastPhrase
        if changed {
            state.conditionSince = now
        } else if let since = state.conditionSince,
                  now - since > stalenessLimit {
            // Same cue, unheeded for a long time. Stop repeating it.
            return .nothing
        }

        if let finished = state.lastFinishedAt, now - finished < minimumGap {
            return .nothing
        }
        if !changed, let last = state.lastSpokenAt, now - last < repeatInterval {
            return .nothing
        }

        state.lastPhrase = wanted
        state.lastSpokenAt = now
        state.lastFinishedAt = nil
        state.wasSpeaking = false
        return .speak(wanted)
    }

    /// Resets between recordings so a new session does not inherit the
    /// suppression state of the previous one.
    static func reset(_ state: inout State) {
        state = State()
    }
}

/// Maps the on-screen guidance vocabulary onto phrasing that works aloud.
///
/// The display strings are mostly already short and imperative, so most pass
/// through. The exceptions are the ones that reference something visual, or
/// that a synthesiser mangles.
enum SpokenPhrase {

    /// Cues that make no sense heard rather than seen, and are better omitted
    /// than spoken. "Follow the arrow" is useless to someone who is deliberately
    /// not looking at the arrow.
    private static let suppressed: Set<String> = [
        "Face straight ahead to begin",
        "Return to center",
        "Done",
    ]

    private static let overrides: [String: String] = [
        "Other way — follow the arrow": "Other way",
        "Drifting off-axis — follow the arrow": "Back toward the centre",
        "Phone moved — hold it still": "Hold the phone still",
        "Circle your nose around the dot, slowly": "Circle your nose around the dot, slowly",
        "Face not tracked": "Face not detected",
        "Recenter your face": "Recentre your face",
    ]

    /// The phrase to speak for a display string, or nil to stay silent.
    static func forDisplay(_ display: String?) -> String? {
        guard let display else { return nil }
        let trimmed = display.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !suppressed.contains(trimmed) else { return nil }
        if let override = overrides[trimmed] { return override }
        // An em dash is read as a pause of unpredictable length; a comma is not.
        return trimmed.replacingOccurrences(of: " — ", with: ", ")
    }

    /// What to say given both channels. Corrective feedback wins: it is the
    /// thing the participant is doing wrong *now*, whereas the instruction
    /// describes the phase they are in.
    static func choose(instruction: String?, feedback: String?) -> String? {
        forDisplay(feedback) ?? forDisplay(instruction)
    }
}
