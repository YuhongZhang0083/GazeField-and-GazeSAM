import XCTest
@testable import HeadPoseDistance

/// Timing rules for spoken guidance.
///
/// These matter more than they look. A spoken cue takes about a second to
/// deliver and cannot be skimmed, so the failure modes are talking over
/// yourself, nagging, and — worst — describing a state the participant has
/// already corrected.
final class SpokenGuidanceTests: XCTestCase {

    private var policy = SpokenGuidancePolicy()
    private var state = SpokenGuidancePolicy.State()

    /// `speaking` models an utterance still being delivered — the policy must
    /// never talk over one.
    private func decide(_ phrase: String?, at now: TimeInterval,
                        speaking: Bool = false)
        -> SpokenGuidancePolicy.Decision {
        policy.decide(phrase: phrase, now: now, isSpeaking: speaking, state: &state)
    }

    // MARK: - Speaking at all

    func testSpeaksAFreshCue() {
        XCTAssertEqual(decide("Move closer", at: 0), .speak("Move closer"))
    }

    func testStaysSilentWhenThereIsNothingToSay() {
        XCTAssertEqual(decide(nil, at: 0), .nothing)
        XCTAssertEqual(decide("", at: 1), .nothing)
        XCTAssertEqual(decide("   ", at: 2), .nothing)
    }

    // MARK: - Not talking over itself

    func testDoesNotRepeatTheSameCueImmediately() {
        XCTAssertEqual(decide("Move closer", at: 0), .speak("Move closer"))
        // The state machine re-reports the same condition at 15 Hz.
        for tick in 1...10 {
            XCTAssertEqual(decide("Move closer", at: Double(tick) * 0.066), .nothing,
                           "must not re-speak on every frame")
        }
    }

    func testRepeatsAnUnheededCueOnlyAfterTheRepeatInterval() {
        _ = decide("Move closer", at: 0)
        XCTAssertEqual(decide("Move closer", at: 3.9), .nothing)
        XCTAssertEqual(decide("Move closer", at: 4.1), .speak("Move closer"))
    }

    /// THE bug this replaced. Cues arrive faster than they can be spoken, so
    /// interrupting on every change chopped sentences mid-word and the result
    /// was unintelligible.
    func testNeverTalksOverAnUtteranceInProgress() {
        XCTAssertEqual(decide("Circle your nose around the dot, slowly", at: 0),
                       .speak("Circle your nose around the dot, slowly"))
        // A different, more urgent condition arrives while it is still playing.
        for tick in 1...30 {
            XCTAssertEqual(decide("Move more slowly", at: Double(tick) * 0.066,
                                  speaking: true), .nothing,
                           "must let the sentence finish")
        }
        // Once it ends, and after the quiet gap, the new cue is delivered.
        _ = decide("Move more slowly", at: 2.0)
        XCTAssertEqual(decide("Move more slowly", at: 2.5),
                       .speak("Move more slowly"))
    }

    func testLeavesAQuietGapAfterSpeechEnds() {
        XCTAssertEqual(decide("Move closer", at: 0), .speak("Move closer"))
        _ = decide("Move more slowly", at: 1.0, speaking: true)   // still talking
        // Speech has just ended; two cues must not run into one breath.
        XCTAssertEqual(decide("Move more slowly", at: 1.2), .nothing)
        XCTAssertEqual(decide("Move more slowly", at: 1.8),
                       .speak("Move more slowly"))
    }

    /// The gap is measured from when speech *ended*, so a long phrase is not
    /// penalised by having its gap counted from when it started.
    func testGapIsMeasuredFromTheEndOfSpeechNotItsStart() {
        _ = decide("Circle your nose around the dot, slowly", at: 0)
        // Three seconds of delivery.
        for tick in stride(from: 0.1, to: 3.0, by: 0.1) {
            _ = decide(nil, at: tick, speaking: true)
        }
        _ = decide("Move closer", at: 3.0)     // first frame after it ends
        XCTAssertEqual(decide("Move closer", at: 3.1), .nothing,
                       "still inside the quiet gap")
        XCTAssertEqual(decide("Move closer", at: 3.6), .speak("Move closer"))
    }

    // MARK: - Stale cues

    /// A cleared condition simply stops anything further being said. The
    /// utterance in flight is allowed to finish: a cue that lands a second late
    /// is much better than one chopped mid-word.
    func testClearingTheConditionStopsFurtherSpeech() {
        _ = decide("Move closer", at: 0)
        XCTAssertEqual(decide(nil, at: 0.4, speaking: true), .nothing)
        XCTAssertEqual(decide(nil, at: 1.0), .nothing)
        XCTAssertEqual(decide(nil, at: 5.0), .nothing)
    }

    func testStopsRepeatingACueTheParticipantIsIgnoring() {
        var now = 0.0
        var spoken = 0
        while now < 30 {
            if case .speak = decide("Move closer", at: now) { spoken += 1 }
            now += 0.5
        }
        // Repeats for a while, then gives up rather than nagging for 30 s.
        XCTAssertGreaterThanOrEqual(spoken, 2)
        XCTAssertLessThanOrEqual(spoken, 4,
                                 "an unheeded cue must stop repeating")
    }

    func testANewConditionSpeaksEvenAfterAnEarlierOneWentStale() {
        var now = 0.0
        while now < 20 { _ = decide("Move closer", at: now); now += 0.5 }
        // Different condition: must be heard, staleness applies per-cue.
        XCTAssertEqual(decide("Move more slowly", at: 20.5),
                       .speak("Move more slowly"))
    }

    func testResetClearsSuppressionBetweenSessions() {
        _ = decide("Move closer", at: 0)
        XCTAssertEqual(decide("Move closer", at: 0.5), .nothing)
        SpokenGuidancePolicy.reset(&state)
        XCTAssertEqual(decide("Move closer", at: 0.6), .speak("Move closer"))
    }

    // MARK: - Phrasing

    func testCorrectiveFeedbackOutranksThePhaseInstruction() {
        XCTAssertEqual(
            SpokenPhrase.choose(instruction: "Hold still", feedback: "Move more slowly"),
            "Move more slowly")
    }

    func testFallsBackToTheInstructionWhenThereIsNoFeedback() {
        XCTAssertEqual(SpokenPhrase.choose(instruction: "Hold still", feedback: nil),
                       "Hold still")
    }

    /// Cues that reference something on screen are useless to someone who is
    /// deliberately not looking at the screen.
    func testVisualReferencesAreRephrased() {
        XCTAssertEqual(SpokenPhrase.forDisplay("Other way — follow the arrow"),
                       "Other way")
        XCTAssertEqual(SpokenPhrase.forDisplay("Drifting off-axis — follow the arrow"),
                       "Back toward the centre")
    }

    func testPhasePlumbingIsNotSpokenAloud() {
        for silent in ["Face straight ahead to begin", "Return to center", "Done"] {
            XCTAssertNil(SpokenPhrase.forDisplay(silent),
                         "\(silent) is screen furniture, not a correction")
        }
    }

    /// An em dash is read as a pause of unpredictable length.
    func testEmDashesBecomeCommas() {
        XCTAssertEqual(SpokenPhrase.forDisplay("Phone moved — hold it still"),
                       "Hold the phone still")
        XCTAssertFalse(SpokenPhrase.forDisplay("Move closer")?.contains("—") ?? true)
    }

    func testEmptyAndNilPassThroughAsNothingToSay() {
        XCTAssertNil(SpokenPhrase.forDisplay(nil))
        XCTAssertNil(SpokenPhrase.forDisplay(""))
        XCTAssertNil(SpokenPhrase.choose(instruction: "", feedback: nil))
    }

    // MARK: - A realistic sequence

    /// Distance drifts, the participant corrects, then moves too fast. The
    /// participant should hear three things, not thirty.
    func testARealisticSequenceIsNotChatty() {
        var spoken: [String] = []
        var speakingUntil = 0.0
        func step(_ phrase: String?, _ now: TimeInterval) {
            let busy = now < speakingUntil
            if case .speak(let text) = decide(phrase, at: now, speaking: busy) {
                spoken.append(text)
                speakingUntil = now + 1.0          // ~1 s to deliver a short cue
            }
        }
        var now = 0.0
        for _ in 0..<20 { step("Move closer", now); now += 0.066 }   // ~1.3 s
        for _ in 0..<20 { step(nil, now); now += 0.066 }             // corrected
        for _ in 0..<40 { step("Move more slowly", now); now += 0.066 }
        for _ in 0..<30 { step(nil, now); now += 0.066 }

        XCTAssertEqual(spoken, ["Move closer", "Move more slowly"])
    }

    /// With delivery modelled, a cue held for a long time is repeated a few
    /// times and then dropped — never stacked up into a backlog.
    func testUnheededCueDoesNotBuildABacklog() {
        var spoken = 0
        var speakingUntil = 0.0
        var now = 0.0
        while now < 30 {
            let busy = now < speakingUntil
            if case .speak = decide("Move closer", at: now, speaking: busy) {
                spoken += 1
                speakingUntil = now + 1.0
            }
            now += 0.066
        }
        XCTAssertGreaterThanOrEqual(spoken, 2)
        XCTAssertLessThanOrEqual(spoken, 4)
    }
}
