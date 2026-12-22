import AVFoundation
import Foundation

/// Speaks the guidance cues the participant cannot read while fixating.
///
/// Thin wrapper: `SpokenGuidancePolicy` decides what and when, this only
/// performs it. The split keeps the timing rules testable without a speech
/// engine.
@MainActor
final class SpokenGuidance: ObservableObject {

    @Published var isEnabled: Bool = true {
        didSet {
            guard isEnabled != oldValue else { return }
            if !isEnabled { stop() }
        }
    }

    /// Last phrase actually spoken, so the operator can see on the debug view
    /// what the participant just heard.
    @Published private(set) var lastSpoken: String?

    /// Which voice is in use, so the debug view can show it. Enhanced and
    /// premium voices are downloads, not built in, so the same code produces
    /// noticeably different audio on two devices and it is worth being able to
    /// see which one you got.
    @Published private(set) var voiceDescription: String = "system default"

    /// Installed voices for the user's language, best quality first. Offered
    /// as a choice because quality varies enormously between them and only the
    /// person listening can judge it.
    @Published private(set) var availableVoices: [AVSpeechSynthesisVoice] = []

    /// Chosen voice identifier, persisted. Nil means "use the best available".
    @Published var selectedVoiceIdentifier: String? {
        didSet {
            guard selectedVoiceIdentifier != oldValue else { return }
            UserDefaults.standard.set(selectedVoiceIdentifier, forKey: Self.voiceKey)
            voice = resolveVoice()
            voiceDescription = describe(voice)
        }
    }

    private static let voiceKey = "spokenGuidance.voiceIdentifier"

    private let synthesizer = AVSpeechSynthesizer()
    private var policy = SpokenGuidancePolicy()
    private var state = SpokenGuidancePolicy.State()
    private var sessionConfigured = false
    private var voice: AVSpeechSynthesisVoice?

    init() {
        selectedVoiceIdentifier =
            UserDefaults.standard.string(forKey: Self.voiceKey)
        refreshVoices()
    }

    /// Re-reads the installed voices. Worth calling when the setup screen
    /// appears: a voice downloaded in Settings while the app was running does
    /// not otherwise show up.
    func refreshVoices() {
        availableVoices = Self.voicesForCurrentLanguage()
        voice = resolveVoice()
        voiceDescription = describe(voice)
        // Pin the resolved voice as the explicit selection. Left nil, the
        // picker has no tag matching its binding and renders blank, which reads
        // as the control being broken rather than as "nothing chosen yet".
        if selectedVoiceIdentifier == nil, let identifier = voice?.identifier,
           availableVoices.contains(where: { $0.identifier == identifier }) {
            selectedVoiceIdentifier = identifier
        }
    }

    /// Speaks a sample so the voice can be judged before a session, which is
    /// the only way to choose one.
    func previewSelectedVoice() {
        configureAudioSessionIfNeeded()
        synthesizer.stopSpeaking(at: .immediate)
        // The same wording a participant would hear, so the sample is a fair
        // test of the voice rather than of a phrase it happens to handle well.
        let utterance = AVSpeechUtterance(string: "Move closer. Move more slowly.")
        utterance.voice = voice
        utterance.rate = rate
        synthesizer.speak(utterance)
    }

    /// True when nothing better than the built-in compact voice is installed —
    /// the case that makes the guidance sound robotic, and which the app cannot
    /// fix on the participant's behalf.
    var isUsingCompactVoice: Bool {
        guard let voice else { return true }
        return voice.quality == .default
    }

    /// The selected voice cannot pronounce the cues, because they are English
    /// and it is not. Worth calling out separately from "sounds robotic".
    var isUsingNonEnglishVoice: Bool {
        guard let voice else { return false }
        return !voice.language.hasPrefix("en")
    }

    /// What the app can actually see, for when a downloaded voice does not turn
    /// up. Without this the only visible symptom is "my voice is missing", and
    /// the two causes — not visible to third-party apps, versus not yet
    /// re-scanned — are indistinguishable.
    var voiceInventory: String {
        let all = AVSpeechSynthesisVoice.speechVoices()
        let english = all.filter { $0.language.hasPrefix("en") }
        let enhanced = english.filter { $0.quality == .enhanced }.count
        let premium = english.filter { $0.quality == .premium }.count
        return "\(all.count) voices visible, \(english.count) English "
             + "— \(premium) premium, \(enhanced) enhanced"
    }

    /// The platform default. An earlier version raised this to 0.52 to land
    /// cues sooner, which mostly made the compact voice harder to follow;
    /// clarity matters more than a fraction of a second here.
    private let rate: Float = AVSpeechUtteranceDefaultSpeechRate

    // MARK: - Lifecycle

    /// Called when a recording starts, so suppression state does not carry over
    /// from the previous session.
    func beginSession() {
        SpokenGuidancePolicy.reset(&state)
        lastSpoken = nil
        configureAudioSessionIfNeeded()
    }

    func stop() {
        synthesizer.stopSpeaking(at: .immediate)
    }

    func endSession() {
        stop()
        SpokenGuidancePolicy.reset(&state)
    }

    // MARK: - Driving

    /// Offer the current guidance. Safe to call every frame; the policy decides
    /// whether anything is actually said.
    func update(instruction: String?, feedback: String?,
                now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        guard isEnabled else { return }
        let phrase = SpokenPhrase.choose(instruction: instruction, feedback: feedback)

        switch policy.decide(phrase: phrase, now: now,
                             isSpeaking: synthesizer.isSpeaking, state: &state) {
        case .nothing:
            break
        case .speak(let text):
            configureAudioSessionIfNeeded()
            let utterance = AVSpeechUtterance(string: text)
            utterance.voice = voice
            utterance.rate = rate
            utterance.postUtteranceDelay = 0
            synthesizer.speak(utterance)
            lastSpoken = text
        }
    }

    // MARK: - Voice selection

    /// Picks the best-sounding installed voice for the user's language.
    ///
    /// The default `AVSpeechSynthesisVoice(language:)` returns a *compact*
    /// voice — the small, robotic one. iOS also ships `.enhanced` and
    /// `.premium` variants that sound markedly better, but they are optional
    /// downloads, so they have to be looked for rather than assumed.
    ///
    /// If none is installed the compact voice is still used; the participant
    /// gets worse audio, not none. Installing a better one is a device setting:
    /// Settings → Accessibility → Spoken Content → Voices.
    static func rank(_ quality: AVSpeechSynthesisVoiceQuality) -> Int {
        switch quality {
        case .premium: return 3
        case .enhanced: return 2
        default: return 1
        }
    }

    /// The cue phrases are hardcoded English, so the voice has to be an English
    /// one. Matching the *device* locale, as an earlier version did, picks a
    /// voice for whatever language the phone is set to and then hands it English
    /// text to pronounce — which is wrong whenever the two differ, and sounds
    /// like it.
    static let cueLanguage = "en-US"

    /// Every installed voice, English first and best quality first inside that.
    ///
    /// Deliberately unfiltered. Filtering by language hid voices from the picker
    /// with no indication they existed, which made a missing voice impossible to
    /// tell apart from a voice the app could not see at all.
    private static func voicesForCurrentLanguage() -> [AVSpeechSynthesisVoice] {
        AVSpeechSynthesisVoice.speechVoices().sorted { a, b in
            let englishA = a.language.hasPrefix("en")
            let englishB = b.language.hasPrefix("en")
            if englishA != englishB { return englishA }
            if rank(a.quality) != rank(b.quality) {
                return rank(a.quality) > rank(b.quality)
            }
            let exactA = a.language == cueLanguage
            let exactB = b.language == cueLanguage
            if exactA != exactB { return exactA }
            return a.name < b.name
        }
    }

    private func resolveVoice() -> AVSpeechSynthesisVoice? {
        if let identifier = selectedVoiceIdentifier,
           let chosen = availableVoices.first(where: { $0.identifier == identifier }) {
            return chosen
        }
        // Best English voice, since the cues are English. The sort already puts
        // English first, so this is the head of the list — but be explicit
        // rather than relying on the ordering.
        return availableVoices.first { $0.language.hasPrefix("en") }
            ?? AVSpeechSynthesisVoice(language: Self.cueLanguage)
    }

    func describe(_ voice: AVSpeechSynthesisVoice?) -> String {
        guard let voice else { return "system default" }
        let quality: String
        switch voice.quality {
        case .premium: quality = "premium"
        case .enhanced: quality = "enhanced"
        default: quality = "compact"
        }
        let language = voice.language.hasPrefix("en") ? "" : " · \(voice.language)"
        return "\(voice.name) (\(quality))\(language)"
    }

    // MARK: - Audio session

    /// `.playback` rather than `.ambient` so the cues are still audible with the
    /// ring switch silenced — a participant cannot be expected to notice that
    /// their phone is on mute, and a silent instruction is worse than none.
    /// Other audio is ducked rather than stopped.
    private func configureAudioSessionIfNeeded() {
        guard !sessionConfigured else { return }
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, mode: .spokenAudio,
                                    options: [.duckOthers])
            try session.setActive(true)
            sessionConfigured = true
        } catch {
            // Non-fatal: the on-screen text remains, so the session continues
            // without audio rather than failing.
            print("[speech] audio session unavailable: \(error.localizedDescription)")
        }
    }
}
