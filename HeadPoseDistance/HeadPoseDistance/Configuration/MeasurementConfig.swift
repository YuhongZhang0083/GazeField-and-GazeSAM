import Foundation

/// Central configuration for all measurement, filtering, validation, and
/// protocol parameters. Nothing in the UI or pipeline hard-codes thresholds;
/// everything reads from this structure so parameters can be tuned in one
/// place and are exported with every session for reproducibility.
struct MeasurementConfig: Codable, Equatable {

    // MARK: - Distance validity range (meters)

    /// Minimum plausible camera-to-face distance. Depth values below this are
    /// rejected as invalid (sensor noise, occlusion by a hand, etc.).
    var minValidDistanceMeters: Double = 0.15

    /// Maximum plausible camera-to-face distance for this protocol.
    var maxValidDistanceMeters: Double = 1.00

    // MARK: - TrueDepth ROI sampling

    /// Half-width of the square region of interest sampled from the depth map,
    /// in depth-map pixels. The ROI is (2r+1) x (2r+1) pixels centered on the
    /// projected face-reference point (approximately the nose bridge / mid-face).
    var depthROIRadiusPixels: Int = 8

    /// Minimum number of valid depth pixels required inside the ROI for the
    /// surface-distance estimate to be considered usable.
    var minValidDepthPixelCount: Int = 20

    /// Minimum fraction of valid pixels inside the ROI.
    var minValidDepthPixelRatio: Double = 0.20

    /// Maximum allowed disagreement between the TrueDepth ROI median and the
    /// ARKit head-reference forward depth. Larger disagreement means the ROI
    /// projection likely landed off the face, so the surface value is marked
    /// unavailable rather than fabricated.
    var depthConsistencyToleranceMeters: Double = 0.10

    // MARK: - Distance filtering

    /// Number of most-recent valid samples used by the median filter.
    var medianFilterWindowSize: Int = 5

    /// Exponential-moving-average smoothing factor (0 < alpha <= 1).
    var emaAlpha: Double = 0.2

    // MARK: - Distance stability thresholds

    /// Absolute deviation from the neutral baseline that triggers a warning.
    var distanceDeviationWarningMeters: Double = 0.02

    /// Fractional deviation from the neutral baseline that triggers a warning.
    var distanceDeviationWarningFraction: Double = 0.05

    /// Absolute deviation from the neutral baseline (head-reference distance,
    /// which is stable under head rotation) beyond which a sample is rejected
    /// outright — the participant physically moved closer/farther from the
    /// screen rather than merely rotating the head. Tight, because the whole
    /// point of the guided protocol is to hold the neutral distance.
    var distanceDeviationRejectMeters: Double = 0.04

    /// Lateral/vertical face displacement from the neutral position beyond
    /// which a sample is rejected (the face slid out of the fixed bounds).
    var lateralDeviationRejectMeters: Double = 0.05

    // MARK: - Neutral capture

    /// Length of the neutral-pose capture window in seconds.
    var neutralCaptureDurationSeconds: Double = 2.0

    /// Minimum number of accepted samples for a valid neutral capture.
    var neutralMinSampleCount: Int = 30

    /// Maximum median head angular velocity during neutral capture (deg/s).
    var neutralMaxAngularVelocityDegPerSec: Double = 10.0

    /// Maximum allowed (max - min) head-reference distance range during
    /// neutral capture (meters).
    var neutralMaxDistanceRangeMeters: Double = 0.02

    /// Minimum fraction of neutral-capture samples during which the phone was
    /// stable.
    var neutralMinPhoneStableRatio: Double = 0.8

    // MARK: - Head motion limits during recording

    /// Head angular velocity above which a sample is rejected (deg/s).
    /// Slow deliberate head rotation is expected to stay well below this.
    var maxHeadAngularVelocityDegPerSec: Double = 120.0

    // MARK: - Phone motion thresholds (Core Motion)

    /// Rotation-rate magnitude (rad/s) above which movement is "minor".
    var phoneRotationRateMinorRadPerSec: Double = 0.05

    /// Rotation-rate magnitude (rad/s) above which movement is "excessive".
    var phoneRotationRateExcessiveRadPerSec: Double = 0.30

    /// User-acceleration magnitude (g) above which movement is "minor".
    var phoneAccelerationMinorG: Double = 0.02

    /// User-acceleration magnitude (g) above which movement is "excessive".
    var phoneAccelerationExcessiveG: Double = 0.10

    /// Attitude change from the recording-start reference (degrees) above
    /// which movement is "excessive" (the stand/phone was rotated).
    var phoneAttitudeChangeExcessiveDegrees: Double = 3.0

    // MARK: - Phone motion smoothing (PhoneStabilityFilter)

    /// EMA smoothing factor for the phone rotation-rate and acceleration
    /// magnitudes before stability classification. Lower = smoother / less
    /// twitchy (0 < alpha <= 1).
    var phoneMotionSmoothingAlpha: Double = 0.25

    /// The smoothed signal must read excessive continuously for this long
    /// before the filter reports `.excessive` (debounce-in).
    var phoneExcessiveEnterSeconds: Double = 0.35

    /// Once excessive, the signal must read calm continuously for this long
    /// before the verdict is released (debounce-out / hysteresis).
    var phoneExcessiveExitSeconds: Double = 0.7

    // MARK: - Recording protocol timing (legacy)

    /// Legacy fixed-schedule hold time. No longer drives stage progression —
    /// the guided protocol is pose-driven (see below). Kept so exported
    /// configurations remain comparable across app versions.
    var directionHoldSeconds: Double = 1.8

    /// Legacy fixed-schedule center hold time (same note as above).
    var centerHoldSeconds: Double = 1.2

    // MARK: - Guided protocol (pose-driven stage progression)

    /// The pose must stay inside the target angular range for this long
    /// before a directional stage counts as completed.
    var targetHoldSeconds: Double = 1.2

    /// The head must stay near neutral for this long before the next
    /// directional stage begins.
    var neutralHoldSeconds: Double = 0.8

    /// Fraction of the target angle at which the user counts as having
    /// started moving (instructing → moving).
    var movementStartFraction: Double = 0.15

    /// Rotation opposite to the requested direction beyond which the UI shows
    /// wrong-direction feedback (degrees).
    var wrongDirectionThresholdDegrees: Double = 8.0

    /// Head angular velocity above which the guidance asks the user to slow
    /// down (deg/s). Distinct from the much higher sample-rejection limit.
    var guidedMaxAngularVelocityDegPerSec: Double = 45.0

    /// Generous per-stage timeout. Expiry NEVER auto-completes a stage — it
    /// records a timeout transition and restarts the stage (failure/retry).
    var stageTimeoutSeconds: Double = 30.0

    /// A gap between pipeline updates longer than this (app backgrounded,
    /// user pressed Pause) resets in-progress hold timers instead of counting
    /// the gap as held time.
    var updateGapResetSeconds: Double = 0.5

    // MARK: - Guided protocol distance boundary

    /// Deviation from the neutral baseline distance (head-reference, stable
    /// under head rotation) beyond which guided progression pauses and shows
    /// "move closer/farther" (meters). Hysteresis: resuming requires coming
    /// back within `guidedDistanceExitBandMeters`. Kept in step with
    /// `distanceDeviationRejectMeters` so the moment progression pauses is
    /// also the moment samples start being rejected.
    var guidedDistanceBandMeters: Double = 0.04

    /// The deviation must fall back below this before a distance pause lifts.
    /// Must be < `guidedDistanceBandMeters` (hysteresis gap prevents flicker).
    var guidedDistanceExitBandMeters: Double = 0.03

    /// The deviation must stay beyond the band this long before pausing
    /// (temporal stability — a single noisy frame never pauses).
    var distancePauseEnterSeconds: Double = 0.5

    /// The deviation must stay inside the exit band this long before
    /// resuming.
    var distancePauseExitSeconds: Double = 0.6

    // MARK: - Face alignment (pre-neutral positioning aid)

    /// Preferred absolute face distance range before a neutral baseline
    /// exists (meters). Used by the alignment boundary to say "move
    /// closer/farther" during setup.
    var preferredMinDistanceMeters: Double = 0.30
    var preferredMaxDistanceMeters: Double = 0.55

    /// Lateral/vertical face offset beyond which the alignment boundary asks
    /// the user to re-center (meters). Measured from the NEUTRAL face position
    /// once a neutral baseline exists (the fixed up/down/left/right bounds for
    /// the turning phase), and from the camera axis before that.
    var lateralOffsetToleranceMeters: Double = 0.05

    // MARK: - Screen-offset calibration

    /// Number of stable TrueDepth samples collected for the optional
    /// one-point screen-distance offset calibration.
    var offsetCalibrationSampleCount: Int = 45

    // MARK: - Head-direction targets

    /// Rotation the participant is asked to reach for each directional phase
    /// (degrees along the target axis). Diagonal phases use the same magnitude
    /// measured along the diagonal.
    var targetAngleDegrees: Double = 20.0

    /// Maximum rotation perpendicular to the requested axis before the UI
    /// warns that the movement has drifted off-axis.
    var maxOffAxisDegrees: Double = 12.0

    /// Total deviation from neutral below which the head counts as re-centered
    /// during a center phase.
    var centerToleranceDegrees: Double = 5.0

    // MARK: - Free exploration / coverage

    /// Extent of the (yaw, pitch) field the participant must cover, as a
    /// half-range in degrees. **Not square**: the reachable field is far wider
    /// than it is tall, so a square one demands pitch nobody delivers.
    ///
    /// Yaw is bounded by ARKit face tracking, which starts losing the face past
    /// ~±35°, and the chin-rest reference dataset reached ±33.3°.
    ///
    /// Pitch was originally set to ±21° from that same reference. That was
    /// wrong: ±21.2° was the reference rig's *screen* limit, not a limit of the
    /// neck, and a real session hit the ceiling — head pitch reached +20.9°
    /// against the +21° bound, with p99 at 20.1°, while yaw used only ±26° of
    /// its ±33° allowance. Participants were being clipped in pitch and had
    /// room to spare in yaw.
    ///
    /// ±28° restores the headroom. It keeps the half-cell diagonal at 2.55°,
    /// still inside the heatmap kernel's 3° `sigma-min`, so the interpolation
    /// guarantee is unaffected.
    var coverageYawAmplitudeDegrees: Double = 33.0
    var coveragePitchAmplitudeDegrees: Double = 28.0

    /// Required region, as a radius in **normalized** field coordinates where
    /// each axis is divided by its own amplitude. 1.0 is the ellipse inscribed
    /// in the field box; smaller values inset it.
    ///
    /// ## Why normalized, and not a radius in degrees
    ///
    /// This replaces an earlier cap on √(yaw² + pitch²) in raw degrees, which
    /// silently assumed the two axes were commensurate. They are not — the eye
    /// reaches ~50% further in yaw than in pitch — and that assumption made the
    /// protocol **unable to terminate**:
    ///
    /// - a ±32° square field with a 34° cap required 249 cells, needing 224 for
    ///   the 0.90 completion fraction;
    /// - but 66 of those 249 (27%) sat beyond |pitch| = 21.2°, past anything the
    ///   reference dataset ever reached;
    /// - so the ceiling was 183 of 249 = 73%, short of the 90% threshold no
    ///   matter how long anyone moved.
    ///
    /// Dividing by each axis's own amplitude first makes the required region an
    /// ellipse aligned with the real reachable field: 225 cells required, 202
    /// needed. Corner cells outside it stay optional but are still recorded —
    /// data beyond the required region is never discarded.
    var coverageRequiredRadiusFraction: Double = 1.0

    /// Grid resolution: 17 × 17 over the ±33° × ±28° field gives 289 cells of
    /// 3.88° × 3.29°, 225 of them required once the elliptical region is
    /// applied. The largest possible unmeasured hole, half a cell diagonal, is
    /// 2.55° — inside the heatmap kernel's `--sigma-min 3`, which is the
    /// guarantee that matters: the adaptive convolution interpolates between
    /// measured points rather than extrapolating across a gap it cannot see.
    ///
    /// Odd counts on purpose: an even grid puts a cell *boundary* at neutral, so
    /// the resting pose straddles two cells and the current-cell marker flickers
    /// between them. Odd gives a centre cell aligned with neutral.
    ///
    /// At the observed fill rate (~0.6 s per cell) this is a ~150 s session.
    /// Raising it further costs time roughly linearly and shrinks the on-screen
    /// cells below the size at which they can be told apart at the foveal scale
    /// the grid is drawn at.
    var coverageColumns: Int = 17
    var coverageRows: Int = 17

    /// Usable samples a cell needs before it counts as covered. At 60 Hz this
    /// is a ~0.13 s dwell requirement, which stops a fast swing through a cell
    /// from claiming it on one or two frames. Kept low because the grid is dense:
    /// 225 cells × 8 samples ≈ 30 s of pure dwell, with travel between cells
    /// dominating the real duration.
    var coverageSamplesPerCell: Int = 8

    /// Fraction of required cells that must be covered to finish. Not 1.0: the
    /// cells on the ellipse boundary sit at the reference field's extremes and
    /// are hard for some people. At 225 required cells this allows 23 misses.
    /// Stopping early is always safe because per-sample coverage is exported.
    var coverageCompletionFraction: Double = 0.90

    /// How long the coverage may go without a newly completed **required** cell
    /// before the session is declared plateaued.
    ///
    /// This is a backstop, not a completion rule: it never ends the recording,
    /// it only tells the operator that further movement is not adding cells, so
    /// they can Stop with good data instead of grinding on. Its purpose is to
    /// make a mis-set field a visible annoyance rather than an unfinishable
    /// session, which is exactly how the previous geometry bug presented.
    var coveragePlateauSeconds: Double = 25.0

    /// How long the opening caption stays up after exploration starts, before
    /// the coverage grid is left to carry the state.
    ///
    /// The caption sits below the fixation dot, so *reading* it breaks
    /// fixation — a standing instruction next to a fixation target works
    /// against the measurement (the same reason the standing red-dot caption
    /// was removed).
    var explorationInstructionSeconds: Double = 6.0

    // MARK: - UI

    /// Vertical position of the TrueDepth camera centre, in global display
    /// points (y measured from the top of the display). On Face ID iPhones the
    /// camera sits in the notch / Dynamic Island near the top.
    ///
    /// Used to convert the fixation dot's on-screen position into a real offset
    /// from the camera axis, which is what makes the setup cue target the dot
    /// rather than the camera. Approximate and mildly device-dependent, but the
    /// quantity it corrects is ~230 pt, so a ±10 pt error here is a ~4% error on
    /// a few-centimetre correction — immaterial against a 5 cm tolerance.
    var cameraCenterYPoints: Double = 28.0

    /// Horizontal offset of the TrueDepth camera from the screen centreline, in
    /// points; positive = right of centre.
    ///
    /// The camera is not on the phone's centreline: inside the notch / Dynamic
    /// Island the Face ID sensors and the front camera sit side by side, and
    /// ARKit's face anchor is expressed in the front camera's frame. A face
    /// centred on the screen therefore reads as offset toward the opposite side —
    /// which is exactly the leftward bias observed on device.
    ///
    /// 47 pt ≈ 7.8 mm, an estimate of the camera's position within a ~122 pt
    /// Dynamic Island. Approximate and device-dependent; the sign is what matters
    /// most and is corroborated by the observed direction of the bias. Verify by
    /// centring deliberately and checking the head sits centred in the oval.
    var cameraCenterXOffsetPoints: Double = 47.0

    /// Diameter of the fixed central fixation dot, in points (16–20 pt spec).
    var dotDiameterPoints: Double = 18.0

    /// Vertical position of the fixation dot (and the head/oval cluster
    /// centered on it) as a fraction of screen height. Placed in the upper
    /// third, near the TrueDepth camera: fixating there keeps the gaze line
    /// close to the camera axis, which improves tracking quality and removes
    /// the downward eye posture a screen-center dot would cause. The actual
    /// dot position is reported to the pipeline and exported in the session
    /// metadata (`dotCenterXPoints`/`dotCenterYPoints`).
    var dotAnchorYFraction: Double = 0.26

    static let `default` = MeasurementConfig()
}
