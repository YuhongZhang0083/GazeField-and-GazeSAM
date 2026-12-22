import Foundation
import CoreGraphics
import simd

/// Where the face *should* sit, in the user's frame, expressed as an offset
/// from the TrueDepth camera's optical axis.
struct ExpectedFaceOffset: Equatable {
    /// + = the user's right.
    var userRightMeters: Double
    /// + = up.
    var userUpMeters: Double

    static let zero = ExpectedFaceOffset(userRightMeters: 0, userUpMeters: 0)
}

/// Physical screen geometry, used to convert the on-screen fixation dot into a
/// real-world offset from the camera axis.
///
/// ## Why this exists
///
/// The fixation dot is deliberately **not** at the camera: it sits at
/// `dotAnchorYFraction` (0.26) of the screen height, a few centimetres below
/// the TrueDepth camera. A participant whose eye is correctly on the dot's
/// normal axis is therefore *below the camera axis by that same distance*.
///
/// Before this type existed, `FaceAlignmentEvaluator` measured setup alignment
/// from the camera axis, so a correctly positioned participant read as several
/// centimetres too low and was told to "Move up" — pushing them onto the camera
/// axis, where the gaze to the dot is angled downward. That defeats the point of
/// the neutral pose, which is supposed to be a *straight-ahead* gaze.
///
/// ## Accuracy
///
/// Two inputs are approximations: points-per-inch (derived from the display
/// scale rather than a per-model table) and the camera's position within the
/// display. Both are small compared with the quantity being corrected:
///
/// - dot-to-camera distance is ~230 pt ≈ 3.8 cm;
/// - points-per-inch is within ~4% across all Face ID iPhones at a given scale;
/// - camera position is uncertain by ~±10 pt ≈ ±1.6 mm (~4%).
///
/// So the correction is accurate to a few millimetres against a
/// `lateralOffsetToleranceMeters` of 5 cm — comfortably good enough, and vastly
/// better than the 0 it replaces.
struct ScreenGeometry: Equatable {

    /// Usable display width in points.
    var widthPoints: Double
    /// Display scale (2 or 3 on current iPhones).
    var scale: Double
    /// Fixation-dot centre in GLOBAL display points (y measured from the top of
    /// the display, not the safe area).
    var dotCenterGlobal: CGPoint
    /// Vertical position of the TrueDepth camera centre in the same global
    /// point coordinates.
    var cameraCenterYPoints: Double
    /// Horizontal offset of the camera from the screen centreline, in points;
    /// positive = right of centre.
    ///
    /// The camera is **not** on the phone's centreline. Inside the notch /
    /// Dynamic Island the Face ID sensors and the front camera sit side by side,
    /// and ARKit's face anchor is expressed in the *front camera's* frame — so a
    /// face centred on the screen reads as offset toward the opposite side.
    var cameraCenterXOffsetPoints: Double = 0

    /// Points per inch for a display of this scale.
    ///
    /// Face ID iPhones are ~460 ppi at @3x (÷3 ≈ 153 pt/in) and ~326 ppi at @2x
    /// (÷2 = 163 pt/in). Individual models vary by a few percent (the 12 mini is
    /// 476 ppi → 159 pt/in); at the millimetre scale this correction operates on,
    /// that spread does not matter, so no per-model table is kept.
    static func pointsPerInch(scale: Double) -> Double {
        scale >= 2.5 ? 153.3 : 163.0
    }

    private static let inchesPerMeter = 39.3700787

    /// How far the eye sits above the ARKit face anchor, which reports the
    /// centre of the head. Kept equal to `EyeInHeadGeometry.eyeUpMeters` so the
    /// position the participant is guided to and the gaze angle computed from
    /// it cannot disagree.
    static let eyeAboveAnchorMeters = Double(EyeInHeadGeometry.eyeUpMeters)

    var pointsPerMeter: Double {
        Self.pointsPerInch(scale: scale) * Self.inchesPerMeter
    }

    /// Horizontal camera position: the screen centreline plus the module's
    /// off-centre offset.
    var cameraCenterXPoints: Double { widthPoints / 2 + cameraCenterXOffsetPoints }

    /// Offset from the camera axis at which the **eye** is on the dot's normal
    /// axis, i.e. looking straight ahead at the dot.
    ///
    /// The dot is below the camera, so the expected vertical offset is
    /// **negative** (the face sits lower than the camera axis). Horizontally the
    /// dot is centred but the camera is not, so the expected offset is the
    /// negative of the camera's own off-centre offset.
    ///
    /// ## Why the eye and not the face anchor
    ///
    /// This targets where the *eye* must sit, which is `eyeAboveAnchorMeters`
    /// lower for the anchor ARKit actually reports. An earlier version aligned
    /// the anchor itself, which sounds equivalent and is not: the eye then ends
    /// up 3 cm above the dot's normal, so a participant told they are correctly
    /// positioned is in fact gazing **4.9° downward** at 35 cm.
    ///
    /// That is not a cosmetic error. Neutral is the origin of the gaze field, so
    /// the whole field inherited the offset — it is part of why the measured
    /// gaze pitch in a real session ran from −39.8° to +17.9° instead of
    /// straddling zero.
    var expectedFaceOffset: ExpectedFaceOffset {
        let dot = dotOffsetFromCamera
        guard dot != .zero else { return .zero }
        return ExpectedFaceOffset(
            userRightMeters: dot.userRightMeters,
            userUpMeters: dot.userUpMeters - Self.eyeAboveAnchorMeters)
    }

    /// Where the dot itself sits relative to the camera axis, in the user's
    /// frame. **Not** where the head should go — see `expectedFaceOffset`.
    ///
    /// These are separate on purpose. An earlier version had the exported dot
    /// position derived from the head target, so moving the head target to
    /// account for eye height would have silently moved the recorded dot with
    /// it, corrupting every ground-truth label computed from it. The dot is a
    /// physical fact about the screen; the head target is a choice about where
    /// to stand.
    var dotOffsetFromCamera: ExpectedFaceOffset {
        guard scale > 0, widthPoints > 0, pointsPerMeter > 0,
              dotCenterGlobal.x.isFinite, dotCenterGlobal.y.isFinite else {
            return .zero
        }
        // Screen-right as the user sees it is the user's right, since they are
        // facing the screen.
        let rightPoints = Double(dotCenterGlobal.x) - cameraCenterXPoints
        // UIKit y grows downward, so a dot below the camera is a positive delta;
        // "up" is the negative of that.
        let downPoints = Double(dotCenterGlobal.y) - cameraCenterYPoints
        return ExpectedFaceOffset(userRightMeters: rightPoints / pointsPerMeter,
                                  userUpMeters: -downPoints / pointsPerMeter)
    }

    /// The fixation dot's position in the **camera-space frame** that
    /// `cameraFromFace` translations live in, in metres.
    ///
    /// Exported with every session so the offline gaze labeler can compute the
    /// eye→dot direction without re-deriving ARKit's axis conventions. The
    /// mapping is the inverse of the one `FaceAlignmentEvaluator` already uses
    /// and that was validated on device:
    ///
    ///     userRight = +translation.y   →   camera y = userRight
    ///     userUp    = −translation.x   →   camera x = −userUp
    ///
    /// z is 0: the dot lies in the screen plane, which is flush with the front
    /// camera to within a millimetre or two.
    func dotInCameraFrame(convention: AlignmentConvention = .default) -> SIMD3<Double> {
        // The dot, not the head target: this feeds the ground-truth labels.
        let offset = dotOffsetFromCamera
        return SIMD3(x: offset.userUpMeters / convention.userUpFromCameraX,
                     y: offset.userRightMeters / convention.userRightFromCameraY,
                     z: 0)
    }
}
