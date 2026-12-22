import Foundation
import simd

/// Where each eye must point, in head coordinates, to hold the fixation dot.
///
/// ## This is derived, not estimated
///
/// The app measures no gaze. It does not need to here: the participant is
/// fixating a dot whose position is known, and ARKit reports where the head is,
/// so the eye-in-head angle required to keep the dot foveated is fixed by
/// geometry. This is the same quantity the offline pipeline records as ground
/// truth (`aria_gaze_capture/gaze_labels.py`), computed the same way, so the
/// display shows exactly the variable the dataset is built from.
///
/// The one assumption is the protocol's own: that the participant is actually
/// looking at the dot. If they look away, this is wrong — it shows where the
/// eyes *should* be, not where they are. Everything downstream already rests on
/// that assumption, so the display does not add one.
///
/// ## Why the naive answer is wrong
///
/// It is tempting to draw the eyes as the negated head rotation. The eye is not
/// at the head's centre of rotation, so for a near target that is off by up to
/// ~6° at 30° of head yaw, growing smoothly with pose. The two eyes also differ
/// by vergence, ~±6° at 35 cm.
enum EyeInHeadGeometry {

    /// Eye positions in the ARKit face-anchor frame, in metres: +x lateral,
    /// +y up, +z out of the face. Half an interpupillary distance is 32 mm; the
    /// eyes sit above and forward of the anchor, which is near the head centre.
    ///
    /// Kept in step with `DEFAULT_*` in `gaze_labels.py`.
    static let halfInterpupillaryMeters: Float = 0.032
    static let eyeUpMeters: Float = 0.03
    static let eyeForwardMeters: Float = 0.06

    struct Angles: Equatable {
        /// Degrees, + toward the participant's right.
        var yaw: Double
        /// Degrees, + up.
        var pitch: Double

        static let zero = Angles(yaw: 0, pitch: 0)
    }

    /// - Parameters:
    ///   - cameraFromFace: head pose, as ARKit reports it.
    ///   - dotInCamera: fixation dot in the same camera frame, metres.
    ///   - side: −1 for the participant's left eye, +1 for the right.
    /// - Returns: nil when the pose is unusable or the dot ends up behind the
    ///   eye, rather than a plausible-looking wrong angle.
    static func angles(cameraFromFace: simd_float4x4,
                       dotInCamera: SIMD3<Float>,
                       side: Float) -> Angles? {
        guard MathSupport.isFinite(cameraFromFace),
              dotInCamera.x.isFinite, dotInCamera.y.isFinite,
              dotInCamera.z.isFinite else { return nil }

        let rotation = simd_float3x3(
            SIMD3(cameraFromFace.columns.0.x, cameraFromFace.columns.0.y,
                  cameraFromFace.columns.0.z),
            SIMD3(cameraFromFace.columns.1.x, cameraFromFace.columns.1.y,
                  cameraFromFace.columns.1.z),
            SIMD3(cameraFromFace.columns.2.x, cameraFromFace.columns.2.y,
                  cameraFromFace.columns.2.z))
        let translation = SIMD3(cameraFromFace.columns.3.x,
                                cameraFromFace.columns.3.y,
                                cameraFromFace.columns.3.z)

        // A non-rotation matrix would silently distort the angles.
        for column in [rotation.columns.0, rotation.columns.1, rotation.columns.2] {
            let norm = simd_length(column)
            guard norm > 0.9, norm < 1.1 else { return nil }
        }

        let eyeInFace = SIMD3<Float>(side * halfInterpupillaryMeters,
                                     eyeUpMeters, eyeForwardMeters)
        let eyeInCamera = rotation * eyeInFace + translation
        let toDotInHead = rotation.transpose * (dotInCamera - eyeInCamera)

        // Face-frame forward is +z, so a dot the head faces sits at positive z.
        let depth = toDotInHead.z
        guard depth > 1e-4 else { return nil }

        return Angles(
            yaw: Double(atan2(toDotInHead.x, depth)) * 180 / .pi,
            pitch: Double(atan2(toDotInHead.y, depth)) * 180 / .pi)
    }
}
