import XCTest
import simd
@testable import HeadPoseDistance

/// The eye-in-head angle shown on screen must be the same quantity the offline
/// pipeline records as ground truth. These numbers are the ones verified
/// against `aria_gaze_capture/gaze_labels.py`, so a divergence here means the
/// display and the dataset have drifted apart.
final class EyeInHeadGeometryTests: XCTestCase {

    /// Head facing the dot, `distance` metres away. ARKit puts the face at
    /// negative z with the face frame's +z pointing back toward the camera, so
    /// the identity rotation is "looking straight at it".
    private func pose(distance: Float, yawDegrees: Float = 0) -> simd_float4x4 {
        let t = yawDegrees * .pi / 180
        let c = cos(t), s = sin(t)
        return simd_float4x4(
            SIMD4<Float>(c, 0, -s, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(s, 0, c, 0),
            SIMD4<Float>(0, 0, -distance, 1))
    }

    private let dotAtCamera = SIMD3<Float>(0, 0, 0)

    // MARK: - Vergence

    func testEyesConvergeOnANearDot() throws {
        let head = pose(distance: 0.35)
        let left = try XCTUnwrap(EyeInHeadGeometry.angles(
            cameraFromFace: head, dotInCamera: dotAtCamera, side: -1))
        let right = try XCTUnwrap(EyeInHeadGeometry.angles(
            cameraFromFace: head, dotInCamera: dotAtCamera, side: +1))

        XCTAssertLessThan(left.yaw * right.yaw, 0, "the eyes must turn inward")
        XCTAssertEqual(left.yaw, -right.yaw, accuracy: 1e-6)
    }

    /// The value the Python implementation produces at the same distance.
    func testVergenceMatchesTheOfflinePipeline() throws {
        let left = try XCTUnwrap(EyeInHeadGeometry.angles(
            cameraFromFace: pose(distance: 0.35),
            dotInCamera: dotAtCamera, side: -1))
        XCTAssertEqual(abs(left.yaw), 6.30, accuracy: 0.05)
    }

    /// Why per-eye angles are needed at all: at a fixed working distance this
    /// is a constant a single map absorbs, and here it is not.
    func testVergenceVariesWithDistance() throws {
        let near = try XCTUnwrap(EyeInHeadGeometry.angles(
            cameraFromFace: pose(distance: 0.30),
            dotInCamera: dotAtCamera, side: -1))
        let far = try XCTUnwrap(EyeInHeadGeometry.angles(
            cameraFromFace: pose(distance: 0.60),
            dotInCamera: dotAtCamera, side: -1))
        XCTAssertGreaterThan(abs(near.yaw) - abs(far.yaw), 2.0)
    }

    // MARK: - Parallax

    /// The eyes must swing the opposite way to the head, and by *more* than the
    /// head turned — the eye is forward of the rotation centre, so a near
    /// target needs the extra. Drawing the negated head angle instead would be
    /// visibly short.
    func testEyesCounterRotateByMoreThanTheHeadTurned() throws {
        for headYaw: Float in [10, 20, 30] {
            let angles = try XCTUnwrap(EyeInHeadGeometry.angles(
                cameraFromFace: pose(distance: 0.35, yawDegrees: headYaw),
                dotInCamera: dotAtCamera, side: 0))
            XCTAssertLessThan(angles.yaw, 0, "gaze opposes the head")
            XCTAssertGreaterThan(abs(angles.yaw), Double(headYaw),
                                 "a near target needs more than -headYaw")
        }
    }

    func testParallaxMatchesTheOfflinePipeline() throws {
        // Cyclopean, 35 cm, 20 deg of head yaw -> -24.0 deg in Python.
        let angles = try XCTUnwrap(EyeInHeadGeometry.angles(
            cameraFromFace: pose(distance: 0.35, yawDegrees: 20),
            dotInCamera: dotAtCamera, side: 0))
        XCTAssertEqual(angles.yaw, -24.0, accuracy: 0.1)
    }

    // MARK: - Dot placement

    /// The dot sits below the camera, so a head level with the camera has to
    /// look down slightly to hold it.
    func testADotBelowTheCameraLowersTheGaze() throws {
        let level = try XCTUnwrap(EyeInHeadGeometry.angles(
            cameraFromFace: pose(distance: 0.35),
            dotInCamera: SIMD3<Float>(0, 0, 0), side: 0))
        let below = try XCTUnwrap(EyeInHeadGeometry.angles(
            cameraFromFace: pose(distance: 0.35),
            dotInCamera: SIMD3<Float>(0, -0.04, 0), side: 0))
        XCTAssertLessThan(below.pitch, level.pitch)
    }

    // MARK: - Robustness

    func testRejectsNonFiniteInput() {
        var broken = pose(distance: 0.35)
        broken.columns.3.x = .nan
        XCTAssertNil(EyeInHeadGeometry.angles(cameraFromFace: broken,
                                              dotInCamera: dotAtCamera, side: 0))
        XCTAssertNil(EyeInHeadGeometry.angles(
            cameraFromFace: pose(distance: 0.35),
            dotInCamera: SIMD3<Float>(.nan, 0, 0), side: 0))
    }

    /// A scaled matrix is not a rotation, and using it would silently distort
    /// every angle rather than fail.
    func testRejectsAScaledTransform() {
        var scaled = pose(distance: 0.35)
        scaled.columns.0 *= 3
        XCTAssertNil(EyeInHeadGeometry.angles(cameraFromFace: scaled,
                                              dotInCamera: dotAtCamera, side: 0))
    }

    /// Behind the eye there is no answer, and a wrapped one would look
    /// plausible.
    func testReturnsNilWhenTheDotIsBehindTheEye() {
        // Head turned right around.
        let away = pose(distance: 0.35, yawDegrees: 180)
        XCTAssertNil(EyeInHeadGeometry.angles(cameraFromFace: away,
                                              dotInCamera: dotAtCamera, side: 0))
    }

    // MARK: - Rendering

    /// The drawn eyes must lead the head, not lag it. If the socket rotation
    /// took the head's sign instead of the gaze's, the eyes would swing with
    /// the head and the display would look like a tracking fault.
    func testDrawnEyesRotateOppositeToTheHead() throws {
        let head = VirtualHeadView.makeHeadNode()
        let looking = EyeInHeadGeometry.Angles(yaw: -24, pitch: 0)
        VirtualHeadView.applyEyeDirection(head, left: looking, right: looking)

        let eyes = try XCTUnwrap(head.childNode(withName: "eyes", recursively: false))
        for socket in eyes.childNodes {
            XCTAssertLessThan(socket.eulerAngles.y, 0,
                              "a negative gaze yaw must rotate the eyeball negatively")
        }
    }

    func testMissingAnglesRecentreTheEyes() throws {
        let head = VirtualHeadView.makeHeadNode()
        VirtualHeadView.applyEyeDirection(
            head, left: EyeInHeadGeometry.Angles(yaw: 30, pitch: 10), right: nil)
        VirtualHeadView.applyEyeDirection(head, left: nil, right: nil)

        let eyes = try XCTUnwrap(head.childNode(withName: "eyes", recursively: false))
        for socket in eyes.childNodes {
            XCTAssertEqual(socket.eulerAngles.y, 0, accuracy: 1e-6)
            XCTAssertEqual(socket.eulerAngles.x, 0, accuracy: 1e-6)
        }
    }

    /// A wild pose must not spin an eyeball round in its socket.
    func testExtremeAnglesAreClamped() throws {
        let head = VirtualHeadView.makeHeadNode()
        let absurd = EyeInHeadGeometry.Angles(yaw: 300, pitch: -300)
        VirtualHeadView.applyEyeDirection(head, left: absurd, right: absurd)

        let eyes = try XCTUnwrap(head.childNode(withName: "eyes", recursively: false))
        for socket in eyes.childNodes {
            XCTAssertLessThanOrEqual(abs(socket.eulerAngles.y), Float.pi / 4 + 1e-6)
            XCTAssertLessThanOrEqual(abs(socket.eulerAngles.x), Float.pi / 4 + 1e-6)
        }
    }
}
