import XCTest
import simd
import SceneKit
@testable import HeadPoseDistance

/// Pins the mirror-convention mapping from user-facing yaw/pitch/roll onto
/// the virtual head's rotation. SceneKit view space: +X right, +Y up,
/// +Z toward the viewer; the head's neutral forward is +Z.
final class VirtualHeadOrientationTests: XCTestCase {

    private let accuracy: Float = 1e-5

    func testNeutralPoseIsIdentity() {
        let forward = VirtualHeadOrientation.forwardVector(
            yawDegrees: 0, pitchDegrees: 0, rollDegrees: 0)
        XCTAssertEqual(forward.x, 0, accuracy: accuracy)
        XCTAssertEqual(forward.y, 0, accuracy: accuracy)
        XCTAssertEqual(forward.z, 1, accuracy: accuracy)
    }

    /// Mirror: the participant turns right → the on-screen head's face turns
    /// toward the viewer's right (+X).
    func testYawRightTurnsHeadTowardViewerRight() {
        let forward = VirtualHeadOrientation.forwardVector(
            yawDegrees: 90, pitchDegrees: 0, rollDegrees: 0)
        XCTAssertEqual(forward.x, 1, accuracy: accuracy)
        XCTAssertEqual(forward.z, 0, accuracy: accuracy)

        let slight = VirtualHeadOrientation.forwardVector(
            yawDegrees: 20, pitchDegrees: 0, rollDegrees: 0)
        XCTAssertGreaterThan(slight.x, 0)
    }

    func testPitchUpTiltsHeadUp() {
        let forward = VirtualHeadOrientation.forwardVector(
            yawDegrees: 0, pitchDegrees: 90, rollDegrees: 0)
        XCTAssertEqual(forward.y, 1, accuracy: accuracy)
        XCTAssertEqual(forward.z, 0, accuracy: accuracy)

        let slight = VirtualHeadOrientation.forwardVector(
            yawDegrees: 0, pitchDegrees: 15, rollDegrees: 0)
        XCTAssertGreaterThan(slight.y, 0)
        XCTAssertGreaterThan(slight.z, 0, "a slight tilt keeps facing the viewer")
    }

    /// Mirror: roll toward the participant's right shoulder tips the head's
    /// up-vector toward the viewer's right (+X).
    func testRollTipsUpVectorMirrorwise() {
        let up = VirtualHeadOrientation.upVector(
            yawDegrees: 0, pitchDegrees: 0, rollDegrees: 30)
        XCTAssertGreaterThan(up.x, 0)
        XCTAssertGreaterThan(up.y, 0.5, "30° roll keeps the head mostly upright")
    }

    func testDiagonalCombinesYawAndPitch() {
        let forward = VirtualHeadOrientation.forwardVector(
            yawDegrees: 20, pitchDegrees: 20, rollDegrees: 0)
        XCTAssertGreaterThan(forward.x, 0)
        XCTAssertGreaterThan(forward.y, 0)
        XCTAssertGreaterThan(forward.z, 0.8, "20° angles stay mostly frontal")
    }

    func testQuaternionIsAlwaysUnit() {
        for (yaw, pitch, roll) in [(0.0, 0.0, 0.0), (45.0, -30.0, 15.0),
                                   (-90.0, 10.0, -40.0)] {
            let q = VirtualHeadOrientation.quaternion(
                yawDegrees: yaw, pitchDegrees: pitch, rollDegrees: roll)
            XCTAssertEqual(simd_length(q.vector), 1, accuracy: 1e-4)
        }
    }

    func testNonFiniteInputYieldsIdentity() {
        let q = VirtualHeadOrientation.quaternion(
            yawDegrees: .nan, pitchDegrees: 10, rollDegrees: .infinity)
        let forward = q.act(SIMD3<Float>(0, 0, 1))
        XCTAssertEqual(forward.z, 1, accuracy: accuracy)
    }

    /// The head node must exist and carry a nose (forward indicator) — the
    /// visualization is generic geometry, not ARKit face geometry.
    func testHeadNodeIsGenericWithForwardIndicator() throws {
        let head = VirtualHeadView.makeHeadNode()
        XCTAssertEqual(head.name, "head")
        XCTAssertNotNil(head.childNode(withName: "nose", recursively: false))
        XCTAssertGreaterThanOrEqual(head.childNodes.count, 3)

        // Eyes: two of them, symmetric about the midline, in front of the
        // skull centre and above the nose.
        let eyes = head.childNode(withName: "eyes", recursively: false)
        let sockets = try XCTUnwrap(eyes).childNodes
        XCTAssertEqual(sockets.count, 2)

        let xs = sockets.map { $0.position.x }.sorted()
        XCTAssertEqual(xs[0], -xs[1], accuracy: 1e-6, "eyes must be symmetric")
        XCTAssertGreaterThan(abs(xs[0]), 0.05, "eyes must sit off the midline, "
                             + "or they give no roll cue")
        for socket in sockets {
            XCTAssertGreaterThan(socket.position.z, 0,
                                 "eyes belong on the forward (+Z) face")
            XCTAssertGreaterThan(socket.position.y, -0.02,
                                 "eyes belong above the nose")
        }
    }

    /// The eyes must be rigid in the head. Pointing them anywhere would be
    /// displaying a gaze direction, and nothing in this app measures one — the
    /// participant would have no way to know the arrow was invented.
    func testEyesArePinnedForwardAndNeverPointElsewhere() throws {
        let eyes = VirtualHeadView.makeEyesNode()
        for socket in eyes.childNodes {
            XCTAssertEqual(socket.eulerAngles.x, 0, accuracy: 1e-6)
            XCTAssertEqual(socket.eulerAngles.y, 0, accuracy: 1e-6)
            XCTAssertEqual(socket.eulerAngles.z, 0, accuracy: 1e-6)

            // The iris sits on the forward pole of its own eyeball.
            let iris = socket.childNodes.min { a, b in
                (a.geometry as? SCNSphere)?.radius ?? 0
                    < (b.geometry as? SCNSphere)?.radius ?? 0
            }
            let position = try XCTUnwrap(iris).position
            XCTAssertGreaterThan(position.z, 0)
            XCTAssertEqual(position.x, 0, accuracy: 1e-6)
            XCTAssertEqual(position.y, 0, accuracy: 1e-6)
        }
    }

    /// Hiding the eyes must not disturb anything else about the head. It is a
    /// display preference that can be flipped mid-session, so it cannot be
    /// implemented by rebuilding the model and losing its pose.
    func testHidingTheEyesLeavesTheRestOfTheHeadAlone() throws {
        let head = VirtualHeadView.makeHeadNode()
        head.eulerAngles = SCNVector3(0.2, 0.3, 0.1)
        let childCount = head.childNodes.count

        VirtualHeadView.setEyesVisible(head, false)
        let eyes = try XCTUnwrap(head.childNode(withName: "eyes", recursively: false))
        XCTAssertTrue(eyes.isHidden)
        XCTAssertEqual(head.childNodes.count, childCount,
                       "the node must be hidden, not removed")
        XCTAssertEqual(head.eulerAngles.y, 0.3, accuracy: 1e-6,
                       "toggling must not disturb the head pose")
        XCTAssertNotNil(head.childNode(withName: "nose", recursively: false))

        VirtualHeadView.setEyesVisible(head, true)
        XCTAssertFalse(eyes.isHidden)
    }

    /// Small enough not to compete with the fixation dot a couple of degrees
    /// away. An oversized eye reads as a cartoon character and pulls the gaze.
    func testEyesAreAnatomicalRatherThanCartoonSized() throws {
        let eyes = VirtualHeadView.makeEyesNode()
        let socket = try XCTUnwrap(eyes.childNodes.first)
        let radii = socket.childNodes.compactMap { ($0.geometry as? SCNSphere)?.radius }
        let eyeball = try XCTUnwrap(radii.max())
        // The skull is radius 0.5 before scaling.
        XCTAssertLessThan(eyeball, 0.5 * 0.25, "an eye this large reads as a toy")
        XCTAssertGreaterThan(eyeball, 0.5 * 0.10, "and this small reads as a speck")
    }
}
