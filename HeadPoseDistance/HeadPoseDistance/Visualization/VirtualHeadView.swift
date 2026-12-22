import SwiftUI
import SceneKit

/// Generic, privacy-preserving 3D head that mirrors the tracked head pose.
///
/// Procedurally built (ellipsoid skull + nose + ear hints) — no face
/// geometry from ARKit, no camera texture, nothing resembling the user's
/// identity, nothing persisted. Orientation comes from the neutral-relative
/// yaw/pitch/roll via `VirtualHeadOrientation`; position shifts subtly with
/// the measured lateral face offset and scale with distance so the head can
/// be aligned inside a fixed on-screen boundary.
///
/// When tracking is lost the head fades to a dim outline-like state.
struct VirtualHeadView: UIViewRepresentable {
    var yawDegrees: Double
    var pitchDegrees: Double
    var rollDegrees: Double
    /// Lateral offsets in the user's frame (meters); nil hides the offset.
    var userRightOffsetMeters: Double?
    var userUpOffsetMeters: Double?
    /// Distance deviation from baseline (meters); + = too far → smaller head.
    var distanceDeviationMeters: Double?
    var faceTracked: Bool
    /// Where each eye must point to hold the dot, from `EyeInHeadGeometry`.
    var leftEyeInHead: EyeInHeadGeometry.Angles?
    var rightEyeInHead: EyeInHeadGeometry.Angles?
    var showsEyes: Bool = true

    /// Scene-units-per-meter for the lateral offset visualization.
    ///
    /// Chosen so the head reaches the alignment oval's edge exactly at
    /// `lateralOffsetToleranceMeters` (5 cm). At the previous 6.0 the head left
    /// the oval at 2.5 cm — half the tolerance — so the boundary said
    /// "misaligned" while the validator said "fine", and any small real offset
    /// looked alarming. Derivation: the head's visible half-width is 49.4 pt in a
    /// 68 pt oval half-width, leaving 18.6 pt of travel; at 123.5 pt per scene
    /// unit that is 0.15 units, and 0.15 / 0.05 m = 3.0.
    static let offsetScale: Float = 3.0
    /// Head shrink/grow per meter of distance deviation.
    static let distanceScalePerMeter: Float = 3.0

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView()
        view.scene = Self.makeScene()
        view.backgroundColor = .clear
        view.antialiasingMode = .multisampling2X
        view.isUserInteractionEnabled = false
        view.rendersContinuously = false
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        guard let head = view.scene?.rootNode.childNode(withName: "head",
                                                        recursively: false) else { return }
        SCNTransaction.begin()
        // Short implicit animation smooths 15 Hz snapshot updates without
        // adding perceptible lag.
        SCNTransaction.animationDuration = 0.08

        head.simdOrientation = VirtualHeadOrientation.quaternion(
            yawDegrees: yawDegrees,
            pitchDegrees: pitchDegrees,
            rollDegrees: rollDegrees)

        head.simdPosition = Self.headPosition(userRightOffsetMeters: userRightOffsetMeters,
                                              userUpOffsetMeters: userUpOffsetMeters)
        let scale = Self.headScale(distanceDeviationMeters: distanceDeviationMeters)
        head.simdScale = SIMD3<Float>(repeating: scale)

        Self.setEyesVisible(head, showsEyes)
        Self.applyEyeDirection(head, left: leftEyeInHead, right: rightEyeInHead)

        // Tracking-lost state: fade toward a ghost outline.
        head.opacity = faceTracked ? 1.0 : 0.22

        SCNTransaction.commit()
    }

    /// Lateral shift of the head, in scene units.
    static func headPosition(userRightOffsetMeters: Double?,
                             userUpOffsetMeters: Double?) -> SIMD3<Float> {
        let dx = Float(userRightOffsetMeters ?? 0) * offsetScale
        let dy = Float(userUpOffsetMeters ?? 0) * offsetScale
        return SIMD3<Float>(dx.clamped(to: -0.8...0.8), dy.clamped(to: -0.8...0.8), 0)
    }

    /// Head size as a function of distance drift (+ = too far → smaller).
    static func headScale(distanceDeviationMeters: Double?) -> Float {
        let deviation = Float(distanceDeviationMeters ?? 0)
        return (1 - deviation * distanceScalePerMeter).clamped(to: 0.6...1.5)
    }

    // MARK: - Scene construction

    private static func makeScene() -> SCNScene {
        let scene = SCNScene()

        let camera = SCNCamera()
        camera.usesOrthographicProjection = true
        // Half-height of the visible area in scene units. The head is ~1.05
        // units tall, so 0.68 makes it fill ~77% of the view instead of the
        // ~52% that scale 1.0 gave (which made the head look lost inside the
        // boundary oval).
        camera.orthographicScale = 0.68
        let cameraNode = SCNNode()
        cameraNode.camera = camera
        cameraNode.position = SCNVector3(0, 0, 4)
        scene.rootNode.addChildNode(cameraNode)

        let ambient = SCNNode()
        ambient.light = SCNLight()
        ambient.light?.type = .ambient
        ambient.light?.intensity = 400
        scene.rootNode.addChildNode(ambient)

        let key = SCNNode()
        key.light = SCNLight()
        key.light?.type = .directional
        key.light?.intensity = 700
        key.eulerAngles = SCNVector3(-0.5, 0.4, 0)
        scene.rootNode.addChildNode(key)

        scene.rootNode.addChildNode(makeHeadNode())
        return scene
    }

    /// Deliberately generic — an ellipsoid skull with a nose (unmistakable
    /// facing indicator), two ear hints for lateral orientation, and eyes.
    /// Resembles nobody: primitive spheres, no mouth, no face geometry from
    /// ARKit and no camera texture.
    ///
    /// ## The eyes counter-rotate, and that is not gaze estimation
    ///
    /// They swivel to hold the fixation dot as the head turns. This is not a
    /// measured gaze direction — the app measures none — it is a *derived* one:
    /// the participant is fixating a dot whose position is known, so the
    /// eye-in-head angle needed to keep it foveated follows from the head pose
    /// alone. `EyeInHeadGeometry` computes it, and computes the same quantity
    /// the offline pipeline records as ground truth.
    ///
    /// The assumption is the protocol's own — that the participant is looking
    /// at the dot. If they look away the eyes are wrong, because they show
    /// where the eyes *should* be. Every measurement downstream already rests
    /// on that assumption, so displaying it adds nothing new to trust.
    ///
    /// What the eyes add on top of orientation legibility is a view of the
    /// variable actually being swept. A smooth ellipsoid with a nose reads its
    /// yaw well and its pitch and roll poorly; two high-contrast landmarks off
    /// the midline give roll an obvious cue and pitch a much better one. Making
    /// them move as well shows the eye-in-head angle the session exists to
    /// sample.
    static func makeHeadNode() -> SCNNode {
        let head = SCNNode()
        head.name = "head"

        let skin = SCNMaterial()
        skin.diffuse.contents = UIColor(white: 0.72, alpha: 1.0)
        skin.roughness.contents = 0.7

        let skullGeometry = SCNSphere(radius: 0.5)
        skullGeometry.segmentCount = 32
        skullGeometry.materials = [skin]
        let skull = SCNNode(geometry: skullGeometry)
        skull.simdScale = SIMD3<Float>(0.80, 1.05, 0.85)
        head.addChildNode(skull)

        // Nose: unmistakable forward (+Z) indicator.
        let noseGeometry = SCNCone(topRadius: 0.0, bottomRadius: 0.09, height: 0.28)
        noseGeometry.materials = [skin]
        let nose = SCNNode(geometry: noseGeometry)
        nose.position = SCNVector3(0, -0.02, 0.46)
        nose.eulerAngles = SCNVector3(Float.pi / 2, 0, 0)
        nose.name = "nose"
        head.addChildNode(nose)

        // Ear hints.
        for side: Float in [-1, 1] {
            let earGeometry = SCNSphere(radius: 0.09)
            earGeometry.materials = [skin]
            let ear = SCNNode(geometry: earGeometry)
            ear.position = SCNVector3(side * 0.42, 0, 0)
            head.addChildNode(ear)
        }

        let eyes = makeEyesNode()
        eyes.name = "eyes"
        head.addChildNode(eyes)
        return head
    }

    /// Shows or hides the eyes without rebuilding the scene — the node is kept
    /// so toggling mid-session cannot drop the head's rotation or position.
    static func setEyesVisible(_ head: SCNNode, _ visible: Bool) {
        head.childNode(withName: "eyes", recursively: false)?.isHidden = !visible
    }

    /// Points the eyeballs at the fixation dot.
    ///
    /// Mirror semantics, matching `VirtualHeadOrientation`: the model is shown
    /// as the participant would see themselves, so a gaze to their right must
    /// appear on the viewer's right. Yaw therefore keeps its sign while pitch
    /// flips, exactly as the head rotation does — getting this wrong would draw
    /// eyes that lag the head instead of leading it, which looks like a bug in
    /// the tracking rather than in the display.
    static func applyEyeDirection(_ head: SCNNode,
                                  left: EyeInHeadGeometry.Angles?,
                                  right: EyeInHeadGeometry.Angles?) {
        guard let eyes = head.childNode(withName: "eyes", recursively: false) else {
            return
        }
        // Sockets were added left-then-right, i.e. the participant's left first.
        let angles = [left, right]
        for (socket, value) in zip(eyes.childNodes, angles) {
            guard let value, value.yaw.isFinite, value.pitch.isFinite else {
                socket.eulerAngles = SCNVector3Zero
                continue
            }
            // Clamped to a plausible ocular range so a bad pose cannot spin an
            // eyeball right round in its socket.
            let yaw = Float(value.yaw).clamped(to: -45...45) * .pi / 180
            let pitch = Float(value.pitch).clamped(to: -40...40) * .pi / 180
            socket.eulerAngles = SCNVector3(-pitch, yaw, 0)
        }
    }

    /// Both eyes, as one node so they can be dimmed or hidden together.
    ///
    /// Sizes and placement are anatomical rather than cartoon: an oversized eye
    /// reads as a character and pulls attention, and this sits a couple of
    /// degrees from a fixation target the participant must keep looking at.
    static func makeEyesNode() -> SCNNode {
        let eyes = SCNNode()
        eyes.name = "eyes"

        let sclera = SCNMaterial()
        sclera.diffuse.contents = UIColor(white: 0.93, alpha: 1.0)
        sclera.roughness.contents = 0.35

        let iris = SCNMaterial()
        iris.diffuse.contents = UIColor(white: 0.13, alpha: 1.0)
        iris.roughness.contents = 0.25

        // The skull is a 0.5 sphere scaled (0.80, 1.05, 0.85), so its forward
        // surface at eye height sits near z = 0.37. The eyeballs are set just
        // inside it so they read as sockets rather than as balls stuck on.
        for side: Float in [-1, 1] {
            let socket = SCNNode()
            socket.position = SCNVector3(side * 0.165, 0.10, 0.315)

            let ballGeometry = SCNSphere(radius: 0.085)
            ballGeometry.segmentCount = 24
            ballGeometry.materials = [sclera]
            socket.addChildNode(SCNNode(geometry: ballGeometry))

            // Iris on the forward pole of the eyeball. Fixed at +Z: the head
            // model shows head orientation, and nothing here measures gaze.
            let irisGeometry = SCNSphere(radius: 0.045)
            irisGeometry.segmentCount = 20
            irisGeometry.materials = [iris]
            let irisNode = SCNNode(geometry: irisGeometry)
            irisNode.position = SCNVector3(0, 0, 0.062)
            socket.addChildNode(irisNode)

            eyes.addChildNode(socket)
        }
        return eyes
    }
}

private extension Float {
    func clamped(to range: ClosedRange<Float>) -> Float {
        Swift.min(Swift.max(self, range.lowerBound), range.upperBound)
    }
}

// The head-position boundary is composed in `MeasurementView`
// (`CenteredHeadBoundary`) so it can be centered on the fixation dot.
