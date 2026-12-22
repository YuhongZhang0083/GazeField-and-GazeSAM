import XCTest
@testable import HeadPoseDistance

/// Tests for the coverage grid — the thing that now *defines* whether a
/// free-exploration session produced usable gaze-field data.
final class CoverageGridTests: XCTestCase {

    private let config = MeasurementConfig.default
    private func makeGrid() -> CoverageGrid { CoverageGrid(config: config) }

    // MARK: - Geometry

    /// Every cell inside the required ellipse is required; corners are exempt.
    /// At ±33° × ±21° that is 225 of 289.
    func testRequiredFieldIsTheInscribedEllipse() {
        let grid = makeGrid()
        XCTAssertEqual(grid.columns * grid.rows, 289)
        XCTAssertEqual(grid.requiredCellCount, 225)
        for row in 0..<grid.rows {
            for column in 0..<grid.columns {
                let inside = grid.cellNormalizedRadius(column: column, row: row)
                    <= config.coverageRequiredRadiusFraction
                XCTAssertEqual(grid.isRequired(column: column, row: row), inside,
                               "cell (\(column), \(row)) requirement must follow the ellipse")
            }
        }
        // The box corners sit past 1.0 in normalized coordinates — outside.
        XCTAssertEqual(grid.cellNormalizedRadius(column: 0, row: 0), 1.33, accuracy: 0.02)
        XCTAssertFalse(grid.isRequired(column: 0, row: 0))
    }

    /// REGRESSION — the bug that made a session unfinishable.
    ///
    /// The field was ±32° square with the required region capped on
    /// √(yaw² + pitch²) in raw degrees. That treats yaw and pitch as equally
    /// reachable, and they are not: the chin-rest reference dataset spans ±33.3°
    /// of yaw but only ±21.2° of pitch. 27% of the required cells therefore sat
    /// beyond any reachable pitch, capping coverage at 73% against a 90%
    /// threshold — no session could ever complete.
    ///
    /// The guarantee restored here: every required cell must lie within the yaw
    /// and pitch a person actually reaches.
    ///
    /// The pitch bound is deliberately *not* the reference dataset's ±21.2°.
    /// That was its rig's screen limit, and a real session hit the resulting
    /// ceiling at +20.9°. The bound below is the neck's practical range while
    /// fixation is held.
    func testEveryRequiredCellLiesWithinTheDemonstratedReachableField() {
        let grid = makeGrid()
        let reachableYaw = 33.3    // reference dataset max |yaw|
        let reachablePitch = 28.0  // neck range, not the reference screen limit

        for row in 0..<grid.rows {
            for column in 0..<grid.columns where grid.isRequired(column: column, row: row) {
                let c = grid.cellCenter(column: column, row: row)
                let yaw = abs(c.u * grid.yawAmplitudeDegrees)
                let pitch = abs(c.v * grid.pitchAmplitudeDegrees)
                XCTAssertLessThanOrEqual(
                    pitch, reachablePitch,
                    "required cell (\(column), \(row)) demands \(pitch)° of pitch, "
                    + "beyond anything the reference dataset reached")
                XCTAssertLessThanOrEqual(yaw, reachableYaw,
                                         "required cell (\(column), \(row)) demands \(yaw)° of yaw")
            }
        }
    }

    /// The completion threshold has to be satisfiable: covering the whole
    /// required set must clear it with room to spare, or the protocol is again
    /// relying on people hitting every last extreme cell.
    func testCompletionThresholdIsSatisfiable() {
        let grid = makeGrid()
        XCTAssertEqual(grid.requiredCellCount, 225)
        // The controller finishes on `coveredFraction >= completionFraction`,
        // so the cell count needed is the ceiling of the product.
        let needed = Int((Double(grid.requiredCellCount)
                          * config.coverageCompletionFraction).rounded(.up))
        XCTAssertEqual(needed, 203)
        XCTAssertLessThan(needed, grid.requiredCellCount,
                          "completion must tolerate at least some misses")
        XCTAssertGreaterThanOrEqual(
            Double(needed) / Double(grid.requiredCellCount),
            config.coverageCompletionFraction,
            "the derived cell count must actually clear the fraction the controller tests")
    }

    /// The field is deliberately wider than it is tall. A square field is
    /// exactly what caused the termination bug, so lock the asymmetry in.
    func testFieldIsWiderThanItIsTall() {
        let grid = makeGrid()
        XCTAssertGreaterThan(grid.yawAmplitudeDegrees,
                             grid.pitchAmplitudeDegrees * 1.1,
                             "the reachable field is far wider than tall; a square "
                             + "field demands pitch nobody delivers")
    }

    /// THE INVARIANT THAT MATTERS: every required cell must be reachable. Each
    /// cell's own centre pose has to map back to that same cell.
    ///
    /// An earlier version failed this. Requirement was rectangular but pose
    /// *acceptance* was radial, so the corner cells — normalized radius ~1.6 —
    /// had their own centres rejected: required but impossible to fill, which
    /// would have stalled every session short of completion.
    func testEveryRequiredCellIsReachableFromItsOwnCentre() {
        let grid = makeGrid()
        for row in 0..<grid.rows {
            for column in 0..<grid.columns where grid.isRequired(column: column, row: row) {
                let centre = grid.cellCenter(column: column, row: row)
                let yaw = centre.u * grid.yawAmplitudeDegrees
                let pitch = centre.v * grid.pitchAmplitudeDegrees
                guard let hit = grid.cell(yawDegrees: yaw, pitchDegrees: pitch) else {
                    XCTFail("required cell (\(column), \(row)) rejects its own centre")
                    continue
                }
                XCTAssertEqual(hit.column, column, "row \(row) column mismatch")
                XCTAssertEqual(hit.row, row, "column \(column) row mismatch")
            }
        }
    }

    /// The whole required field must be fillable end to end, not just cell by
    /// cell — a completion threshold no one can reach is worse than none.
    func testTheFullFieldCanActuallyReachCompletion() {
        var grid = makeGrid()
        for row in 0..<grid.rows {
            for column in 0..<grid.columns where grid.isRequired(column: column, row: row) {
                let centre = grid.cellCenter(column: column, row: row)
                for _ in 0..<grid.samplesPerCell {
                    _ = grid.add(yawDegrees: centre.u * grid.yawAmplitudeDegrees,
                                 pitchDegrees: centre.v * grid.pitchAmplitudeDegrees)
                }
            }
        }
        XCTAssertEqual(grid.coveredFraction, 1.0, accuracy: 1e-12)
        XCTAssertGreaterThanOrEqual(grid.coveredFraction, config.coverageCompletionFraction)
    }

    /// Missing only the four corners must still allow completion: they demand
    /// the largest combined rotation and are the plausible casualty.
    func testMissingOnlyTheCornersStillCompletes() {
        var grid = makeGrid()
        let corners: Set<[Int]> = [[0, 0], [grid.columns - 1, 0],
                                   [0, grid.rows - 1], [grid.columns - 1, grid.rows - 1]]
        for row in 0..<grid.rows {
            for column in 0..<grid.columns where !corners.contains([column, row]) {
                let centre = grid.cellCenter(column: column, row: row)
                for _ in 0..<grid.samplesPerCell {
                    _ = grid.add(yawDegrees: centre.u * grid.yawAmplitudeDegrees,
                                 pitchDegrees: centre.v * grid.pitchAmplitudeDegrees)
                }
            }
        }
        XCTAssertGreaterThanOrEqual(grid.coveredFraction, config.coverageCompletionFraction,
                                    "the threshold must tolerate losing the four corners")
    }

    /// Raising the required radius out of the way requires the full rectangle.
    func testUncappedGridRequiresEveryCell() {
        let grid = CoverageGrid(columns: 17, rows: 17,
                                yawAmplitudeDegrees: 32, pitchAmplitudeDegrees: 32,
                                samplesPerCell: 8, requiredRadiusFraction: 1000)
        XCTAssertEqual(grid.requiredCellCount, grid.columns * grid.rows)
        XCTAssertTrue(grid.isRequired(column: 0, row: 0))
    }

    /// The cap may only trim diagonals — it must keep the full reach along each
    /// axis, since clipping the axes would undo the widening.
    func testCapDoesNotTrimTheAxes() {
        let grid = makeGrid()
        let mid = grid.rows / 2
        for index in 0..<grid.columns {
            XCTAssertTrue(grid.isRequired(column: index, row: mid),
                          "the full horizontal axis must stay required")
            XCTAssertTrue(grid.isRequired(column: mid, row: index),
                          "the full vertical axis must stay required")
        }
    }

    /// The largest hole the grid can leave is half a cell diagonal. That has to
    /// stay within the heatmap kernel's `--sigma-min` (3°), otherwise a fully
    /// "covered" field still contains gaps the kernel would bridge by
    /// extrapolation — the exact failure this protocol exists to prevent.
    func testLargestPossibleGapStaysInsideTheHeatmapKernel() {
        let grid = makeGrid()
        let yawSpacing = 2 * grid.yawAmplitudeDegrees / Double(grid.columns)
        let pitchSpacing = 2 * grid.pitchAmplitudeDegrees / Double(grid.rows)
        let halfDiagonal = (yawSpacing * yawSpacing + pitchSpacing * pitchSpacing)
            .squareRoot() / 2
        XCTAssertLessThanOrEqual(halfDiagonal, 3.1,
                                 "half-cell-diagonal \(halfDiagonal)° exceeds sigma-min 3°")
    }

    /// The field must actually span the range the protocol claims, and not
    /// beyond what the eye can hold fixation through.
    func testFieldExtentSpansTheUsableRange() {
        // Yaw: past ~35° ARKit starts losing the face and fixation breaks, so a
        // wider field would only add cells nobody can reach.
        XCTAssertGreaterThanOrEqual(config.coverageYawAmplitudeDegrees, 30)
        XCTAssertLessThanOrEqual(config.coverageYawAmplitudeDegrees, 35)
        // Pitch: wide enough that a participant is not clipped — a real session
        // reached +20.9° — but still narrower than yaw, which is the asymmetry
        // the whole elliptical field exists to express.
        XCTAssertGreaterThanOrEqual(config.coveragePitchAmplitudeDegrees, 24)
        XCTAssertLessThan(config.coveragePitchAmplitudeDegrees,
                          config.coverageYawAmplitudeDegrees)
    }

    /// The field reaches full amplitude on **both** axes, each measured against
    /// its own extent.
    ///
    /// This replaces an assertion that the two amplitudes be *equal*. A square
    /// field was adopted to stop an earlier arbitrary ±25 × ±18 from leaving the
    /// vertical FOV unmeasured, but squareness is the wrong cure: pitch past
    /// ~21° cannot be held while fixating, so requiring it does not measure that
    /// FOV — it just prevents the session from ever finishing. The extents now
    /// track measured reach per axis, and this test checks the property that was
    /// actually wanted: neither axis is clipped short of its own amplitude.
    func testBothAxesReachTheirFullAmplitude() {
        let grid = makeGrid()
        XCTAssertEqual(grid.columns, grid.rows,
                       "an odd square grid keeps neutral on a cell centre in both axes")

        let centre = (column: grid.columns / 2, row: grid.rows / 2)
        guard let right = grid.cell(yawDegrees: config.coverageYawAmplitudeDegrees * 0.9,
                                    pitchDegrees: 0),
              let up = grid.cell(yawDegrees: 0,
                                 pitchDegrees: config.coveragePitchAmplitudeDegrees * 0.9) else {
            return XCTFail("both extremes must be inside the field")
        }
        XCTAssertEqual(right.column - centre.column, centre.row - up.row,
                       "90% of amplitude must land the same number of cells out on each axis")

        // And the extreme cells on each axis stay required, so the widest and
        // tallest parts of the field are still measured rather than optional.
        XCTAssertTrue(grid.isRequired(column: grid.columns - 1, row: centre.row))
        XCTAssertTrue(grid.isRequired(column: centre.column, row: 0))
    }

    /// Odd grid dimensions put a cell CENTRE at neutral. An even grid puts a
    /// boundary there, so the resting pose straddles two cells and the
    /// current-cell marker flickers between them.
    func testNeutralLandsOnACellCentreNotABoundary() {
        let grid = makeGrid()
        XCTAssertEqual(grid.columns % 2, 1)
        XCTAssertEqual(grid.rows % 2, 1)
        let centre = grid.cell(yawDegrees: 0, pitchDegrees: 0)
        XCTAssertEqual(centre?.column, grid.columns / 2)
        XCTAssertEqual(centre?.row, grid.rows / 2)
        let exact = grid.cellCenter(column: grid.columns / 2, row: grid.rows / 2)
        XCTAssertEqual(exact.u, 0, accuracy: 1e-12)
        XCTAssertEqual(exact.v, 0, accuracy: 1e-12)
    }

    /// The realistic failure mode is losing the bottom row: downward head pitch
    /// needs the eye to roll up, its most limited direction. The completion
    /// threshold must absorb that.
    func testMissingTheEntireBottomRowStillCompletes() {
        var grid = makeGrid()
        for row in 0..<(grid.rows - 1) {
            for column in 0..<grid.columns where grid.isRequired(column: column, row: row) {
                let centre = grid.cellCenter(column: column, row: row)
                for _ in 0..<grid.samplesPerCell {
                    _ = grid.add(yawDegrees: centre.u * grid.yawAmplitudeDegrees,
                                 pitchDegrees: centre.v * grid.pitchAmplitudeDegrees)
                }
            }
        }
        XCTAssertGreaterThanOrEqual(grid.coveredFraction, config.coverageCompletionFraction,
                                    "threshold must tolerate losing a whole row")
    }

    /// Yaw increases to the right, pitch increases upward (row 0 is the top) —
    /// matching the mirrored virtual head, so the grid reads as a map of where
    /// the head is rather than an abstract meter.
    func testCellMappingOrientation() {
        let grid = makeGrid()
        let centre = grid.cell(yawDegrees: 0, pitchDegrees: 0)
        XCTAssertEqual(centre?.column, 8)
        XCTAssertEqual(centre?.row, 8)

        let right = grid.cell(yawDegrees: 31, pitchDegrees: 0)
        XCTAssertEqual(right?.column, 16)
        XCTAssertEqual(right?.row, 8)

        let left = grid.cell(yawDegrees: -31, pitchDegrees: 0)
        XCTAssertEqual(left?.column, 0)

        // Pitch amplitude is smaller than yaw, so the extremes are nearer zero.
        let up = grid.cell(yawDegrees: 0, pitchDegrees: 27)
        XCTAssertEqual(up?.row, 0, "positive pitch must map to the TOP row")

        let down = grid.cell(yawDegrees: 0, pitchDegrees: -27)
        XCTAssertEqual(down?.row, 16)
    }

    func testPosesFarOutsideTheFieldAreRejected() {
        let grid = makeGrid()
        XCTAssertNil(grid.cell(yawDegrees: 70, pitchDegrees: 0))
        XCTAssertNil(grid.cell(yawDegrees: 0, pitchDegrees: 40))
        XCTAssertNil(grid.cell(yawDegrees: 0, pitchDegrees: 38))
        XCTAssertNil(grid.cell(yawDegrees: .nan, pitchDegrees: 0))
    }

    /// A slight overshoot still earns credit for the edge cell — without slack
    /// a participant who went 1° too far would get nothing for the effort.
    func testSlightOvershootIsClampedIntoTheEdgeCell() {
        let grid = makeGrid()
        let overshoot = grid.cell(yawDegrees: config.coverageYawAmplitudeDegrees * 1.1,
                                  pitchDegrees: 0)
        XCTAssertEqual(overshoot?.column, grid.columns - 1)
        XCTAssertEqual(overshoot?.row, 8)
    }

    // MARK: - Accumulation

    /// A cell needs a dwell, not a drive-by: one frame must not claim it.
    func testCellNeedsFullSampleCountBeforeItCounts() {
        var grid = makeGrid()
        for i in 1..<config.coverageSamplesPerCell {
            let completed = grid.add(yawDegrees: 0, pitchDegrees: 0)
            XCTAssertFalse(completed, "cell completed early at sample \(i)")
            XCTAssertFalse(grid.isCovered(column: 8, row: 8))
        }
        let completed = grid.add(yawDegrees: 0, pitchDegrees: 0)
        XCTAssertTrue(completed, "the final sample must report completion")
        XCTAssertTrue(grid.isCovered(column: 8, row: 8))
    }

    /// Completion is reported exactly once, so the haptic ticks once per cell.
    func testCompletionIsReportedOnlyOnce() {
        var grid = makeGrid()
        for _ in 0..<config.coverageSamplesPerCell {
            _ = grid.add(yawDegrees: 0, pitchDegrees: 0)
        }
        for _ in 0..<20 {
            XCTAssertFalse(grid.add(yawDegrees: 0, pitchDegrees: 0),
                           "an already-covered cell must not re-report")
        }
    }

    /// Filling a cell past the reachability cap must not report completion — it
    /// is bonus data, and a haptic tick there would be misleading.
    func testNonRequiredCellDoesNotReportCompletion() {
        var grid = makeGrid()
        let yaw = -config.coverageYawAmplitudeDegrees * 0.95
        let pitch = config.coveragePitchAmplitudeDegrees * 0.95
        guard let cell = grid.cell(yawDegrees: yaw, pitchDegrees: pitch) else {
            return XCTFail("pose should still be inside the accepted field")
        }
        XCTAssertFalse(grid.isRequired(column: cell.column, row: cell.row))

        var reported = false
        for _ in 0..<(config.coverageSamplesPerCell * 2) {
            reported = grid.add(yawDegrees: yaw, pitchDegrees: pitch) || reported
        }
        XCTAssertFalse(reported)
        XCTAssertEqual(grid.coveredRequiredCellCount, 0)
        // …but the data is still counted, never discarded.
        XCTAssertGreaterThan(grid.sampleCount(column: cell.column, row: cell.row), 0)
    }

    func testFillFractionRampsFromZeroToOne() {
        var grid = makeGrid()
        XCTAssertEqual(grid.fillFraction(column: 8, row: 8), 0)
        for _ in 0..<(config.coverageSamplesPerCell / 2) {
            _ = grid.add(yawDegrees: 0, pitchDegrees: 0)
        }
        let mid = grid.fillFraction(column: 8, row: 8)
        XCTAssertGreaterThan(mid, 0)
        XCTAssertLessThan(mid, 1)
        for _ in 0..<config.coverageSamplesPerCell {
            _ = grid.add(yawDegrees: 0, pitchDegrees: 0)
        }
        XCTAssertEqual(grid.fillFraction(column: 8, row: 8), 1, "must clamp at 1")
    }

    // MARK: - Progress

    func testCoveredFractionReachesOneOnlyWhenEveryRequiredCellIsFilled() {
        var grid = makeGrid()
        for row in 0..<grid.rows {
            for column in 0..<grid.columns where grid.isRequired(column: column, row: row) {
                let centre = grid.cellCenter(column: column, row: row)
                for _ in 0..<config.coverageSamplesPerCell {
                    _ = grid.add(yawDegrees: centre.u * config.coverageYawAmplitudeDegrees,
                                 pitchDegrees: centre.v * config.coveragePitchAmplitudeDegrees)
                }
            }
        }
        XCTAssertEqual(grid.coveredRequiredCellCount, grid.requiredCellCount)
        XCTAssertEqual(grid.coveredFraction, 1.0, accuracy: 1e-12)
    }

    /// Covering only the centre — what the eight-spoke protocol over-samples —
    /// must leave the fraction near zero. This is the failure the grid exists
    /// to make visible.
    func testCentreOnlyCoverageStaysNearZero() {
        var grid = makeGrid()
        for _ in 0..<5000 {
            _ = grid.add(yawDegrees: 0, pitchDegrees: 0)
        }
        XCTAssertEqual(grid.coveredRequiredCellCount, 1)
        XCTAssertLessThan(grid.coveredFraction, 0.05)
    }

    /// Eight spokes at full amplitude plus the centre: the protocol kept for
    /// validation cannot reach the completion threshold, which is exactly why
    /// it is not the training protocol.
    func testEightSpokePatternCannotReachCompletionThreshold() {
        var grid = makeGrid()
        let a = config.coverageYawAmplitudeDegrees
        let b = config.coveragePitchAmplitudeDegrees
        let d = 1.0 / 2.0.squareRoot()
        let spokes: [(Double, Double)] = [
            (0, 0), (0, b), (0, -b), (-a, 0), (a, 0),
            (-a * d, b * d), (a * d, b * d), (-a * d, -b * d), (a * d, -b * d),
        ]
        // Dense sampling along each spoke, as 60 Hz recording would produce.
        for (yaw, pitch) in spokes {
            for step in 0...40 {
                let f = Double(step) / 40
                for _ in 0..<config.coverageSamplesPerCell {
                    _ = grid.add(yawDegrees: yaw * f, pitchDegrees: pitch * f)
                }
            }
        }
        XCTAssertLessThan(grid.coveredFraction, config.coverageCompletionFraction,
                          "spokes leave the wedges empty, so they must not read as complete")
    }

    func testResetClearsCounts() {
        var grid = makeGrid()
        for _ in 0..<config.coverageSamplesPerCell {
            _ = grid.add(yawDegrees: 0, pitchDegrees: 0)
        }
        grid.reset()
        XCTAssertEqual(grid.coveredRequiredCellCount, 0)
        XCTAssertEqual(grid.fillFraction(column: 8, row: 8), 0)
    }

    // MARK: - View payload

    func testFillAndRequiredArraysMatchGridShape() {
        let grid = makeGrid()
        XCTAssertEqual(grid.fillFractions.count, grid.columns * grid.rows)
        XCTAssertEqual(grid.requiredFlags.count, grid.columns * grid.rows)
        // Flags follow the reachability cap: everything inside it is set, the
        // unreachable box corners are not.
        XCTAssertEqual(grid.requiredFlags.filter { $0 }.count, grid.requiredCellCount)
        XCTAssertFalse(grid.requiredFlags[0], "the top-left box corner is past the cap")
        XCTAssertTrue(grid.requiredFlags[grid.rows / 2 * grid.columns + grid.columns / 2],
                      "the centre cell is always required")
    }

    // MARK: - Degenerate configuration

    func testDegenerateParametersAreClamped() {
        let grid = CoverageGrid(columns: 0, rows: 0,
                               yawAmplitudeDegrees: 0, pitchAmplitudeDegrees: -5,
                               samplesPerCell: 0)
        XCTAssertEqual(grid.columns, 1)
        XCTAssertEqual(grid.rows, 1)
        XCTAssertEqual(grid.samplesPerCell, 1)
        XCTAssertGreaterThan(grid.yawAmplitudeDegrees, 0)
        XCTAssertGreaterThan(grid.pitchAmplitudeDegrees, 0)
    }
}
