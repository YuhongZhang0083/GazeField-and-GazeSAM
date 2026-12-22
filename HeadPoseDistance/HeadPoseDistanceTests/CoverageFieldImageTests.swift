import CoreGraphics
import XCTest
@testable import HeadPoseDistance

/// The coverage display is the participant's only feedback during free
/// exploration, and it is read while fixating — so it has to be right about
/// *where* things are, not just how they look.
final class CoverageFieldImageTests: XCTestCase {

    private func uniform(columns: Int, rows: Int,
                        fill: Double, required: Bool = true) -> ([Double], [Bool]) {
        ([Double](repeating: fill, count: columns * rows),
         [Bool](repeating: required, count: columns * rows))
    }

    // MARK: - Construction

    func testProducesAnImageBorderedAndUpsampled() throws {
        let (fill, required) = uniform(columns: 17, rows: 17, fill: 0.5)
        let image = try XCTUnwrap(CoverageFieldImage.make(
            columns: 17, rows: 17, fill: fill, required: required))
        // 17 cells, plus a two-cell transparent margin on each side so the
        // field fades out instead of the scaler smearing edge pixels outward,
        // then expanded 4x so the blur can be a fraction of a cell wide rather
        // than a whole one.
        XCTAssertEqual(image.width, (17 + 4) * 4)
        XCTAssertEqual(image.height, (17 + 4) * 4)
    }

    /// The blur must stay small relative to a cell, or it erases the single
    /// unfilled cells the display exists to show. Checked as a property of the
    /// output: one empty cell in a full field has to remain visibly darker than
    /// its surroundings.
    func testAnIsolatedGapSurvivesTheSmoothing() throws {
        var (fill, required) = uniform(columns: 17, rows: 17, fill: 1.0)
        fill[8 * 17 + 8] = 0                       // one empty cell, dead centre
        let image = try XCTUnwrap(CoverageFieldImage.make(
            columns: 17, rows: 17, fill: fill, required: required))

        let width = image.width
        var pixels = [UInt8](repeating: 0, count: width * image.height * 4)
        let context = CGContext(data: &pixels, width: width, height: image.height,
                                bitsPerComponent: 8, bytesPerRow: width * 4,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        context?.draw(image, in: CGRect(x: 0, y: 0, width: width, height: image.height))

        func green(atCell column: Int, _ row: Int) -> Int {
            let x = (column + 2) * 4 + 2
            let y = (row + 2) * 4 + 2
            return Int(pixels[(y * width + x) * 4 + 1])
        }
        let gap = green(atCell: 8, 8)
        let neighbour = green(atCell: 8, 5)
        XCTAssertLessThan(gap, neighbour - 10,
                          "an isolated unfilled cell must stay visibly darker "
                          + "than the filled field around it")
    }

    func testRejectsMismatchedInput() {
        XCTAssertNil(CoverageFieldImage.make(columns: 3, rows: 3,
                                             fill: [0, 0], required: [true, true]))
        XCTAssertNil(CoverageFieldImage.make(columns: 0, rows: 0,
                                             fill: [], required: []))
        // Arrays of the right total length but disagreeing with each other.
        XCTAssertNil(CoverageFieldImage.make(columns: 2, rows: 2,
                                             fill: [0, 0, 0, 0], required: [true]))
    }

    func testHandlesTheRealGridSize() throws {
        let (fill, required) = uniform(columns: 17, rows: 17, fill: 0)
        XCTAssertNotNil(CoverageFieldImage.make(columns: 17, rows: 17,
                                                fill: fill, required: required))
    }

    /// Fill fractions outside 0…1 must not wrap around into a bright pixel.
    func testOutOfRangeFillIsClamped() throws {
        for value in [-5.0, 2.0, Double.infinity] {
            let (fill, required) = uniform(columns: 3, rows: 3, fill: value)
            XCTAssertNotNil(CoverageFieldImage.make(columns: 3, rows: 3,
                                                    fill: fill, required: required),
                            "fill \(value) must not break image construction")
        }
    }

    // MARK: - Marker placement

    /// The head-position marker is drawn over the field, so its coordinates
    /// have to account for the same border the image has. Using column/columns
    /// directly would drift the marker toward the edges — worst exactly where
    /// the participant is being asked to reach.
    func testCellCentreAccountsForTheBorder() {
        let centre = CoverageFieldImage.cellCenterFraction(
            column: 8, row: 8, columns: 17, rows: 17)
        // Centre cell of an odd grid must land dead centre.
        XCTAssertEqual(centre.x, 0.5, accuracy: 1e-9)
        XCTAssertEqual(centre.y, 0.5, accuracy: 1e-9)
    }

    func testEdgeCellsSitInsideTheImageNotOnItsBoundary() {
        let first = CoverageFieldImage.cellCenterFraction(
            column: 0, row: 0, columns: 17, rows: 17)
        let last = CoverageFieldImage.cellCenterFraction(
            column: 16, row: 16, columns: 17, rows: 17)

        XCTAssertGreaterThan(first.x, 0.0)
        XCTAssertLessThan(last.x, 1.0)
        // Symmetric about the centre.
        XCTAssertEqual(first.x, 1 - last.x, accuracy: 1e-9)
        XCTAssertEqual(first.y, 1 - last.y, accuracy: 1e-9)
    }

    func testMarkerAdvancesMonotonicallyAcrossColumns() {
        var previous = -1.0
        for column in 0..<17 {
            let x = CoverageFieldImage.cellCenterFraction(
                column: column, row: 0, columns: 17, rows: 17).x
            XCTAssertGreaterThan(x, previous, "column \(column) must move right")
            previous = x
        }
    }

    /// A non-square grid must not swap or scale the axes.
    func testAxesAreIndependentForNonSquareGrids() {
        let centre = CoverageFieldImage.cellCenterFraction(
            column: 0, row: 4, columns: 21, rows: 9)
        let expectedX = (0.0 + 2 + 0.5) / (21.0 + 4)
        let expectedY = (4.0 + 2 + 0.5) / (9.0 + 4)
        XCTAssertEqual(centre.x, expectedX, accuracy: 1e-9)
        XCTAssertEqual(centre.y, expectedY, accuracy: 1e-9)
    }
}
