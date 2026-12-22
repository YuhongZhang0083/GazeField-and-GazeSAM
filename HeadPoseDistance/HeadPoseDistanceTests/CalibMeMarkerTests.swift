import XCTest
import CoreGraphics
@testable import HeadPoseDistance

/// Tests for the plain CalibMe marker mode: the marker pattern, its on-screen
/// size, and the run record. None needs a device, the glasses, or the Mac.
final class CalibMeMarkerTests: XCTestCase {

    // MARK: - The marker pattern

    /// The pattern must be the one OpenCV calls DICT_4X4_250 id 128, or the
    /// offline detector will not find it. `cv2.aruco` gives these rows for
    /// that marker (1 = white): 0000 / 0100 / 0011 / 0011, i.e. 0x0433.
    func testMarker128DataBitsMatchTheOpenCVDictionary() {
        let marker = ArUcoMarker.calibMe()
        XCTAssertEqual(marker.dictionaryName, "DICT_4X4_250")
        XCTAssertEqual(marker.id, 128)
        XCTAssertEqual(marker.dataBitsPerSide, 4)
        XCTAssertEqual(marker.packedDataBits, 0x0433)
    }

    func testBorderIsBlackAndTwoCellsWideByDefault() {
        let marker = ArUcoMarker.calibMe()
        XCTAssertEqual(marker.borderBits, 2)
        XCTAssertEqual(marker.cellsPerSide, 8)

        let cells = marker.cells
        XCTAssertEqual(cells.count, 8)
        for row in 0..<8 {
            XCTAssertEqual(cells[row].count, 8)
            for column in 0..<8 where row < 2 || row > 5 || column < 2 || column > 5 {
                XCTAssertTrue(cells[row][column], "border cell (\(row), \(column)) must be black")
            }
        }
    }

    func testDataSitsInsideTheBorder() {
        let cells = ArUcoMarker.calibMe().cells
        // Data bit (1, 1) is the single white cell in the upper left.
        XCTAssertFalse(cells[3][3])
        // The white 2 x 2 block in the lower right.
        XCTAssertFalse(cells[4][4])
        XCTAssertFalse(cells[4][5])
        XCTAssertFalse(cells[5][4])
        XCTAssertFalse(cells[5][5])
        // Every other data cell is black: 5 white cells out of 16.
        let whiteCount = cells.joined().filter { !$0 }.count
        XCTAssertEqual(whiteCount, 5)
    }

    func testBorderWidthIsConfigurableAndNeverBelowOne() {
        XCTAssertEqual(ArUcoMarker.calibMe(borderBits: 1).cellsPerSide, 6)
        XCTAssertEqual(ArUcoMarker.calibMe(borderBits: 3).cellsPerSide, 10)
        XCTAssertEqual(ArUcoMarker.calibMe(borderBits: 0).borderBits, 1)
    }

    func testImageHasWholeCellsAtTheRequestedPixelSize() throws {
        let image = try XCTUnwrap(ArUcoMarker.calibMe().makeImage(pixelsPerCell: 3))
        XCTAssertEqual(image.width, 24)
        XCTAssertEqual(image.height, 24)

        let data = try XCTUnwrap(image.dataProvider?.data) as Data
        func pixel(_ x: Int, _ y: Int) -> UInt8 { data[y * image.bytesPerRow + x] }

        XCTAssertEqual(pixel(0, 0), 0, "border")
        XCTAssertEqual(pixel(23, 23), 0, "border")
        XCTAssertEqual(pixel(10, 10), 255, "the single white cell, grid (3, 3)")
        XCTAssertEqual(pixel(9, 9), 255, "its first pixel")
        XCTAssertEqual(pixel(8, 8), 0, "the black cell before it")
        XCTAssertEqual(pixel(12, 12), 255, "white block starts at grid (4, 4)")
        XCTAssertEqual(pixel(17, 17), 255, "white block ends at grid (5, 5)")
        XCTAssertEqual(pixel(18, 18), 0, "border after the block")
    }

    // MARK: - On-screen size

    /// A 6.9" @3x iPhone: 440 pt wide, about 863 pt of safe-area height.
    private func makeLayout(requested: Double,
                            width: Double = 440,
                            height: Double = 863,
                            scale: Double = 3) -> CalibMeMarkerLayout {
        CalibMeMarkerLayout(requestedSideMillimeters: requested,
                            cellsPerSide: 8,
                            areaWidthPoints: width,
                            areaHeightPoints: height,
                            scale: scale)
    }

    func testRequestedSizeIsShownToWithinOnePixelPerCell() {
        let layout = makeLayout(requested: 50)
        XCTAssertFalse(layout.wasClamped)
        XCTAssertEqual(layout.pixelsPerCell, 113)
        XCTAssertEqual(layout.sidePixels, 904)
        XCTAssertEqual(layout.sideMillimeters, 50, accuracy: 0.5)
    }

    func testSideIsAWholeNumberOfDevicePixelsPerCell() {
        for requested in stride(from: 20.0, through: 70.0, by: 5.0) {
            let layout = makeLayout(requested: requested)
            XCTAssertEqual(layout.sidePixels % layout.cellsPerSide, 0)
            XCTAssertEqual(layout.sidePoints * layout.scale,
                           Double(layout.sidePixels), accuracy: 1e-9)
        }
    }

    /// Too large a request is cut back so one white cell remains on each side:
    /// a detector cannot find a black square that runs into the screen edge.
    func testOversizedRequestKeepsAWhiteCellOnEachSide() {
        let layout = makeLayout(requested: 200)
        XCTAssertTrue(layout.wasClamped)
        XCTAssertLessThanOrEqual(layout.sidePoints + 2 * layout.cellPoints, 440 + 1e-9)
    }

    func testMarkerNeverTakesMoreThanItsShareOfTheHeight() {
        let layout = makeLayout(requested: 200, width: 2000, height: 600)
        XCTAssertLessThanOrEqual(layout.sidePoints, 600 * 0.45 + 1e-9)
    }

    func testDegenerateInputsStillGiveAUsableLayout() {
        let layout = makeLayout(requested: .nan, width: 0, height: 0, scale: 0)
        XCTAssertEqual(layout.pixelsPerCell, 1)
        XCTAssertEqual(layout.scale, 1)
    }

    // MARK: - The run record

    private func makePlacement() -> CalibMeMarkerPlacement {
        CalibMeMarkerPlacement(marker: .calibMe(),
                               layout: makeLayout(requested: 50),
                               centerGlobal: CGPoint(x: 220, y: 490.5),
                               screenWidthPoints: 440,
                               screenHeightPoints: 863)
    }

    @MainActor
    func testRunWithoutTheRelayRecordsTheMarkerAndTheDuration() {
        var clock = Date(timeIntervalSince1970: 1_000)
        let model = CalibMeMarkerModel(now: { clock })
        let link = PhoneLinkServer()

        model.start(placement: makePlacement(), link: link, useAria: false)
        XCTAssertEqual(model.stage, .recording)
        XCTAssertTrue(model.runs.isEmpty, "a run is listed only once it has ended")

        clock = Date(timeIntervalSince1970: 1_012.5)
        model.stop(link: link)

        XCTAssertEqual(model.stage, .idle)
        XCTAssertEqual(model.runs.count, 1)
        let run = model.runs[0]
        XCTAssertEqual(run.recordingMode, "calibme_marker")
        XCTAssertEqual(run.markerDictionary, "DICT_4X4_250")
        XCTAssertEqual(run.markerID, 128)
        XCTAssertEqual(run.markerBorderBits, 2)
        XCTAssertEqual(run.markerSidePixels, 904)
        XCTAssertEqual(run.markerCenterYPoints, 490.5, accuracy: 1e-9)
        XCTAssertEqual(run.startedUnixSeconds, 1_000, accuracy: 1e-9)
        XCTAssertEqual(run.endedUnixSeconds, 1_012.5, accuracy: 1e-9)
        XCTAssertEqual(run.durationSeconds, 12.5, accuracy: 1e-9)
        XCTAssertFalse(run.interrupted)
        XCTAssertNil(run.ariaSession, "no relay, no pairing")
    }

    @MainActor
    func testStopWithoutARunDoesNothing() {
        let model = CalibMeMarkerModel()
        model.stop(link: PhoneLinkServer())
        XCTAssertEqual(model.stage, .idle)
        XCTAssertTrue(model.runs.isEmpty)
    }

    @MainActor
    func testInterruptedRunIsKeptAndFlagged() {
        let model = CalibMeMarkerModel()
        let link = PhoneLinkServer()
        model.start(placement: makePlacement(), link: link, useAria: false)
        model.stop(link: link, interrupted: true)
        XCTAssertEqual(model.runs.count, 1)
        XCTAssertTrue(model.runs[0].interrupted)
    }

    /// With the relay on but no Mac connected, the run must not start: a marker
    /// run with no RGB video has no labels.
    @MainActor
    func testRunDoesNotStartWhenTheRelayIsDown() async throws {
        let model = CalibMeMarkerModel()
        model.start(placement: makePlacement(), link: PhoneLinkServer(), useAria: true)
        XCTAssertEqual(model.stage, .starting)

        for _ in 0..<50 where model.stage == .starting {
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertEqual(model.stage, .idle)
        XCTAssertTrue(model.runs.isEmpty)
        XCTAssertNotNil(model.message)
    }

    func testExportNamesTheModeAndTheMarker() throws {
        var run = CalibMeMarkerRun.make(sessionID: UUID(),
                                        placement: makePlacement(),
                                        startedAt: Date(timeIntervalSince1970: 1_000))
        run.endedUnixSeconds = 1_010
        run.durationSeconds = 10

        let json = try XCTUnwrap(JSONSerialization.jsonObject(
            with: try CalibMeMarkerExporter.data(for: [run])) as? [String: Any])
        let runs = try XCTUnwrap(json["runs"] as? [[String: Any]])
        XCTAssertEqual(runs.count, 1)
        XCTAssertEqual(runs[0]["recordingMode"] as? String, "calibme_marker")
        XCTAssertEqual(runs[0]["markerID"] as? Int, 128)
        XCTAssertEqual(runs[0]["markerBorderBits"] as? Int, 2)
        XCTAssertEqual(runs[0]["durationSeconds"] as? Double, 10)
        XCTAssertNil(runs[0]["ariaSession"], "absent for phone-only runs")
    }
}
