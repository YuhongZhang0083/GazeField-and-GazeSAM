import Foundation
import CoreGraphics

/// A square fiducial marker as a grid of black and white cells.
///
/// Only the one marker the CalibMe replication needs is built in: CalibMe
/// (Santini et al., CHI 2017) searched "the default predefined ArUco dictionary
/// used in EyeRecToo (DICT 4X4 250)" and chose marker #128, then "increased the
/// size of the black marker border from the default size to reduce blurring
/// effects".
///
/// The bit pattern is stored here rather than generated: iOS has no OpenCV, and
/// a fixed pattern cannot drift. `CalibMeMarkerTests` pins it to the value
/// `cv2.aruco` produces for the same dictionary and id.
///
/// Pure Swift + CoreGraphics, so it is testable without a device.
struct ArUcoMarker: Equatable {

    /// OpenCV name of the dictionary the pattern comes from.
    let dictionaryName: String
    let id: Int
    /// Data bits, top row first. `true` is a WHITE cell.
    let dataBits: [[Bool]]
    /// Width of the black border in cells.
    ///
    /// OpenCV's default is 1. The CalibMe paper says the border was enlarged but
    /// not by how much, so 2 is an assumption — recorded with every run, and the
    /// detector must be told the same number
    /// (`cv2.aruco.DetectorParameters().markerBorderBits`).
    let borderBits: Int

    static let calibMeDefaultBorderBits = 2

    /// DICT_4X4_250 marker #128, the CalibMe collection marker.
    static func calibMe(borderBits: Int = ArUcoMarker.calibMeDefaultBorderBits) -> ArUcoMarker {
        ArUcoMarker(dictionaryName: "DICT_4X4_250",
                    id: 128,
                    dataBits: rows(["0000", "0100", "0011", "0011"]),
                    borderBits: max(1, borderBits))
    }

    private static func rows(_ strings: [String]) -> [[Bool]] {
        strings.map { row in row.map { character in character == "1" } }
    }

    var dataBitsPerSide: Int { dataBits.count }

    /// Cells along one side of the black square, border included.
    var cellsPerSide: Int { dataBits.count + 2 * borderBits }

    /// The whole marker including its border. `true` is a BLACK cell — the
    /// opposite sense to `dataBits`, because the border is black and it is the
    /// black cells that get drawn on a white screen.
    var cells: [[Bool]] {
        let side = cellsPerSide
        var grid = Array(repeating: Array(repeating: true, count: side), count: side)
        for (row, bits) in dataBits.enumerated() {
            for (column, isWhite) in bits.enumerated() {
                grid[row + borderBits][column + borderBits] = !isWhite
            }
        }
        return grid
    }

    /// Data bits packed row-major into one integer, first bit most significant.
    /// A second encoding of the pattern, so a test can catch a mistyped row.
    var packedDataBits: UInt64 {
        var value: UInt64 = 0
        for row in dataBits {
            for isWhite in row {
                value = (value << 1) | (isWhite ? 1 : 0)
            }
        }
        return value
    }

    /// Renders the marker at an exact pixel size: every cell is
    /// `pixelsPerCell` × `pixelsPerCell` device pixels, 8-bit grey, no alpha.
    ///
    /// Drawn 1:1 on screen (image scale = display scale), so no cell edge is
    /// ever interpolated. A blurred edge would cost the detector exactly the
    /// corner precision the calibration labels depend on.
    func makeImage(pixelsPerCell: Int) -> CGImage? {
        let cellSize = max(1, pixelsPerCell)
        let grid = cells
        let side = grid.count * cellSize
        var pixels = [UInt8](repeating: 0, count: side * side)
        for (row, cellsInRow) in grid.enumerated() {
            for (column, isBlack) in cellsInRow.enumerated() where !isBlack {
                for y in (row * cellSize)..<((row + 1) * cellSize) {
                    let start = y * side + column * cellSize
                    for index in start..<(start + cellSize) {
                        pixels[index] = 255
                    }
                }
            }
        }
        guard let provider = CGDataProvider(data: Data(pixels) as CFData) else { return nil }
        return CGImage(width: side,
                       height: side,
                       bitsPerComponent: 8,
                       bitsPerPixel: 8,
                       bytesPerRow: side,
                       space: CGColorSpaceCreateDeviceGray(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                       provider: provider,
                       decode: nil,
                       shouldInterpolate: false,
                       intent: .defaultIntent)
    }
}
