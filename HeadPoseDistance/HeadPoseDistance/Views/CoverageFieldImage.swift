import CoreGraphics
import Foundation

/// Turns the coverage grid into a smooth, continuous image.
///
/// The grid underneath stays discrete — completion is still counted in cells,
/// because that is what guarantees the field is sampled everywhere. Only the
/// *display* is continuous: cell boundaries carry no meaning to the
/// participant, and drawing 289 separate squares made the coverage read as a
/// mosaic of independent targets rather than one field filling in.
///
/// The smoothing is done here, at grid resolution, rather than by letting the
/// image scaler interpolate 17×17 pixels up to 126 pt. Bilinear upscaling of so
/// few samples leaves diamond-shaped artefacts along cell diagonals, which is
/// its own kind of visible grid.
enum CoverageFieldImage {

    /// Transparent cells added on every side so the field fades out at the
    /// boundary instead of the scaler clamping the edge pixels outward.
    private static let border = 2

    /// Cells are expanded this many times before blurring.
    ///
    /// Blurring at grid resolution forces a bad trade: one 1-2-1 pass has a
    /// radius of roughly *a whole cell*, so smoothing the lattice away also
    /// erases the single unfilled cells the display exists to show. Upsampling
    /// first decouples the two — the blur can be several passes wide in pixels
    /// while still spanning only a fraction of a cell.
    private static let upsample = 4

    /// Separable 1-2-1 blur passes, applied *after* upsampling.
    ///
    /// Nine at 4x is a Gaussian of sigma ~0.53 cells, chosen by rendering the
    /// range: below about 0.4 the boundary is visibly stepped, above about 0.7
    /// single-cell gaps start to disappear — and those gaps are what the
    /// display is for. Matching sigma at 6x needs 20 passes and looks identical
    /// for five times the arithmetic, so the cheaper pair wins.
    private static let blurPasses = 9

    /// Builds the field image, or nil if the coverage state is malformed.
    ///
    /// - Parameters:
    ///   - fill: row-major 0…1 fill fraction per cell.
    ///   - required: row-major flags; cells outside the field are drawn faintly.
    static func make(columns: Int, rows: Int,
                     fill: [Double], required: [Bool]) -> CGImage? {
        guard columns > 0, rows > 0,
              fill.count == columns * rows,
              required.count == columns * rows else { return nil }

        let width = columns + 2 * border
        let height = rows + 2 * border
        // Only two fields are blurred, not four channels: colour is a function
        // of fill, so it can be derived afterwards for a quarter of the work.
        var fillField = [Float](repeating: 0, count: width * height)
        var alpha = [Float](repeating: 0, count: width * height)

        for row in 0..<rows {
            for column in 0..<columns {
                let source = row * columns + column
                let target = (row + border) * width + (column + border)
                let value = Float(min(max(fill[source], 0), 1))
                if required[source] {
                    fillField[target] = value
                    alpha[target] = 0.17 + 0.68 * value
                } else {
                    // Outside the required ellipse: barely there. It conveys the
                    // shape of the field without implying it needs filling.
                    fillField[target] = 0
                    alpha[target] = 0.05
                }
            }
        }

        let scaledWidth = width * upsample
        let scaledHeight = height * upsample
        fillField = expand(fillField, width: width, height: height)
        alpha = expand(alpha, width: width, height: height)
        for _ in 0..<blurPasses {
            blur(&fillField, width: scaledWidth, height: scaledHeight)
            blur(&alpha, width: scaledWidth, height: scaledHeight)
        }

        var pixels = [UInt8](repeating: 0, count: scaledWidth * scaledHeight * 4)
        for i in 0..<(scaledWidth * scaledHeight) {
            let a = min(max(alpha[i], 0), 1)
            // Unsampled field is a faint grey wash so its shape is visible;
            // sampled field warms to green as it fills.
            let (r, g, b) = mix(from: (0.82, 0.86, 0.90),
                                to: (0.30, 0.90, 0.42),
                                t: min(max(fillField[i], 0), 1))
            // Premultiplied, matching the bitmap layout declared below.
            pixels[i * 4 + 0] = UInt8((r * a * 255).rounded())
            pixels[i * 4 + 1] = UInt8((g * a * 255).rounded())
            pixels[i * 4 + 2] = UInt8((b * a * 255).rounded())
            pixels[i * 4 + 3] = UInt8((a * 255).rounded())
        }

        guard let provider = CGDataProvider(data: Data(pixels) as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        return CGImage(width: scaledWidth, height: scaledHeight,
                       bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: scaledWidth * 4,
                       space: space,
                       bitmapInfo: CGBitmapInfo(rawValue:
                        CGImageAlphaInfo.premultipliedLast.rawValue),
                       provider: provider, decode: nil,
                       shouldInterpolate: true,
                       intent: .defaultIntent)
    }

    /// Where a cell's centre sits in the image, as a 0…1 fraction of each axis.
    /// The border offset means this is *not* simply `column / columns`, and the
    /// current-position marker has to agree with the field it is drawn over.
    static func cellCenterFraction(column: Int, row: Int,
                                   columns: Int, rows: Int) -> CGPoint {
        let width = Double(columns + 2 * border)
        let height = Double(rows + 2 * border)
        return CGPoint(x: (Double(column + border) + 0.5) / width,
                       y: (Double(row + border) + 0.5) / height)
    }

    // MARK: - Internals

    /// Bilinear expansion by `upsample`, sampling at cell centres so the result
    /// is symmetric about the grid rather than shifted half a cell.
    private static func expand(_ values: [Float], width: Int, height: Int) -> [Float] {
        let scale = upsample
        let outWidth = width * scale
        let outHeight = height * scale
        var out = [Float](repeating: 0, count: outWidth * outHeight)
        for y in 0..<outHeight {
            let sy = (Float(y) + 0.5) / Float(scale) - 0.5
            let y0 = max(0, min(height - 1, Int(sy.rounded(.down))))
            let y1 = max(0, min(height - 1, y0 + 1))
            let fy = max(0, min(1, sy - Float(y0)))
            for x in 0..<outWidth {
                let sx = (Float(x) + 0.5) / Float(scale) - 0.5
                let x0 = max(0, min(width - 1, Int(sx.rounded(.down))))
                let x1 = max(0, min(width - 1, x0 + 1))
                let fx = max(0, min(1, sx - Float(x0)))
                let top = values[y0 * width + x0] * (1 - fx) + values[y0 * width + x1] * fx
                let bottom = values[y1 * width + x0] * (1 - fx) + values[y1 * width + x1] * fx
                out[y * outWidth + x] = top * (1 - fy) + bottom * fy
            }
        }
        return out
    }

    private static func mix(from: (Float, Float, Float), to: (Float, Float, Float),
                            t: Float) -> (Float, Float, Float) {
        (from.0 + (to.0 - from.0) * t,
         from.1 + (to.1 - from.1) * t,
         from.2 + (to.2 - from.2) * t)
    }

    /// Separable 1-2-1 blur with edge clamping, in place.
    private static func blur(_ values: inout [Float], width: Int, height: Int) {
        var temp = values
        for y in 0..<height {
            for x in 0..<width {
                let left = values[y * width + max(x - 1, 0)]
                let mid = values[y * width + x]
                let right = values[y * width + min(x + 1, width - 1)]
                temp[y * width + x] = (left + 2 * mid + right) / 4
            }
        }
        for y in 0..<height {
            for x in 0..<width {
                let up = temp[max(y - 1, 0) * width + x]
                let mid = temp[y * width + x]
                let down = temp[min(y + 1, height - 1) * width + x]
                values[y * width + x] = (up + 2 * mid + down) / 4
            }
        }
    }
}
