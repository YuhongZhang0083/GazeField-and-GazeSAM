import Foundation
import CoreGraphics

/// Size of the on-screen marker, snapped to whole device pixels.
///
/// The requested size is in millimetres because that is what the experimenter
/// thinks in; the result is in pixels because that is what the display can
/// actually show. Every cell is a whole number of device pixels, so all cell
/// edges are sharp and all cells are the same size.
///
/// ## Accuracy of the millimetres
///
/// Points-per-inch comes from `ScreenGeometry.pointsPerInch(scale:)`, which is
/// derived from the display scale rather than a per-model table and is within
/// about 4% across Face ID iPhones. CalibMe's own mapping does not need the
/// physical size — it uses only the marker centre in the scene image — so this
/// matters only if the marker's size is used to estimate its distance. Measure
/// the marker once with a ruler if it is.
struct CalibMeMarkerLayout: Equatable {

    /// Cells along one side of the black square, border included.
    let cellsPerSide: Int
    /// Device pixels per cell.
    let pixelsPerCell: Int
    /// Display scale the layout was computed for.
    let scale: Double
    let requestedSideMillimeters: Double
    /// True when the requested size did not fit and the largest fitting size
    /// was used instead.
    let wasClamped: Bool

    static let millimetersPerInch = 25.4

    /// - Parameters:
    ///   - areaWidthPoints / areaHeightPoints: the area the marker is centred
    ///     in (the safe area).
    ///   - maxHeightFraction: share of the height the marker may take, leaving
    ///     room above and below for the controls.
    init(requestedSideMillimeters: Double,
         cellsPerSide: Int,
         areaWidthPoints: Double,
         areaHeightPoints: Double,
         scale: Double,
         maxHeightFraction: Double = 0.45) {
        let cells = max(1, cellsPerSide)
        let safeScale = scale.isFinite && scale > 0 ? scale : 1
        let width = areaWidthPoints.isFinite ? max(0, areaWidthPoints) : 0
        let height = areaHeightPoints.isFinite ? max(0, areaHeightPoints) : 0
        // Capped at a metre: no phone is that wide, and it keeps the rounding
        // below from overflowing on a corrupted stored value.
        let requested = requestedSideMillimeters.isFinite
            ? min(max(0, requestedSideMillimeters), 1000) : 0

        let pointsPerMillimeter = ScreenGeometry.pointsPerInch(scale: safeScale)
            / CalibMeMarkerLayout.millimetersPerInch
        let wanted = Int((requested * pointsPerMillimeter * safeScale / Double(cells)).rounded())

        // A detector needs white around the black square, so keep one cell of
        // white on each side horizontally. Vertically the controls sit well
        // clear of the marker once it is held to `maxHeightFraction`.
        let byWidth = Int((width * safeScale / Double(cells + 2)).rounded(.down))
        let byHeight = Int((height * safeScale * maxHeightFraction / Double(cells)).rounded(.down))
        let limit = max(1, min(byWidth, byHeight))

        self.cellsPerSide = cells
        self.pixelsPerCell = max(1, min(wanted, limit))
        self.scale = safeScale
        self.requestedSideMillimeters = requested
        self.wasClamped = wanted > limit
    }

    var pointsPerInch: Double { ScreenGeometry.pointsPerInch(scale: scale) }
    var pointsPerMillimeter: Double { pointsPerInch / CalibMeMarkerLayout.millimetersPerInch }

    /// Side of the black square, border included.
    var sidePixels: Int { pixelsPerCell * cellsPerSide }
    var sidePoints: Double { Double(sidePixels) / scale }
    var cellPoints: Double { Double(pixelsPerCell) / scale }
    /// Physical side actually shown (see the accuracy note on the type).
    var sideMillimeters: Double { sidePoints / pointsPerMillimeter }
}

/// Everything about the marker as it is shown right now: which marker, how
/// big, and where its centre is. Captured when a run starts, so the record
/// describes what was on screen rather than what was configured.
struct CalibMeMarkerPlacement: Equatable {
    var marker: ArUcoMarker
    var layout: CalibMeMarkerLayout
    /// Marker centre in GLOBAL display points (y from the top of the display).
    var centerGlobal: CGPoint
    /// Usable screen size in points, as in `SessionMetadata`.
    var screenWidthPoints: Double
    var screenHeightPoints: Double
}
