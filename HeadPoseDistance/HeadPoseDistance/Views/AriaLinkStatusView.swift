import SwiftUI

/// One-line health readout for the USB relay to the Mac: is it connected, is
/// the Aria actually delivering frames, and how well do the clocks agree.
///
/// The operator needs all three at a glance — "connected" alone is not enough,
/// because the relay can be up while the glasses deliver nothing (the known
/// 0-frames failure).
struct AriaLinkStatusView: View {
    @ObservedObject var link: PhoneLinkServer

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Circle()
                    .fill(tint)
                    .frame(width: 9, height: 9)
                Text(headline)
                    .font(.callout.weight(.medium))
            }

            if let detail {
                Text(detail)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var tint: Color {
        switch link.state {
        case .connected:  return framesFlowing ? .green : .yellow
        case .waiting:    return .orange
        case .failed:     return .red
        case .off:        return .secondary
        }
    }

    private var headline: String {
        switch link.state {
        case .off:
            return "Aria relay off"
        case .waiting:
            return "Waiting for the Mac…"
        case .failed(let reason):
            return "Relay failed: \(reason)"
        case .connected:
            return framesFlowing ? "Aria ready" : "Mac connected — no Aria frames"
        }
    }

    private var detail: String? {
        guard link.state.isConnected else { return nil }
        var parts: [String] = []
        if let status = link.status {
            parts.append(String(format: "rgb %.0f fps · eye %.0f fps",
                                status.rgbFPS ?? 0, status.eyeFPS ?? 0))
            if status.recording == true { parts.append("REC") }
        }
        if let clock = link.clock {
            parts.append(String(format: "clock ±%.1f ms",
                                clock.uncertaintySeconds * 1000))
        }
        return parts.isEmpty ? nil : parts.joined(separator: "  ")
    }

    /// The relay reports fps every couple of seconds; treat anything above a
    /// trickle as the streams being alive.
    private var framesFlowing: Bool {
        guard let status = link.status else { return false }
        return (status.rgbFPS ?? 0) > 1 && (status.eyeFPS ?? 0) > 1
    }
}
