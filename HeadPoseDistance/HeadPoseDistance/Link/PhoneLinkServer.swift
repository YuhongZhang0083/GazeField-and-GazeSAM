import Foundation
import Network

/// Errors surfaced to the recording flow when the Mac cannot be commanded.
enum LinkError: LocalizedError, Equatable {
    case notConnected
    case timedOut
    case refused(String)
    case sendFailed(String)

    var errorDescription: String? {
        switch self {
        case .notConnected:
            return "The Mac is not connected. Check the USB cable and that "
                 + "aria_dual_stream.py is running with --phone-link."
        case .timedOut:
            return "The Mac did not answer in time."
        case .refused(let reason):
            return "The Mac refused: \(reason)"
        case .sendFailed(let reason):
            return "Could not reach the Mac: \(reason)"
        }
    }
}

/// TCP listener the Mac dials into over the USB-C cable.
///
/// The app is the *server* purely because of how the cable works: usbmux (the
/// channel Xcode already uses) can only open connections **into** the phone.
/// The phone is still the one giving orders — see `LinkProtocol`.
///
/// Nothing here touches the network: usbmux hands us a loopback connection, so
/// no Wi-Fi, no pairing, and no data leaves the cable.
@MainActor
final class PhoneLinkServer: ObservableObject {

    enum State: Equatable {
        case off
        case waiting          // listening, Mac has not dialled in
        case connected
        case failed(String)

        var isConnected: Bool { self == .connected }
    }

    // MARK: Published state
    @Published private(set) var state: State = .off
    /// Most recent `status` broadcast from the capture script (fps, counters).
    @Published private(set) var status: LinkReply?
    /// Clock agreement from the latest ping. Nil until the first exchange.
    @Published private(set) var clock: ClockAgreement?
    /// Aria capture directory currently recording, when the Mac reported one.
    @Published private(set) var ariaSession: String?

    // MARK: Internals
    private let queue = DispatchQueue(label: "com.headposedistance.phonelink")
    private var listener: NWListener?
    private var connection: NWConnection?
    private var buffer = Data()
    private var nextSeq = 1
    private var pending: [Int: CheckedContinuation<LinkReply, Error>] = [:]
    private var pingTask: Task<Void, Never>?

    /// How often to re-measure the clock offset while connected.
    private let pingInterval: Duration = .seconds(10)
    private let replyTimeout: Duration = .seconds(3)

    // MARK: - Lifecycle

    func start() {
        guard listener == nil else { return }
        let parameters = NWParameters.tcp
        parameters.allowLocalEndpointReuse = true
        parameters.includePeerToPeer = false

        do {
            let listener = try NWListener(using: parameters,
                                          on: NWEndpoint.Port(rawValue: LinkProtocol.port)!)
            listener.stateUpdateHandler = { [weak self] newState in
                Task { @MainActor in self?.handleListener(newState) }
            }
            listener.newConnectionHandler = { [weak self] connection in
                Task { @MainActor in self?.adopt(connection) }
            }
            self.listener = listener
            listener.start(queue: queue)
        } catch {
            state = .failed(error.localizedDescription)
        }
    }

    func stop() {
        pingTask?.cancel()
        pingTask = nil
        dropConnection()
        listener?.cancel()
        listener = nil
        state = .off
    }

    // MARK: - Commands

    /// Tells the Mac to start an Aria recording paired with this iPhone
    /// session. Returns the Aria capture directory it opened.
    @discardableResult
    func startSession(id: String, mode: String) async throws -> String {
        var command = command(.startSession)
        command.id = id
        command.mode = mode
        command.clockOffsetSeconds = clock?.offsetSeconds
        command.clockRTTSeconds = clock?.roundTripSeconds
        let reply = try await send(command)
        ariaSession = reply.ariaSession
        return reply.ariaSession ?? ""
    }

    /// Tells the Mac to close out the paired Aria recording.
    @discardableResult
    func stopSession(id: String) async throws -> String {
        var command = command(.stopSession)
        command.id = id
        let reply = try await send(command)
        ariaSession = nil
        return reply.ariaSession ?? ""
    }

    /// Uploads a finished recording's head poses so the Mac can write them
    /// beside the eye video, ready for the offline gaze-field scripts.
    ///
    /// Chunked: a whole session is a few hundred kB, and one oversized line
    /// would sit in the socket buffer far longer than the per-command timeout
    /// allows.
    func uploadSamples(_ rows: [SampleUpload],
                       metadata: SampleUploadMetadata,
                       chunkSize: Int = 500) async throws {
        var index = 0
        var first = true
        while index < rows.count {
            let end = min(index + chunkSize, rows.count)
            var command = command(.samples)
            command.rows = Array(rows[index..<end])
            if first {
                command.metadata = metadata
                first = false
            }
            // A big chunk needs longer than a control command's 3 s.
            _ = try await send(command, timeout: .seconds(15))
            index = end
        }
    }

    /// Measures the phone/Mac clock offset. Called on connect and periodically.
    func syncClock() async {
        let sent = Date().timeIntervalSince1970
        guard let reply = try? await send(command(.ping)),
              let hostReplied = reply.hostUnixSeconds else { return }
        clock = ClockAgreement(sent: sent,
                               hostReplied: hostReplied,
                               received: Date().timeIntervalSince1970)
    }

    // MARK: - Connection handling

    private func handleListener(_ newState: NWListener.State) {
        switch newState {
        case .ready:
            if !state.isConnected { state = .waiting }
        case .failed(let error):
            state = .failed(error.localizedDescription)
        case .cancelled:
            state = .off
        default:
            break
        }
    }

    private func adopt(_ incoming: NWConnection) {
        // One relay at a time; a fresh dial replaces a stale socket.
        dropConnection()
        connection = incoming
        buffer = Data()

        incoming.stateUpdateHandler = { [weak self] newState in
            Task { @MainActor in
                guard let self else { return }
                switch newState {
                case .ready:
                    self.state = .connected
                    self.receive()
                    self.beginPinging()
                    var hello = self.command(.hello)
                    hello.device = DeviceInfo.modelIdentifier
                    Task { _ = try? await self.send(hello) }
                case .failed, .cancelled:
                    self.dropConnection()
                default:
                    break
                }
            }
        }
        incoming.start(queue: queue)
    }

    private func dropConnection() {
        pingTask?.cancel()
        pingTask = nil
        connection?.cancel()
        connection = nil
        buffer = Data()
        status = nil
        ariaSession = nil
        // Fail anything still waiting rather than leaking continuations.
        for (_, continuation) in pending {
            continuation.resume(throwing: LinkError.notConnected)
        }
        pending.removeAll()
        if listener != nil, state != .off {
            state = .waiting
        }
    }

    private func beginPinging() {
        pingTask?.cancel()
        pingTask = Task { @MainActor [weak self] in
            guard let self else { return }
            await self.syncClock()
            while !Task.isCancelled {
                try? await Task.sleep(for: self.pingInterval)
                guard !Task.isCancelled, self.state.isConnected else { return }
                await self.syncClock()
            }
        }
    }

    private func receive() {
        connection?.receive(minimumIncompleteLength: 1,
                            maximumLength: 8192) { [weak self] data, _, isComplete, error in
            Task { @MainActor in
                guard let self else { return }
                if let data, !data.isEmpty {
                    self.ingest(data)
                }
                if isComplete || error != nil {
                    self.dropConnection()
                } else {
                    self.receive()
                }
            }
        }
    }

    private func ingest(_ data: Data) {
        buffer.append(data)
        let (lines, remainder) = LinkCodec.split(buffer: buffer)
        buffer = remainder
        for line in lines {
            guard let reply = LinkCodec.decode(line: line) else { continue }
            handle(reply)
        }
    }

    private func handle(_ reply: LinkReply) {
        switch reply.type {
        case "status":
            status = reply
        case "ack", "pong":
            guard let seq = reply.seq,
                  let continuation = pending.removeValue(forKey: seq) else { return }
            if reply.ok == false {
                continuation.resume(throwing: LinkError.refused(reply.error ?? "unknown"))
            } else {
                continuation.resume(returning: reply)
            }
        default:
            break
        }
    }

    // MARK: - Send / await ack

    private func command(_ kind: LinkCommand.Kind) -> LinkCommand {
        defer { nextSeq += 1 }
        return LinkCommand(type: kind, seq: nextSeq)
    }

    @discardableResult
    private func send(_ command: LinkCommand,
                      timeout: Duration? = nil) async throws -> LinkReply {
        guard let connection, state.isConnected || command.type == .hello else {
            throw LinkError.notConnected
        }
        let deadline = timeout ?? replyTimeout
        let data = try LinkCodec.encode(command)
        let seq = command.seq

        return try await withCheckedThrowingContinuation { continuation in
            pending[seq] = continuation
            connection.send(content: data, completion: .contentProcessed { [weak self] error in
                guard let error else { return }
                Task { @MainActor in
                    self?.fail(seq: seq, with: .sendFailed(error.localizedDescription))
                }
            })
            // Bound the wait; the relay may be wedged or the cable pulled.
            Task { @MainActor [weak self] in
                try? await Task.sleep(for: deadline)
                self?.fail(seq: seq, with: .timedOut)
            }
        }
    }

    /// Resolves a pending command with an error. Removal from `pending` is the
    /// single claim point, so a continuation can never be resumed twice.
    private func fail(seq: Int, with error: LinkError) {
        guard let continuation = pending.removeValue(forKey: seq) else { return }
        continuation.resume(throwing: error)
    }
}
