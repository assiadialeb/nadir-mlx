import Foundation

/// Starts, watches and stops the dashboard, the gateway and the model servers.
@MainActor
public final class NadirStack {
    public enum State: Equatable, Sendable {
        case stopped
        case starting
        case running
        case stopping
        case failed(String)
    }

    public struct StopError: Error, LocalizedError {
        public let errorDescription: String?
    }

    public struct SwitchError: Error, LocalizedError {
        public let errorDescription: String?
    }

    public private(set) var state: State = .stopped {
        didSet { if state != oldValue { onChange?(state) } }
    }
    public var onChange: ((State) -> Void)?
    public let folder: NadirFolder
    /// Read each time: the port can change when Nadir restarts from its settings page.
    public var dashboard: URL { folder.dashboardURL(environment: environment) }
    public let log: LogFile

    private let secretFile: SecretFile
    private var access: AppAccess?
    private let environment: [String: String]
    private let readyTimeout: TimeInterval
    private let watchInterval: TimeInterval
    private var serve: Process?
    private var watch: Task<Void, Never>?

    public init(
        folder: NadirFolder,
        log: LogFile = .standard,
        secretFile: SecretFile = .standard,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        readyTimeout: TimeInterval = 120,
        watchInterval: TimeInterval = 15
    ) {
        self.folder = folder
        self.log = log
        self.secretFile = secretFile
        self.environment = environment
        self.readyTimeout = readyTimeout
        self.watchInterval = watchInterval
    }

    /// Connect to a running Nadir, or start one.
    public func start() async {
        switch state {
        case .starting, .running, .stopping: return
        case .stopped, .failed: break
        }
        state = .starting
        switch await Dashboard.probe(dashboard) {
        case .nadir:
            // Useful after a forced quit; a Nadir started elsewhere refuses it.
            access = secretFile.load()
            becomeRunning()
        case .otherProgram:
            state = .failed("Another program already uses \(dashboard.absoluteString), or Nadir-MLX is too slow to answer.")
        case .nothing:
            await launch()
        }
    }

    /// A link that opens the dashboard without an account, once. Nil when Nadir asks for one.
    public func signInLink() async -> URL? {
        await access?.link(to: dashboard)
    }

    /// What the menu bar shows. Nil when Nadir does not run, or was not started by this app.
    public func menu() async -> MenuContent? {
        guard state == .running, let answer = try? await access?.get("app/menu/", from: dashboard),
              answer.status == 200 else { return nil }
        return MenuContent(json: answer.body)
    }

    /// Turn a model on or off. Stopping one waits until it left memory.
    public func turn(_ model: MenuContent.Model, on: Bool) async throws {
        guard let access else { return }
        let answer = try await access.post(
            "app/menu/\(model.id)/", to: dashboard, body: on ? "on=1" : "on=0", timeout: 90)
        guard answer.status != 200 else { return }
        let reason = try? JSONDecoder().decode([String: String].self, from: answer.body)["error"]
        throw SwitchError(errorDescription: reason ?? "Nadir-MLX refused the change (code \(answer.status)).")
    }

    private func launch() async {
        let process = Process()
        let access = AppAccess.create()
        secretFile.save(access)
        self.access = access
        do {
            try folder.createData()
            let output = try log.startNew()
            process.executableURL = folder.python
            process.arguments = ["manage.py", "serve"]
            process.currentDirectoryURL = folder.url
            var childEnvironment = folder.childEnvironment(from: environment)
            childEnvironment[AppAccess.environmentKey] = access.fingerprint
            childEnvironment[LogFile.environmentKey] = log.url.path
            process.environment = childEnvironment
            process.standardInput = FileHandle.nullDevice
            process.standardOutput = output
            process.standardError = output
            process.terminationHandler = { [weak self] ended in
                let status = ended.terminationStatus
                Task { @MainActor in self?.serveEnded(ended, status: status) }
            }
            try process.run()
        } catch {
            state = .failed("Nadir-MLX could not be started. \(error.localizedDescription)")
            return
        }
        serve = process
        let deadline = Date().addingTimeInterval(readyTimeout)
        while state == .starting, Date() < deadline {
            if await Dashboard.probe(dashboard) == .nadir {
                if state == .starting { becomeRunning() }
                return
            }
            try? await Task.sleep(for: .milliseconds(500))
        }
        if state == .starting {
            state = .failed("Nadir-MLX did not answer within \(Int(readyTimeout)) seconds.")
        }
    }

    private func serveEnded(_ process: Process, status: Int32) {
        guard process === serve else { return }
        serve = nil
        guard state == .starting || state == .running else { return }
        watch?.cancel()
        if state == .running, status == 0 {
            state = .stopped  // Stopped on purpose, for example with `manage.py stop`.
        } else {
            state = .failed("Nadir-MLX stopped unexpectedly (code \(status)).\n\n\(log.lastLines())")
        }
    }

    private func becomeRunning() {
        state = .running
        watch?.cancel()
        watch = Task { [weak self] in
            var misses = 0
            while !Task.isCancelled {
                guard let interval = self?.watchInterval else { return }
                try? await Task.sleep(for: .seconds(interval))
                guard let self, !Task.isCancelled, self.state == .running else { return }
                misses = await Dashboard.probe(self.dashboard) == .nadir ? 0 : misses + 1
                guard misses >= 3, self.state == .running else { continue }
                // A Nadir started elsewhere has no exit code to read.
                self.state = self.serve == nil ? .stopped : .failed("Nadir-MLX no longer answers.")
                return
            }
        }
    }

    /// Stop everything, model servers included.
    public func stop() async throws {
        guard state != .stopping else { return }
        watch?.cancel()
        state = .stopping
        let result: Command.Result
        do {
            result = try await Command.run(
                folder.python,
                ["manage.py", "stop"],
                folder: folder.url,
                environment: folder.childEnvironment(from: environment)
            )
        } catch {
            throw failStop("Nadir-MLX could not be stopped. \(error.localizedDescription)")
        }
        guard result.status == 0 else {
            throw failStop(String(result.output.suffix(600)))
        }
        guard await Dashboard.probe(dashboard) != .nadir else {
            throw failStop("The Nadir-MLX that answers at \(dashboard.absoluteString) runs from another folder.")
        }
        access = nil
        secretFile.remove()
        state = .stopped
    }

    private func failStop(_ message: String) -> StopError {
        state = .failed(message)
        return StopError(errorDescription: message)
    }
}
