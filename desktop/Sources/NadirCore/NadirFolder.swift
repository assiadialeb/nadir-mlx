import Foundation

/// The Nadir to run: a checkout with its virtual environment, or the one inside the app.
public struct NadirFolder: Equatable, Sendable {
    public enum Problem: Error, Equatable, LocalizedError {
        case notNadir(String)
        case noPython(String)

        public var errorDescription: String? {
            switch self {
            case .notNadir(let path):
                return "\(path) is not a Nadir-MLX folder: manage.py was not found."
            case .noPython(let path):
                return "No virtual environment in \(path). Create one in \"venv\" and install requirements.txt."
            }
        }
    }

    /// The code, with `manage.py`.
    public let url: URL
    public let python: URL
    /// Where Nadir writes. The same folder for a checkout; never inside the app, which stays unchanged.
    public let data: URL
    public var isBuiltIn: Bool { data != url }

    public init(_ url: URL) throws {
        let files = FileManager.default
        let isNadir = ["manage.py", "orchestrator"].allSatisfy {
            files.fileExists(atPath: url.appendingPathComponent($0).path)
        }
        guard isNadir else { throw Problem.notNadir(url.path) }
        // Same order as Nadir itself when it launches a model server.
        let candidates = ["venv", ".venv"].map { url.appendingPathComponent("\($0)/bin/python") }
        guard let python = candidates.first(where: { files.isExecutableFile(atPath: $0.path) }) else {
            throw Problem.noPython(url.path)
        }
        self.url = url
        self.python = python
        data = url
    }

    /// The Nadir inside the app. Nil when the app was built around a checkout.
    public init?(resources: URL, data: URL = NadirFolder.standardData) {
        let code = resources.appendingPathComponent("nadir")
        let python = resources.appendingPathComponent("python/bin/python3")
        let files = FileManager.default
        guard files.fileExists(atPath: code.appendingPathComponent("manage.py").path),
              files.isExecutableFile(atPath: python.path) else { return nil }
        url = code
        self.python = python
        self.data = data
    }

    public static var standardData: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Nadir")
    }

    /// The MLX made for macOS 26 and later, which uses the neural accelerators of recent Macs.
    private var fasterMLX: URL? {
        let folder = python.deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("mlx-macos26")
        guard #available(macOS 26, *), FileManager.default.fileExists(atPath: folder.path) else { return nil }
        return folder
    }

    private static var pythonCache: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Nadir/python")
    }

    /// Only this macOS user can open the folder: it holds the database and a secret key.
    func createData() throws {
        guard isBuiltIn else { return }
        try FileManager.default.createDirectory(
            at: data,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
    }

    /// Dashboard address, read like Nadir does: the environment, `.env`, then the settings page.
    /// While Nadir runs, its own port counts: a saved one only applies after a restart.
    public func dashboardURL(environment: [String: String] = ProcessInfo.processInfo.environment) -> URL {
        let text = (try? String(contentsOf: data.appendingPathComponent(".env"), encoding: .utf8)) ?? ""
        let file = Self.values(in: text, keys: ["DJANGO_HTTP_PORT", "DJANGO_BIND_HOST"])
        func value(_ key: String) -> String? { environment[key] ?? file[key] }
        let port = runningPort ?? value("DJANGO_HTTP_PORT").flatMap(Int.init) ?? savedPort ?? 8000
        var host = value("DJANGO_BIND_HOST") ?? "127.0.0.1"
        if host.isEmpty || host == "0.0.0.0" || host == "::" { host = "127.0.0.1" }
        var components = URLComponents()
        components.scheme = "http"
        components.host = host
        components.port = port
        components.path = "/"
        return components.url ?? URL(string: "http://127.0.0.1:8000/")!
    }

    private var savedPort: Int? {
        let values = json("data/settings.json")?["values"] as? [String: Any]
        return (values?["DJANGO_HTTP_PORT"] as? String).flatMap(Int.init)
    }

    /// Port written by the `serve` that runs now.
    private var runningPort: Int? {
        guard let record = json("data/runtime/serve.json"),
              let pid = record["pid"] as? Int32, pid > 1, kill(pid, 0) == 0 else { return nil }
        return record["ui_port"] as? Int
    }

    private func json(_ path: String) -> [String: Any]? {
        guard let data = try? Data(contentsOf: data.appendingPathComponent(path)) else { return nil }
        return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    }

    /// Read only the requested keys: `.env` also holds secrets the app has no use for.
    static func values(in text: String, keys: Set<String>) -> [String: String] {
        var found: [String: String] = [:]
        for line in text.split(whereSeparator: \.isNewline) {
            var entry = line.trimmingCharacters(in: .whitespaces)
            if entry.hasPrefix("export ") { entry = String(entry.dropFirst(7)) }
            guard let equal = entry.firstIndex(of: "=") else { continue }
            let key = entry[..<equal].trimmingCharacters(in: .whitespaces)
            guard keys.contains(key) else { continue }
            var value = String(entry[entry.index(after: equal)...])
            if let comment = value.range(of: " #") { value = String(value[..<comment.lowerBound]) }
            found[key] = value.trimmingCharacters(in: CharacterSet(charactersIn: " \t\"'"))
        }
        return found
    }

    /// Apps opened from Finder get a minimal PATH: add the usual tool folders (ffmpeg…).
    func childEnvironment(from base: [String: String]) -> [String: String] {
        var environment = base
        if isBuiltIn {
            environment["NADIR_HOME"] = data.path
            // Use the packages of the app only, and keep the cache of Python out of it.
            environment["PYTHONNOUSERSITE"] = "1"
            environment["PYTHONPYCACHEPREFIX"] = Self.pythonCache.path
            for name in ["PYTHONHOME", "VIRTUAL_ENV"] { environment[name] = nil }
            environment["PYTHONPATH"] = fasterMLX?.path
        }
        var folders = (base["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin").split(separator: ":").map(String.init)
        for folder in ["/opt/homebrew/bin", "/usr/local/bin"] where !folders.contains(folder) {
            folders.append(folder)
        }
        environment["PATH"] = folders.joined(separator: ":")
        environment["PYTHONUNBUFFERED"] = "1"
        return environment
    }
}
