import Foundation

/// Output of `manage.py serve`. The previous run is kept next to it.
public struct LogFile: Sendable {
    public let url: URL

    public init(folder: URL) {
        url = folder.appendingPathComponent("nadir.log")
    }

    public static var standard: LogFile {
        let library = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask)[0]
        return LogFile(folder: library.appendingPathComponent("Logs/Nadir"))
    }

    func startNew() throws -> FileHandle {
        let files = FileManager.default
        try files.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let previous = url.deletingLastPathComponent().appendingPathComponent("nadir.previous.log")
        if files.fileExists(atPath: url.path) {
            try? files.removeItem(at: previous)
            try files.moveItem(at: url, to: previous)
        }
        files.createFile(atPath: url.path, contents: nil, attributes: [.posixPermissions: 0o600])
        return try FileHandle(forWritingTo: url)
    }

    func lastLines(_ count: Int = 6) -> String {
        let text = (try? String(contentsOf: url, encoding: .utf8)) ?? ""
        return text.split(whereSeparator: \.isNewline).suffix(count).joined(separator: "\n")
    }
}
