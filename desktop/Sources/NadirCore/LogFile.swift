import Foundation

/// Output of `manage.py serve`. The previous run is kept next to it.
/// Nadir shortens it when it gets too large (`log_limit.py`).
public struct LogFile: Sendable {
    /// Tells Nadir where this log is.
    static let environmentKey = "NADIR_APP_LOG"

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
        // Append mode: the log can be shortened while Nadir writes.
        let descriptor = open(url.path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0o600)
        guard descriptor >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        return FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
    }

    func lastLines(_ count: Int = 6) -> String {
        let text = (try? String(contentsOf: url, encoding: .utf8)) ?? ""
        return text.split(whereSeparator: \.isNewline).suffix(count).joined(separator: "\n")
    }
}
