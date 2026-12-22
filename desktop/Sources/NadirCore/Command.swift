import Foundation

enum Command {
    struct Result: Sendable {
        let status: Int32
        let output: String
    }

    /// Run a program to its end and return its exit code and combined output.
    static func run(
        _ executable: URL,
        _ arguments: [String],
        folder: URL? = nil,
        environment: [String: String]? = nil
    ) async throws -> Result {
        try await Task.detached {
            let process = Process()
            let pipe = Pipe()
            process.executableURL = executable
            process.arguments = arguments
            process.currentDirectoryURL = folder
            if let environment { process.environment = environment }
            process.standardInput = FileHandle.nullDevice
            process.standardOutput = pipe
            process.standardError = pipe
            try process.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            let text = String(decoding: data, as: UTF8.self)
            return Result(
                status: process.terminationStatus,
                output: text.trimmingCharacters(in: .whitespacesAndNewlines)
            )
        }.value
    }
}
