import CryptoKit
import Foundation

/// Opens the dashboard without an account. The secret changes each time the app starts Nadir,
/// and Nadir only receives its SHA-256: nothing in its environment opens the dashboard.
struct AppAccess: Sendable {
    static let environmentKey = "NADIR_APP_SECRET_SHA256"

    /// Keeps no cookie or cache.
    private static let session = URLSession(configuration: .ephemeral)

    let secret: String

    static func create() -> AppAccess {
        AppAccess(secret: randomHex())
    }

    var fingerprint: String {
        SHA256.hash(data: Data(secret.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    private static func randomHex() -> String {
        SymmetricKey(size: .bits256).withUnsafeBytes { $0.map { String(format: "%02x", $0) }.joined() }
    }

    /// Ask Nadir for a link that works once. Nil when Nadir does not accept this app.
    func link(to dashboard: URL) async -> URL? {
        guard let (status, data) = try? await post("app/link/", to: dashboard), status == 200,
              let path = try? JSONDecoder().decode([String: String].self, from: data)["path"],
              path.hasPrefix("/app/open/") else { return nil }
        return URL(string: path, relativeTo: dashboard)?.absoluteURL
    }

    func get(_ path: String, from dashboard: URL) async throws -> (status: Int, body: Data) {
        try await send(URLRequest(url: dashboard.appendingPathComponent(path), timeoutInterval: 10))
    }

    func post(
        _ path: String,
        to dashboard: URL,
        body: String = "",
        timeout: TimeInterval = 5
    ) async throws -> (status: Int, body: Data) {
        let form = String(Self.randomHex().prefix(32))
        var request = URLRequest(url: dashboard.appendingPathComponent(path), timeoutInterval: timeout)
        request.httpMethod = "POST"
        request.httpBody = Data(body.utf8)
        request.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        // Django's protection against forged forms: the same value twice.
        request.setValue("csrftoken=\(form)", forHTTPHeaderField: "Cookie")
        request.setValue(form, forHTTPHeaderField: "X-CSRFToken")
        return try await send(request)
    }

    private func send(_ request: URLRequest) async throws -> (status: Int, body: Data) {
        var request = request
        request.httpShouldHandleCookies = false
        request.setValue("Bearer \(secret)", forHTTPHeaderField: "Authorization")
        let (data, response) = try await Self.session.data(for: request)
        return ((response as? HTTPURLResponse)?.statusCode ?? 0, data)
    }
}

/// Keeps the secret for an app that was closed by force while its Nadir still runs.
public struct SecretFile: Sendable {
    public let url: URL

    public init(folder: URL) {
        url = folder.appendingPathComponent("session-secret")
    }

    public static var standard: SecretFile {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return SecretFile(folder: support.appendingPathComponent("Nadir"))
    }

    func load() -> AppAccess? {
        guard let secret = try? String(contentsOf: url, encoding: .utf8), !secret.isEmpty else { return nil }
        return AppAccess(secret: secret)
    }

    /// Only this macOS user can read the file, from its creation on.
    func save(_ access: AppAccess) {
        let files = FileManager.default
        try? files.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        remove()
        files.createFile(
            atPath: url.path,
            contents: Data(access.secret.utf8),
            attributes: [.posixPermissions: 0o600]
        )
    }

    func remove() {
        try? FileManager.default.removeItem(at: url)
    }
}
