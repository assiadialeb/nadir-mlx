import Foundation

public enum Dashboard {
    public enum Answer: Equatable, Sendable {
        case nadir
        case otherProgram
        case nothing
    }

    /// Keeps no cookie or cache: these requests only check who answers.
    private static let session = URLSession(configuration: .ephemeral)

    static func classify(status: Int, body: String) -> Answer {
        status == 200 && body.contains("Nadir MLX") ? .nadir : .otherProgram
    }

    /// Ask the login page, which is public, who is listening.
    public static func probe(_ dashboard: URL) async -> Answer {
        var request = URLRequest(url: dashboard.appendingPathComponent("login/"))
        request.timeoutInterval = 4
        request.cachePolicy = .reloadIgnoringLocalCacheData
        do {
            let (data, response) = try await session.data(for: request)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            return classify(status: status, body: String(decoding: data, as: UTF8.self))
        } catch let error as URLError where error.code == .cannotConnectToHost {
            return .nothing
        } catch {
            // Slow or broken, but something listens: starting a second copy would fail.
            return .otherProgram
        }
    }
}

public enum Activity {
    /// True while a client is connected to a model server. The gateway only keeps
    /// such a connection during a request and for a few seconds after it.
    public static func modelSeemsBusy() async -> Bool {
        let result = try? await Command.run(
            URL(fileURLWithPath: "/usr/sbin/lsof"),
            ["-nP", "-iTCP:11400-11500", "-sTCP:ESTABLISHED", "-t"]
        )
        return !(result?.output.isEmpty ?? true)
    }
}
