import Foundation
import Testing

@testable import NadirCore

/// A folder that looks like Nadir, with a shell script in place of Python.
private struct FakeCheckout {
    let root: URL
    let log: LogFile
    var secretFile: SecretFile { SecretFile(folder: root.appendingPathComponent("support")) }
    let port = Int.random(in: 20000...29999)

    init(python script: String = "exit 0", venv: String = "venv") throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("nadir-\(UUID().uuidString)")
        log = LogFile(folder: root.appendingPathComponent("app-logs"))
        let files = FileManager.default
        let bin = root.appendingPathComponent("\(venv)/bin")
        try files.createDirectory(at: bin, withIntermediateDirectories: true)
        try files.createDirectory(at: root.appendingPathComponent("orchestrator"), withIntermediateDirectories: true)
        try Data().write(to: root.appendingPathComponent("manage.py"))
        let python = bin.appendingPathComponent("python")
        try Data("#!/bin/sh\n\(script)\n".utf8).write(to: python)
        try files.setAttributes([.posixPermissions: 0o755], ofItemAtPath: python.path)
    }

    @MainActor
    func stack(readyTimeout: TimeInterval = 15) throws -> NadirStack {
        NadirStack(
            folder: try NadirFolder(root),
            log: log,
            secretFile: secretFile,
            environment: ["DJANGO_HTTP_PORT": "\(port)", "PATH": "/usr/bin:/bin"],
            readyTimeout: readyTimeout,
            watchInterval: 0.2
        )
    }

    /// Like `working`, and gives a link only to the app that knows the secret.
    static let withoutAccount = """
        case "$2" in
        serve)
          echo $$ > pid
          exec /usr/bin/python3 -c '
        import hashlib, http.server, os
        class Page(http.server.BaseHTTPRequestHandler):
            def answer(self, status, body):
                self.send_response(status); self.end_headers(); self.wfile.write(body)
            def do_GET(self): self.answer(200, b"Nadir MLX")
            def do_POST(self):
                sent = self.headers["Authorization"].removeprefix("Bearer ")
                form = self.headers["X-CSRFToken"]
                known = hashlib.sha256(sent.encode()).hexdigest() == os.environ["NADIR_APP_SECRET_SHA256"]
                safe = len(form) == 32 and self.headers["Cookie"] == "csrftoken=" + form
                ok = known and safe and self.path == "/app/link/" and sent not in str(os.environ)
                self.answer(200 if ok else 403, b"{\\"path\\": \\"/app/open/abc/\\"}")
            def log_message(self, *args): pass
        http.server.HTTPServer(("127.0.0.1", int(os.environ["DJANGO_HTTP_PORT"])), Page).serve_forever()' ;;
        stop) kill "$(cat pid)"; sleep 0.3 ;;
        esac
        """

    /// `serve` answers like the dashboard until `stop` ends it.
    static func working(title: String = "Nadir MLX") -> String {
        """
        case "$2" in
        serve)
          mkdir -p site/login; echo "<title>\(title)</title>" > site/login/index.html; echo $$ > pid
          exec /usr/bin/python3 -m http.server "$DJANGO_HTTP_PORT" --bind 127.0.0.1 --directory site ;;
        stop) kill "$(cat pid)"; sleep 0.3 ;;
        esac
        """
    }
}

@MainActor
private func wait(_ stack: NadirStack, until condition: (NadirStack.State) -> Bool) async {
    for _ in 0..<100 where !condition(stack.state) { try? await Task.sleep(for: .milliseconds(100)) }
}

@Suite struct FolderTests {
    @Test func folderWithoutManageIsRefused() {
        let url = FileManager.default.temporaryDirectory
        #expect(throws: NadirFolder.Problem.notNadir(url.path)) { try NadirFolder(url) }
    }

    @Test func bothEnvironmentNamesAreFound() throws {
        for venv in ["venv", ".venv"] {
            let folder = try NadirFolder(FakeCheckout(venv: venv).root)
            #expect(folder.python.path.hasSuffix("/\(venv)/bin/python"))
        }
    }

    @Test func addressComesFromTheDotEnvFile() throws {
        let checkout = try FakeCheckout()
        let env = "SECRET=x\nDJANGO_BIND_HOST=0.0.0.0\nexport DJANGO_HTTP_PORT=\"8123\"  # dashboard\n"
        try Data(env.utf8).write(to: checkout.root.appendingPathComponent(".env"))
        let folder = try NadirFolder(checkout.root)
        #expect(folder.dashboardURL(environment: [:]).absoluteString == "http://127.0.0.1:8123/")
        #expect(folder.dashboardURL(environment: ["DJANGO_HTTP_PORT": "9000"]).port == 9000)
    }

    @Test func addressDefaultsToPort8000() throws {
        let folder = try NadirFolder(FakeCheckout().root)
        #expect(folder.dashboardURL(environment: [:]).absoluteString == "http://127.0.0.1:8000/")
    }

    @Test func addressFollowsTheSettingsPage() throws {
        let root = try FakeCheckout().root
        let folder = try NadirFolder(root)
        let runtime = root.appendingPathComponent("data/runtime")
        try FileManager.default.createDirectory(at: runtime, withIntermediateDirectories: true)
        try Data(#"{"values": {"DJANGO_HTTP_PORT": "8200"}}"#.utf8)
            .write(to: root.appendingPathComponent("data/settings.json"))
        #expect(folder.dashboardURL(environment: [:]).port == 8200)
        #expect(folder.dashboardURL(environment: ["DJANGO_HTTP_PORT": "9000"]).port == 9000)

        let record = runtime.appendingPathComponent("serve.json")
        try Data("{\"pid\": \(getpid()), \"ui_port\": 8100}".utf8).write(to: record)
        #expect(folder.dashboardURL(environment: [:]).port == 8100)
        try Data(#"{"pid": 99999999, "ui_port": 8100}"#.utf8).write(to: record)
        #expect(folder.dashboardURL(environment: [:]).port == 8200)
    }

    @Test func onlyRequestedKeysAreRead() {
        #expect(NadirFolder.values(in: "A=1\nB=2\n#A=3", keys: ["A"]) == ["A": "1"])
    }

    @Test func homebrewIsAddedToThePath() {
        let path = NadirFolder.childEnvironment(from: ["PATH": "/usr/bin"])["PATH"]
        #expect(path == "/usr/bin:/opt/homebrew/bin:/usr/local/bin")
    }
}

@Suite struct WindowThemeTests {
    @Test func windowTakesTheThemeOfThePage() {
        #expect(WindowTheme(rawValue: "light")?.appearanceName == "NSAppearanceNameAqua")
        #expect(WindowTheme(rawValue: "dark")?.appearanceName == "NSAppearanceNameDarkAqua")
    }

    @Test func systemFollowsMacOS() throws {
        #expect(try #require(WindowTheme(rawValue: "system")).appearanceName == nil)
    }

    @Test func anUnknownThemeIsIgnored() {
        #expect(WindowTheme(rawValue: "blue") == nil)
    }
}

@Suite @MainActor struct StackTests {
    @Test func startsThenStops() async throws {
        let stack = try FakeCheckout(python: FakeCheckout.working()).stack()
        await stack.start()
        #expect(stack.state == .running)
        try await stack.stop()
        #expect(stack.state == .stopped)
        #expect(await Dashboard.probe(stack.dashboard) == .nothing)
    }

    @Test func connectsToARunningNadirWithoutASecondCopy() async throws {
        let checkout = try FakeCheckout(python: FakeCheckout.working())
        let first = try checkout.stack()
        await first.start()
        let second = try checkout.stack()
        let pid = try String(contentsOf: checkout.root.appendingPathComponent("pid"), encoding: .utf8)
        await second.start()
        #expect(second.state == .running)
        #expect(try String(contentsOf: checkout.root.appendingPathComponent("pid"), encoding: .utf8) == pid)
        try await second.stop()
        await wait(first) { $0 != .running }
        #expect(first.state != .running)
    }

    @Test func opensTheDashboardWithoutAnAccount() async throws {
        let checkout = try FakeCheckout(python: FakeCheckout.withoutAccount)
        let stack = try checkout.stack()
        await stack.start()
        #expect(await stack.signInLink()?.absoluteString == "http://127.0.0.1:\(checkout.port)/app/open/abc/")
        let file = checkout.secretFile.url
        let mode = try FileManager.default.attributesOfItem(atPath: file.path)[.posixPermissions] as? Int
        #expect(mode == 0o600)

        let afterForcedQuit = try checkout.stack()
        await afterForcedQuit.start()
        #expect(await afterForcedQuit.signInLink() != nil)

        try Data("another secret".utf8).write(to: file)
        let stranger = try checkout.stack()
        await stranger.start()
        #expect(await stranger.signInLink() == nil)

        try await stack.stop()
        #expect(await stack.signInLink() == nil)
        #expect(!FileManager.default.fileExists(atPath: file.path))
    }

    @Test func aNadirStartedElsewhereKeepsItsSignInPage() async throws {
        let checkout = try FakeCheckout(python: FakeCheckout.working())
        let terminal = try checkout.stack()
        await terminal.start()
        checkout.secretFile.remove()
        let stack = try checkout.stack()
        await stack.start()
        #expect(stack.state == .running)
        #expect(await stack.signInLink() == nil)
        try await stack.stop()
    }

    @Test func anotherProgramOnThePortIsNotTakenForNadir() async throws {
        let checkout = try FakeCheckout(python: FakeCheckout.working(title: "Something else"))
        let other = try checkout.stack(readyTimeout: 2)
        await other.start()  // Its page is not Nadir's, so it never becomes ready.
        let stack = try checkout.stack()
        await stack.start()
        guard case .failed(let reason) = stack.state else { Issue.record("\(stack.state)"); return }
        #expect(reason.contains("Another program"))
        try await stack.stop()
    }

    @Test func failureAtStartShowsTheLog() async throws {
        let stack = try FakeCheckout(python: "echo 'No module named django'; exit 3").stack()
        await stack.start()
        guard case .failed(let reason) = stack.state else { Issue.record("\(stack.state)"); return }
        #expect(reason.contains("code 3"))
        #expect(reason.contains("No module named django"))
    }

    @Test func crashIsReported() async throws {
        let checkout = try FakeCheckout(python: FakeCheckout.working())
        let stack = try checkout.stack()
        await stack.start()
        let pid = try String(contentsOf: checkout.root.appendingPathComponent("pid"), encoding: .utf8)
        kill(pid_t(pid.trimmingCharacters(in: .whitespacesAndNewlines))!, SIGKILL)
        await wait(stack) { $0 != .running }
        guard case .failed(let reason) = stack.state else { Issue.record("\(stack.state)"); return }
        #expect(reason.contains("unexpectedly"))
    }

    @Test func failedStopIsReported() async throws {
        let stack = try FakeCheckout(python: "echo 'model-x is still running'; exit 1").stack()
        await #expect(throws: NadirStack.StopError.self) { try await stack.stop() }
        #expect(stack.state == .failed("model-x is still running"))
    }

    @Test func previousLogIsKept() throws {
        let checkout = try FakeCheckout()
        try checkout.log.startNew().write(Data("first".utf8))
        try checkout.log.startNew().write(Data("second".utf8))
        let previous = checkout.log.url.deletingLastPathComponent().appendingPathComponent("nadir.previous.log")
        #expect(try String(contentsOf: previous, encoding: .utf8) == "first")
        #expect(checkout.log.lastLines() == "second")
    }
}
