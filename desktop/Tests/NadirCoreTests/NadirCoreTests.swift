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
            def do_GET(self):
                if self.path != "/app/menu/": return self.answer(200, b"Nadir MLX")
                self.answer(200 if self.headers["Authorization"] else 403, b"{\\"address\\": \\"a\\", \\"memory\\": {\\"used_gb\\": 0, \\"total_gb\\": null}, \\"models\\": [{\\"id\\": 7, \\"name\\": \\"m\\", \\"detail\\": \\"d\\", \\"is_on\\": true, \\"off_note\\": \\"n\\"}]}")
            def do_POST(self):
                if self.path == "/app/menu/7/":
                    on = self.rfile.read(int(self.headers["Content-Length"])) == b"on=1"
                    return self.answer(200 if on else 409, b"{\\"error\\": \\"Busy.\\"}")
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

    @Test func homebrewIsAddedToThePath() throws {
        let path = try NadirFolder(FakeCheckout().root).childEnvironment(from: ["PATH": "/usr/bin"])["PATH"]
        #expect(path == "/usr/bin:/opt/homebrew/bin:/usr/local/bin")
    }
}

/// The resources of an app that contains Nadir, with a shell script in place of Python.
private struct FakeApp {
    let resources: URL
    let data: URL

    init(python script: String = "exit 0") throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("nadir-app-\(UUID().uuidString)")
        resources = root.appendingPathComponent("Resources")
        data = root.appendingPathComponent("support/Nadir")
        let files = FileManager.default
        for folder in ["nadir", "python/bin"] {
            try files.createDirectory(at: resources.appendingPathComponent(folder), withIntermediateDirectories: true)
        }
        try Data().write(to: resources.appendingPathComponent("nadir/manage.py"))
        let python = resources.appendingPathComponent("python/bin/python3")
        try Data("#!/bin/sh\n\(script)\n".utf8).write(to: python)
        try files.setAttributes([.posixPermissions: 0o755], ofItemAtPath: python.path)
    }
}

@Suite struct BuiltInTests {
    @Test func anAppAroundACheckoutHasNoBuiltInNadir() {
        #expect(NadirFolder(resources: FileManager.default.temporaryDirectory) == nil)
    }

    @Test func dataStaysOutsideTheApp() throws {
        let app = try FakeApp()
        let folder = try #require(NadirFolder(resources: app.resources, data: app.data))
        #expect(folder.isBuiltIn)
        let child = folder.childEnvironment(from: ["PYTHONPATH": "/elsewhere", "PYTHONHOME": "/elsewhere"])
        #expect(child["NADIR_HOME"] == app.data.path)
        #expect(child["PYTHONPYCACHEPREFIX"]?.hasSuffix("/Library/Caches/Nadir/python") == true)
        #expect(child["PYTHONPATH"] == nil && child["PYTHONHOME"] == nil)

        try FileManager.default.createDirectory(
            at: app.data.appendingPathComponent("data"), withIntermediateDirectories: true)
        try Data(#"{"values": {"DJANGO_HTTP_PORT": "8200"}}"#.utf8)
            .write(to: app.data.appendingPathComponent("data/settings.json"))
        #expect(folder.dashboardURL(environment: [:]).port == 8200)
    }

    @Test func aRecentMacUsesTheFasterMLX() throws {
        let app = try FakeApp()
        let faster = app.resources.appendingPathComponent("python/mlx-macos26")
        try FileManager.default.createDirectory(at: faster, withIntermediateDirectories: true)
        let folder = try #require(NadirFolder(resources: app.resources, data: app.data))
        let path = folder.childEnvironment(from: ["PYTHONPATH": "/elsewhere"])["PYTHONPATH"]
        if #available(macOS 26, *) {
            #expect(path == faster.path)
        } else {
            #expect(path == nil)
        }
    }

    @Test func aCheckoutKeepsItsOwnData() throws {
        let folder = try NadirFolder(FakeCheckout().root)
        #expect(!folder.isBuiltIn)
        #expect(folder.childEnvironment(from: [:])["NADIR_HOME"] == nil)
    }

    @Test @MainActor func startsWithAPrivateDataFolder() async throws {
        let app = try FakeApp(python: "cd \"$NADIR_HOME\"\n" + FakeCheckout.working())
        let stack = NadirStack(
            folder: try #require(NadirFolder(resources: app.resources, data: app.data)),
            log: LogFile(folder: app.data.appendingPathComponent("logs")),
            secretFile: SecretFile(folder: app.data),
            environment: ["DJANGO_HTTP_PORT": "\(Int.random(in: 20000...29999))", "PATH": "/usr/bin:/bin"],
            readyTimeout: 15
        )
        await stack.start()
        #expect(stack.state == .running)
        let mode = try FileManager.default.attributesOfItem(atPath: app.data.path)[.posixPermissions] as? Int
        #expect(mode == 0o700)
        try await stack.stop()
        #expect(try FileManager.default.contentsOfDirectory(atPath: app.resources.path + "/nadir") == ["manage.py"])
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

    @Test func theMenuShowsAndSwitchesTheModels() async throws {
        let stack = try FakeCheckout(python: FakeCheckout.withoutAccount).stack()
        #expect(await stack.menu() == nil)
        await stack.start()
        let content = try #require(await stack.menu())
        let model = try #require(content.models.first)
        #expect(model.id == 7 && model.isOn && content.memoryText == nil)
        try await stack.turn(model, on: true)
        let refused = await #expect(throws: NadirStack.SwitchError.self) { try await stack.turn(model, on: false) }
        #expect(refused?.errorDescription == "Busy.")
        try await stack.stop()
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
        // On a slow Mac, the program can take the port after that.
        for _ in 0..<150 where await Dashboard.probe(other.dashboard) != .otherProgram {
            try await Task.sleep(for: .milliseconds(100))
        }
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

    /// Nadir shortens the log while it writes: the next line must follow the text that is left.
    @Test func logCanBeShortenedWhileInUse() throws {
        let log = try FakeCheckout().log
        let output = try log.startNew()
        try output.write(contentsOf: Data("old line\nrecent line\n".utf8))
        let other = try FileHandle(forUpdating: log.url)
        try other.truncate(atOffset: 9)
        try output.write(contentsOf: Data("new line\n".utf8))
        #expect(try String(contentsOf: log.url, encoding: .utf8) == "old line\nnew line\n")
        let mode = try FileManager.default.attributesOfItem(atPath: log.url.path)[.posixPermissions] as? Int
        #expect(mode == 0o600)
    }

    @Test @MainActor func nadirKnowsWhereTheLogOfTheAppIs() async throws {
        let checkout = try FakeCheckout(python: "echo \"$NADIR_APP_LOG\" > log-path\n" + FakeCheckout.working())
        let stack = try checkout.stack()
        await stack.start()
        let path = try String(contentsOf: checkout.root.appendingPathComponent("log-path"), encoding: .utf8)
        #expect(path.trimmingCharacters(in: .newlines) == checkout.log.url.path)
        try await stack.stop()
    }
}
