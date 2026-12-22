import AppKit
import NadirCore

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private static let folderKey = "nadirFolder"

    private var stack: NadirStack?
    private var statusMenu: StatusMenu?
    private var window: DashboardWindow?
    private var quitApproved = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        if handOverToRunningCopy() { return }
        NSApp.mainMenu = MainMenu.make()
        statusMenu = StatusMenu(target: self)
        window = DashboardWindow(target: self)
        window?.currentDashboard = { [weak self] in self?.stack?.dashboard }
        window?.signInLink = { [weak self] in await self?.stack?.signInLink() }
        loadStack(askIfMissing: true)
        openDashboard(nil)
    }

    private func handOverToRunningCopy() -> Bool {
        guard let id = Bundle.main.bundleIdentifier else { return false }
        let other = NSRunningApplication.runningApplications(withBundleIdentifier: id)
            .first { $0.processIdentifier != ProcessInfo.processInfo.processIdentifier }
        guard let other else { return false }
        other.activate()
        quitApproved = true
        NSApp.terminate(nil)
        return true
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        openDashboard(nil)
        return false
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    // MARK: Nadir folder

    /// The Nadir inside the app, unless the app was built around a checkout.
    private let builtIn = Bundle.main.resourceURL.flatMap { NadirFolder(resources: $0) }

    private var savedFolder: URL? {
        let path = UserDefaults.standard.string(forKey: Self.folderKey)
            ?? Bundle.main.object(forInfoDictionaryKey: "NadirDefaultFolder") as? String
        return path.map { URL(fileURLWithPath: $0) }
    }

    private func loadStack(askIfMissing: Bool) {
        if let savedFolder, let folder = try? NadirFolder(savedFolder) {
            use(folder)
        } else if let builtIn {
            use(builtIn)
        } else if askIfMissing {
            chooseFolder(nil)
        }
        refresh()
    }

    private func use(_ folder: NadirFolder) {
        let stack = NadirStack(folder: folder)
        stack.onChange = { [weak self] _ in self?.refresh() }
        self.stack = stack
        Task { await stack.start() }
    }

    @objc func chooseFolder(_ sender: Any?) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "Choose the Nadir-MLX folder, the one that contains manage.py."
        panel.prompt = "Use This Folder"
        panel.directoryURL = savedFolder
        NSApp.activate(ignoringOtherApps: true)
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let folder = try NadirFolder(url)
            guard folder != stack?.folder else { return }
            UserDefaults.standard.set(url.path, forKey: Self.folderKey)
            switchTo(folder)
        } catch {
            show("This folder cannot be used", error.localizedDescription)
        }
    }

    @objc func useBuiltIn(_ sender: Any?) {
        guard let builtIn, builtIn != stack?.folder else { return }
        UserDefaults.standard.removeObject(forKey: Self.folderKey)
        switchTo(builtIn)
    }

    private func switchTo(_ folder: NadirFolder) {
        guard let stack else { return use(folder) }
        Task {
            do {
                try await stack.stop()
                use(folder)
                refresh()
            } catch {
                show("The current Nadir-MLX could not be stopped", error.localizedDescription)
            }
        }
    }

    // MARK: Actions

    private func refresh() {
        let canGoBack = builtIn != nil && stack?.folder != builtIn
        statusMenu?.update(stack?.state, offersBuiltIn: canGoBack)
        window?.update(stack?.state, dashboard: stack?.dashboard)
    }

    @objc func openDashboard(_ sender: Any?) {
        window?.show()
    }

    @objc func openInBrowser(_ sender: Any?) {
        guard let stack else { return }
        Task { NSWorkspace.shared.open(await stack.signInLink() ?? stack.dashboard) }
    }

    @objc func startNadir(_ sender: Any?) {
        guard let stack else { return chooseFolder(sender) }
        Task { await stack.start() }
    }

    @objc func showLogs(_ sender: Any?) {
        let log = (stack?.log ?? .standard).url
        if FileManager.default.fileExists(atPath: log.path) {
            NSWorkspace.shared.open(log)
        } else {
            show("No log yet", "The log starts when this app starts Nadir-MLX. It is saved in \(log.path).")
        }
    }

    private func show(_ title: String, _ text: String) {
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = text
        alert.runModal()
    }

    private func confirm(_ title: String, _ text: String, action: String) -> Bool {
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = text
        alert.addButton(withTitle: action)
        alert.addButton(withTitle: "Cancel")
        return alert.runModal() == .alertFirstButtonReturn
    }

    // MARK: Quit

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard !quitApproved, let stack else { return .terminateNow }
        if isSessionEnding {
            Task {
                try? await stack.stop()
                NSApp.reply(toApplicationShouldTerminate: true)
            }
            return .terminateLater
        }
        if stack.state != .stopping {
            Task { await stopThenQuit(stack) }
        }
        return .terminateCancel
    }

    private func stopThenQuit(_ stack: NadirStack) async {
        if await Activity.modelSeemsBusy(),
           !confirm(
               "A model seems to be answering",
               "Quitting Nadir-MLX stops every model server and interrupts the current requests.",
               action: "Quit Nadir-MLX"
           ) {
            return
        }
        do {
            try await stack.stop()
        } catch {
            let leave = confirm(
                "Nadir-MLX could not be stopped completely",
                error.localizedDescription,
                action: "Quit Anyway"
            )
            if !leave { return }
        }
        quitApproved = true
        NSApp.terminate(nil)
    }

    /// Log out, restart or shut down: no question, and macOS waits for the stop.
    private var isSessionEnding: Bool {
        let why = AEKeyword(0x7768_793F)  // 'why?'
        guard let reason = NSAppleEventManager.shared().currentAppleEvent?
            .attributeDescriptor(forKeyword: why)?.typeCodeValue else { return false }
        return [kAELogOut, kAEReallyLogOut, kAEShowRestartDialog, kAEShowShutdownDialog, kAERestart, kAEShutDown]
            .contains { AEEventID($0) == reason }
    }
}
