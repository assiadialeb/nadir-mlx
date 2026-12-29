import AppKit
import NadirCore
import ServiceManagement

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private var stack: NadirStack?
    /// Why there is no Nadir to run.
    private var problem: String?
    private var statusMenu: StatusMenu?
    private var window: DashboardWindow?
    private var updater: AppUpdater?
    private var quitApproved = false
    private let loginItem = LoginItem()

    func applicationDidFinishLaunching(_ notification: Notification) {
        if handOverToRunningCopy() { return }
        let isLogin = LoginItem.opened(by: NSAppleEventManager.shared().currentAppleEvent)
        // Only the option decides, not the windows that macOS opens again after a restart.
        NSApp.disableRelaunchOnLogin()
        updater = AppUpdater(asksPermission: !isLogin)
        NSApp.mainMenu = MainMenu.make(offersUpdates: updater != nil)
        statusMenu = StatusMenu(target: self)
        if let updater {
            statusMenu?.showUpdates(waiting: updater.waiting)
            updater.onChange = { [weak self] in self?.statusMenu?.showUpdates(waiting: $0) }
        }
        statusMenu?.content = { [weak self] in await self?.stack?.menu() }
        statusMenu?.loginState = { [weak self] in self?.loginItem.state ?? .off }
        statusMenu?.onSwitch = { [weak self] model, isOn in self?.turn(model, on: isOn) }
        window = DashboardWindow(target: self)
        window?.currentDashboard = { [weak self] in self?.stack?.dashboard }
        window?.signInLink = { [weak self] in await self?.stack?.signInLink() }
        loadStack()
        // At login, only the icon: no window.
        if !isLogin { openDashboard(nil) }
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

    // MARK: Nadir to run

    /// The Nadir inside the app, or the checkout the app was built around.
    private func findNadir() throws -> NadirFolder? {
        if let builtIn = Bundle.main.resourceURL.flatMap({ NadirFolder(resources: $0) }) { return builtIn }
        let checkout = Bundle.main.object(forInfoDictionaryKey: "NadirDefaultFolder") as? String
        return try checkout.map { try NadirFolder(URL(fileURLWithPath: $0)) }
    }

    private func loadStack() {
        do {
            if let folder = try findNadir() {
                use(folder)
            } else {
                problem = "Nadir-MLX is missing from this app. Install the app again."
            }
        } catch {
            problem = error.localizedDescription
        }
        refresh()
    }

    private func use(_ folder: NadirFolder) {
        let stack = NadirStack(folder: folder)
        stack.onChange = { [weak self] _ in self?.refresh() }
        self.stack = stack
        Task { await stack.start() }
    }

    // MARK: Actions

    private func refresh() {
        statusMenu?.update(stack?.state)
        window?.update(stack?.state, dashboard: stack?.dashboard, problem: problem)
    }

    @objc func openDashboard(_ sender: Any?) {
        window?.show()
    }

    @objc func openModels(_ sender: Any?) {
        window?.show(page: "servers/")
    }

    @objc func openSettings(_ sender: Any?) {
        window?.show(page: "settings/")
    }

    @objc func openAbout() {
        AboutPanel.show()
    }

    @objc func openDocumentation(_ sender: Any?) {
        if let url = URL(string: MainMenu.documentation) { NSWorkspace.shared.open(url) }
    }

    @objc func checkForUpdates(_ sender: Any?) {
        updater?.check()
    }

    @objc func toggleUpdateChecks(_ sender: Any?) {
        guard let updater else { return }
        updater.checksAutomatically.toggle()
    }

    @objc func toggleOpenAtLogin(_ sender: Any?) {
        let before = loginItem.state
        guard before != .needsApproval else { return SMAppService.openSystemSettingsLoginItems() }
        do {
            try loginItem.turn(on: before == .off)
        } catch {
            return show("Open at Login could not be changed", error.localizedDescription)
        }
        if loginItem.state == .needsApproval, confirm(
            "macOS needs your permission",
            "Allow Nadir-MLX in System Settings > General > Login Items.",
            action: "Open System Settings"
        ) {
            SMAppService.openSystemSettingsLoginItems()
        }
    }

    @objc func copyAddress(_ sender: NSMenuItem) {
        guard let address = sender.representedObject as? String else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(address, forType: .string)
    }

    /// Turning a model on keeps the menu open; turning it off asks first, like the Models page.
    private func turn(_ model: MenuContent.Model, on isOn: Bool) {
        if !isOn { statusMenu?.menu.cancelTracking() }
        Task {
            guard isOn || confirm("Turn off \(model.name)?", model.offNote, action: "Turn Off") else { return }
            do {
                try await stack?.turn(model, on: isOn)
                window?.modelsChanged()
            } catch {
                statusMenu?.menu.cancelTracking()
                show("\(model.name) could not be turned \(isOn ? "on" : "off")", error.localizedDescription)
            }
        }
    }

    @objc func startNadir(_ sender: Any?) {
        Task { await stack?.start() }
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

extension AppDelegate: NSMenuItemValidation {
    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        switch item.action {
        case #selector(openSettings):
            return stack?.state == .running
        case #selector(checkForUpdates):
            return updater?.canCheck ?? false
        case #selector(toggleUpdateChecks):
            item.state = updater?.checksAutomatically == true ? .on : .off
            return updater != nil
        case #selector(toggleOpenAtLogin):
            loginItem.state.show(in: item)
            return true
        default:
            return true
        }
    }
}
