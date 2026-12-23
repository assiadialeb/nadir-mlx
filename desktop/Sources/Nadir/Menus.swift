import AppKit
import NadirCore

extension NadirStack.State {
    var title: String {
        switch self {
        case .stopped: return "Nadir-MLX is stopped"
        case .starting: return "Nadir-MLX is starting…"
        case .running: return "Nadir-MLX is running"
        case .stopping: return "Nadir-MLX is stopping…"
        case .failed: return "Nadir-MLX has a problem"
        }
    }

    var canStart: Bool {
        switch self {
        case .stopped, .failed: return true
        case .starting, .running, .stopping: return false
        }
    }
}

/// The icon in the menu bar.
@MainActor
final class StatusMenu {
    private let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
    private let status = NSMenuItem(title: "", action: nil, keyEquivalent: "")
    private let browser: NSMenuItem
    private let start: NSMenuItem
    private let builtIn: NSMenuItem

    init(target: AppDelegate) {
        func entry(_ title: String, _ action: Selector) -> NSMenuItem {
            let entry = NSMenuItem(title: title, action: action, keyEquivalent: "")
            entry.target = target
            return entry
        }
        browser = entry("Open in Browser", #selector(AppDelegate.openInBrowser))
        start = entry("Start Nadir-MLX", #selector(AppDelegate.startNadir))
        builtIn = entry("Use Built-in Nadir-MLX", #selector(AppDelegate.useBuiltIn))
        let menu = NSMenu()
        menu.autoenablesItems = false
        status.isEnabled = false
        menu.items = [
            status,
            .separator(),
            entry("Open Dashboard", #selector(AppDelegate.openDashboard)),
            browser,
            start,
            .separator(),
            entry("Show Logs", #selector(AppDelegate.showLogs)),
            entry("Choose Nadir-MLX Folder…", #selector(AppDelegate.chooseFolder)),
            builtIn,
            .separator(),
            NSMenuItem(title: "Quit Nadir-MLX", action: #selector(NSApplication.terminate), keyEquivalent: "q"),
        ]
        item.menu = menu
        let image = Bundle.main.image(forResource: "MenuIcon")
            ?? NSImage(systemSymbolName: "tree", accessibilityDescription: nil)
        image?.size = NSSize(width: 18, height: 18)
        image?.isTemplate = true
        item.button?.image = image
        item.button?.setAccessibilityLabel("Nadir-MLX")
        update(nil)
    }

    func update(_ state: NadirStack.State?, offersBuiltIn: Bool = false) {
        builtIn.isHidden = !offersBuiltIn
        status.title = state?.title ?? "No Nadir-MLX folder chosen"
        item.button?.toolTip = status.title
        item.button?.appearsDisabled = state != .running
        browser.isEnabled = state == .running
        start.isHidden = !(state?.canStart ?? true)
    }
}

/// Menus shown while the window is open; they also give copy, paste and quit shortcuts.
@MainActor
enum MainMenu {
    static func make() -> NSMenu {
        let main = NSMenu()
        add(to: main, "Nadir-MLX", [
            NSMenuItem(title: "Hide Nadir-MLX", action: #selector(NSApplication.hide), keyEquivalent: "h"),
            .separator(),
            NSMenuItem(title: "Quit Nadir-MLX", action: #selector(NSApplication.terminate), keyEquivalent: "q"),
        ])
        let redo = NSMenuItem(title: "Redo", action: Selector(("redo:")), keyEquivalent: "z")
        redo.keyEquivalentModifierMask = [.command, .shift]
        add(to: main, "Edit", [
            NSMenuItem(title: "Undo", action: Selector(("undo:")), keyEquivalent: "z"),
            redo,
            .separator(),
            NSMenuItem(title: "Cut", action: #selector(NSText.cut), keyEquivalent: "x"),
            NSMenuItem(title: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c"),
            NSMenuItem(title: "Paste", action: #selector(NSText.paste), keyEquivalent: "v"),
            NSMenuItem(title: "Select All", action: #selector(NSText.selectAll), keyEquivalent: "a"),
        ])
        add(to: main, "View", [
            NSMenuItem(title: "Reload", action: #selector(DashboardWindow.reloadPage), keyEquivalent: "r"),
            NSMenuItem(title: "Back", action: #selector(DashboardWindow.goBack), keyEquivalent: "["),
            NSMenuItem(title: "Forward", action: #selector(DashboardWindow.goForward), keyEquivalent: "]"),
        ])
        add(to: main, "Window", [
            NSMenuItem(title: "Close", action: #selector(NSWindow.performClose), keyEquivalent: "w"),
            NSMenuItem(title: "Minimize", action: #selector(NSWindow.performMiniaturize), keyEquivalent: "m"),
        ])
        return main
    }

    private static func add(to main: NSMenu, _ title: String, _ items: [NSMenuItem]) {
        let menu = NSMenu(title: title)
        menu.items = items
        let entry = NSMenuItem(title: title, action: nil, keyEquivalent: "")
        entry.submenu = menu
        main.addItem(entry)
    }
}
