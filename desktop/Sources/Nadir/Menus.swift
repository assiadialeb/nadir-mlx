import AppKit
import NadirCore

extension NadirStack.State {
    var title: String {
        switch self {
        case .stopped: return "Nadir-MLX is stopped"
        case .starting: return "Nadir-MLX is starting…"
        case .running: return "Ready for your apps"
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

/// Menus shown while the window is open; they also give copy, paste and quit shortcuts.
@MainActor
enum MainMenu {
    /// Also in orchestrator/templatetags/models_folder.py, for the pages.
    static let documentation = "https://assiadialeb.github.io/nadir-mlx/"

    static func make(offersUpdates: Bool = false) -> NSMenu {
        let main = NSMenu()
        add(to: main, "Nadir-MLX", [
            NSMenuItem(
                title: "About Nadir-MLX",
                action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)),
                keyEquivalent: ""
            ),
        ] + (offersUpdates ? updates : []) + [
            .separator(),
            NSMenuItem(title: "Settings…", action: #selector(AppDelegate.openSettings), keyEquivalent: ","),
            NSMenuItem(title: "Open at Login", action: #selector(AppDelegate.toggleOpenAtLogin), keyEquivalent: ""),
            .separator(),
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
        let sidebar = NSMenuItem(title: "Show or Hide Sidebar", action: #selector(DashboardWindow.toggleSidebar), keyEquivalent: "s")
        sidebar.keyEquivalentModifierMask = [.control, .command]
        add(to: main, "View", [
            NSMenuItem(title: "Reload", action: #selector(DashboardWindow.reloadPage), keyEquivalent: "r"),
            NSMenuItem(title: "Back", action: #selector(DashboardWindow.goBack), keyEquivalent: "["),
            NSMenuItem(title: "Forward", action: #selector(DashboardWindow.goForward), keyEquivalent: "]"),
            .separator(),
            sidebar,
        ])
        add(to: main, "Window", [
            NSMenuItem(title: "Close", action: #selector(NSWindow.performClose), keyEquivalent: "w"),
            NSMenuItem(title: "Minimize", action: #selector(NSWindow.performMiniaturize), keyEquivalent: "m"),
        ])
        add(to: main, "Help", [
            NSMenuItem(title: "Nadir-MLX Documentation", action: #selector(AppDelegate.openDocumentation), keyEquivalent: "?"),
        ])
        return main
    }

    private static var updates: [NSMenuItem] {
        [
            NSMenuItem(title: "Check for Updates…", action: #selector(AppDelegate.checkForUpdates), keyEquivalent: ""),
            NSMenuItem(
                title: "Check for Updates Automatically",
                action: #selector(AppDelegate.toggleUpdateChecks),
                keyEquivalent: ""
            ),
        ]
    }

    private static func add(to main: NSMenu, _ title: String, _ items: [NSMenuItem]) {
        let menu = NSMenu(title: title)
        menu.items = items
        let entry = NSMenuItem(title: title, action: nil, keyEquivalent: "")
        entry.submenu = menu
        main.addItem(entry)
    }
}
