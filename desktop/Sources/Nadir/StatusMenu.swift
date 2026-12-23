import AppKit
import NadirCore

/// The icon in the menu bar, with the state of Nadir-MLX and a switch for each model.
@MainActor
final class StatusMenu: NSObject, NSMenuDelegate {
    /// More would push the other entries off a small screen.
    static let modelLimit = 10

    let menu = NSMenu()
    /// Asked when the menu opens, then every two seconds until it closes.
    var content: (() async -> MenuContent?)?
    var onSwitch: ((MenuContent.Model, Bool) -> Void)?

    /// Read when the menu opens: it can change in System Settings.
    var loginState: (() -> LoginItem.State)?

    private let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
    private let status = MenuRow(hasSwitch: false)
    private let more: NSMenuItem
    private let copyAddress: NSMenuItem
    private let settings: NSMenuItem
    private let login: NSMenuItem
    private let start: NSMenuItem
    private let icon: NSImage?
    private let builtIn: NSMenuItem
    private let updates: NSMenuItem
    private let modelsEnd = NSMenuItem.separator()
    /// Made once and hidden when not used: macOS misplaces the entries added to an open menu.
    private let rows = (0..<StatusMenu.modelLimit).map { _ in MenuRow(hasSwitch: true) }
    private var state: NadirStack.State?
    private var refresh: Task<Void, Never>?

    init(target: AppDelegate) {
        func entry(_ title: String, _ action: Selector, key: String = "") -> NSMenuItem {
            let entry = NSMenuItem(title: title, action: action, keyEquivalent: key)
            entry.target = target
            return entry
        }
        more = entry("Show All Models", #selector(AppDelegate.openModels))
        copyAddress = entry("Copy Address for Apps", #selector(AppDelegate.copyAddress))
        settings = entry("Settings…", #selector(AppDelegate.openSettings), key: ",")
        login = entry("Open at Login", #selector(AppDelegate.toggleOpenAtLogin))
        start = entry("Start Nadir-MLX", #selector(AppDelegate.startNadir))
        builtIn = entry("Use Built-in Nadir-MLX", #selector(AppDelegate.useBuiltIn))
        updates = entry("Check for Updates…", #selector(AppDelegate.checkForUpdates))
        updates.isHidden = true
        icon = Bundle.main.image(forResource: "MenuIcon")
            ?? NSImage(systemSymbolName: "tree", accessibilityDescription: nil)
        icon?.size = NSSize(width: 18, height: 18)
        icon?.isTemplate = true
        super.init()
        let header = NSMenuItem()
        header.view = status
        menu.autoenablesItems = false
        menu.delegate = self
        menu.items = [header, start, .separator()] + rows.map { row in
            let item = NSMenuItem()
            item.view = row
            return item
        } + [
            more,
            modelsEnd,
            entry("Open Nadir-MLX", #selector(AppDelegate.openDashboard), key: "o"),
            copyAddress,
            settings,
            login,
            entry("Show Logs", #selector(AppDelegate.showLogs)),
            .separator(),
            entry("Choose Nadir-MLX Folder…", #selector(AppDelegate.chooseFolder)),
            builtIn,
            .separator(),
            updates,
            NSMenuItem(title: "Quit Nadir-MLX", action: #selector(NSApplication.terminate), keyEquivalent: "q"),
        ]
        item.menu = menu
        update(nil)
    }

    func update(_ state: NadirStack.State?, offersBuiltIn: Bool = false) {
        self.state = state
        let title = state?.title ?? "No Nadir-MLX folder chosen"
        builtIn.isHidden = !offersBuiltIn
        item.button?.toolTip = "Nadir-MLX: \(title)"
        item.button?.setAccessibilityLabel("Nadir-MLX: \(title)")
        item.button?.image = state.isFailed
            ? NSImage(systemSymbolName: "exclamationmark.triangle", accessibilityDescription: nil) : icon
        item.button?.appearsDisabled = state != .running && !state.isFailed
        settings.isEnabled = state == .running
        start.isHidden = !(state?.canStart ?? true)
        status.show(title: title, detail: nil, dot: state.dotColor)
        if state != .running { show(nil) }
    }

    /// Shown once the app knows that it can be updated. `waiting` is a version found, not installed yet.
    func showUpdates(waiting: String?) {
        updates.isHidden = false
        updates.title = waiting.map { "Update to \($0)…" } ?? "Check for Updates…"
    }

    /// Nil hides the models: Nadir-MLX does not run, or was not started by this app.
    func show(_ content: MenuContent?) {
        if state == .running {
            status.show(title: NadirStack.State.running.title, detail: content?.memoryText, dot: state.dotColor)
        }
        copyAddress.isEnabled = content != nil
        copyAddress.representedObject = content?.address
        let all = content?.models ?? []
        for (index, row) in rows.enumerated() {
            row.enclosingMenuItem?.isHidden = index >= all.count
            guard index < all.count else { continue }
            let model = all[index]
            row.show(title: model.name, detail: model.detail, isOn: model.isOn)
            row.onSwitch = { [weak self] isOn in self?.onSwitch?(model, isOn) }
        }
        more.isHidden = all.count <= rows.count
        modelsEnd.isHidden = all.isEmpty
    }

    func menuWillOpen(_ menu: NSMenu) {
        loginState?().show(in: login)
        refresh?.cancel()
        refresh = Task { [weak self] in
            while !Task.isCancelled {
                let content = await self?.content?()
                if Task.isCancelled { return }
                self?.show(content)
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    func menuDidClose(_ menu: NSMenu) {
        refresh?.cancel()
    }
}

private extension NadirStack.State? {
    var isFailed: Bool {
        if case .failed = self { return true }
        return false
    }

    var dotColor: NSColor {
        switch self {
        case .running: return .systemGreen
        case .starting, .stopping: return .systemOrange
        case .failed: return .systemRed
        case .stopped, nil: return .systemGray
        }
    }
}

/// Two lines of text, with a dot before them or a switch after them.
@MainActor
final class MenuRow: NSView {
    var onSwitch: ((Bool) -> Void)?
    let title = NSTextField(labelWithString: "")
    let detail = NSTextField(labelWithString: "")
    let toggle = MenuSwitch()
    private let dot = NSImageView()

    init(hasSwitch: Bool) {
        super.init(frame: NSRect(x: 0, y: 0, width: 290, height: 40))
        autoresizingMask = .width
        title.font = hasSwitch ? .menuFont(ofSize: 0) : .boldSystemFont(ofSize: NSFont.systemFontSize)
        title.lineBreakMode = .byTruncatingMiddle
        detail.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        detail.textColor = .secondaryLabelColor
        for label in [title, detail] { label.setContentCompressionResistancePriority(.defaultLow, for: .horizontal) }
        toggle.target = self
        toggle.action = #selector(switched)
        dot.image = NSImage(systemSymbolName: "circle.fill", accessibilityDescription: nil)
        dot.symbolConfiguration = .init(pointSize: 8, weight: .regular)

        let text = NSStackView(views: [title, detail])
        text.orientation = .vertical
        text.alignment = .leading
        text.spacing = 1
        let line = NSStackView(views: hasSwitch ? [text, toggle] : [dot, text])
        line.spacing = 8
        line.distribution = .fill
        line.translatesAutoresizingMaskIntoConstraints = false
        addSubview(line)
        NSLayoutConstraint.activate([
            line.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 16),
            line.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -16),
            line.centerYAnchor.constraint(equalTo: centerYAnchor),
            toggle.widthAnchor.constraint(equalToConstant: toggle.intrinsicContentSize.width),
        ])
        if hasSwitch { text.setHuggingPriority(.defaultLow, for: .horizontal) }
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("not used") }

    func show(title: String, detail: String?, dot color: NSColor? = nil, isOn: Bool = false) {
        self.title.stringValue = title
        self.title.toolTip = title
        self.detail.stringValue = detail ?? ""
        self.detail.isHidden = detail == nil
        dot.contentTintColor = color
        toggle.state = isOn ? .on : .off
        toggle.setAccessibilityLabel("Run \(title)")
    }

    @objc private func switched() { onSwitch?(toggle.state == .on) }
}

/// NSSwitch turns grey in a menu, because the app is not in front: on and off look the same.
@MainActor
final class MenuSwitch: NSButton {
    init() {
        super.init(frame: .zero)
        setButtonType(.pushOnPushOff)
        title = ""
        isBordered = false
        setAccessibilitySubrole(.switch)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("not used") }

    override var intrinsicContentSize: NSSize { NSSize(width: 32, height: 18) }

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        let track = bounds
        (state == .on ? NSColor.controlAccentColor : .tertiaryLabelColor).setFill()
        NSBezierPath(roundedRect: track, xRadius: track.height / 2, yRadius: track.height / 2).fill()
        let size = track.height - 4
        let left = state == .on ? track.maxX - size - 2 : track.minX + 2
        NSColor.white.setFill()
        NSBezierPath(ovalIn: NSRect(x: left, y: track.minY + 2, width: size, height: size)).fill()
    }
}
