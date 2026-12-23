import AppKit
import NadirCore
import WebKit

/// The dashboard, or a short message while Nadir is not ready.
@MainActor
final class DashboardWindow: NSWindowController, NSWindowDelegate {
    private let web: WKWebView
    private let message = NSTextField(wrappingLabelWithString: "")
    private let spinner = NSProgressIndicator()
    private let start: NSButton
    private let logs: NSButton
    private let panel = NSStackView()
    private var dashboard: URL?
    var currentDashboard: (() -> URL?)?
    var signInLink: (() async -> URL?)?
    private var lastSignIn = Date.distantPast
    private var isLoaded = false
    /// False until the first page is there: another request would cancel the sign-in.
    private var isSignedIn = false
    private var nextPage: String?

    init(target: AppDelegate) {
        web = WKWebView(frame: .zero, configuration: WKWebViewConfiguration())
        start = NSButton(title: "Start Nadir-MLX", target: target, action: #selector(AppDelegate.startNadir))
        logs = NSButton(title: "Show Logs", target: target, action: #selector(AppDelegate.showLogs))
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1280, height: 860),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: true
        )
        window.title = "Nadir-MLX"
        window.minSize = NSSize(width: 720, height: 480)
        window.isReleasedWhenClosed = false
        window.center()
        window.setFrameAutosaveName("Dashboard")
        super.init(window: window)
        window.delegate = self
        web.navigationDelegate = self
        web.uiDelegate = self
        web.allowsBackForwardNavigationGestures = true
        web.configuration.userContentController.addScriptMessageHandler(
            FolderPicker { [weak self] in self?.isDashboard($0) ?? false },
            contentWorld: .page,
            name: "chooseFolder"
        )
        web.configuration.userContentController.add(
            ThemeFollower { [weak self] page, theme in
                guard let self, self.isDashboard(page) else { return }
                self.apply(theme)
            },
            name: "theme"
        )
        apply(Self.savedTheme)
        layOut(in: window)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("not used") }

    private func layOut(in window: NSWindow) {
        message.alignment = .center
        message.isSelectable = true
        spinner.style = .spinning
        spinner.controlSize = .small
        spinner.isDisplayedWhenStopped = false
        panel.orientation = .vertical
        panel.spacing = 14
        panel.setViews([spinner, message, start, logs], in: .center)
        let content = NSView()
        for view in [web, panel] {
            view.translatesAutoresizingMaskIntoConstraints = false
            content.addSubview(view)
        }
        NSLayoutConstraint.activate([
            web.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            web.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            web.topAnchor.constraint(equalTo: content.topAnchor),
            web.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            panel.centerXAnchor.constraint(equalTo: content.centerXAnchor),
            panel.centerYAnchor.constraint(equalTo: content.centerYAnchor),
            message.widthAnchor.constraint(lessThanOrEqualToConstant: 560),
        ])
        window.contentView = content
    }

    /// Kept for the next launch: the window is drawn before the page can tell its theme.
    private static var savedTheme: WindowTheme {
        UserDefaults.standard.string(forKey: "Theme").flatMap(WindowTheme.init) ?? .system
    }

    private func apply(_ theme: WindowTheme) {
        UserDefaults.standard.set(theme.rawValue, forKey: "Theme")
        window?.appearance = theme.appearanceName.flatMap { NSAppearance(named: .init($0)) }
        // The color shown until the page is drawn.
        web.underPageBackgroundColor = .windowBackgroundColor
    }

    func show() {
        // A Dock icon and the menus only while the window is open.
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
    }

    func show(page: String) {
        show()
        nextPage = page
        if isSignedIn { openNextPage() }
    }

    /// A model was switched from the menu bar: the page need not wait for its next check.
    func modelsChanged() {
        web.evaluateJavaScript("dispatchEvent(new Event('nadir:changed'))")
    }

    private func openNextPage() {
        guard let page = nextPage, let dashboard else { return }
        nextPage = nil
        web.load(URLRequest(url: dashboard.appendingPathComponent(page)))
    }

    func windowWillClose(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
    }

    func update(_ state: NadirStack.State?, dashboard: URL?) {
        if dashboard != self.dashboard {
            self.dashboard = dashboard
            isLoaded = false
        }
        let isRunning = state == .running
        web.isHidden = !isRunning
        panel.isHidden = isRunning
        if isRunning {
            if !isLoaded { loadDashboard() }
            return
        }
        isLoaded = false
        isSignedIn = false
        nextPage = nil
        let isBusy = state == .starting || state == .stopping
        if isBusy { spinner.startAnimation(nil) } else { spinner.stopAnimation(nil) }
        start.isHidden = isBusy
        start.title = state == nil ? "Choose Nadir-MLX Folder…" : "Start Nadir-MLX"
        if case .failed(let reason) = state {
            message.stringValue = reason
            logs.isHidden = false
        } else {
            message.stringValue = state?.title ?? "Choose the Nadir-MLX folder to begin."
            logs.isHidden = true
        }
    }

    private func loadDashboard() {
        guard let dashboard else { return }
        isLoaded = true
        isSignedIn = false
        // An empty web view is white: the window shows through until a page is drawn.
        web.alphaValue = 0
        lastSignIn = Date()
        Task {
            let link = await signInLink?()
            web.load(URLRequest(url: link ?? dashboard))
        }
    }

    /// The session ended: sign in again, unless the sign-in page is the answer to a recent try.
    private func shouldSignInAgain(_ request: URLRequest) -> Bool {
        request.url?.path == "/login" && request.httpMethod == "GET" && lastSignIn.timeIntervalSinceNow < -10
    }

    @objc func reloadPage(_ sender: Any?) {
        if web.url == nil { loadDashboard() } else { web.reload() }
    }

    /// The button of the page does the work, so both always agree.
    @objc func toggleSidebar(_ sender: Any?) {
        web.evaluateJavaScript("document.querySelector('[data-side-toggle]')?.click()")
    }

    @objc func goBack(_ sender: Any?) { web.goBack() }
    @objc func goForward(_ sender: Any?) { web.goForward() }

    private func isDashboard(_ url: URL) -> Bool {
        if url.host == dashboard?.host && url.port == dashboard?.port { return true }
        // Nadir may just have restarted on another port.
        guard let current = currentDashboard?(), url.host == current.host, url.port == current.port else {
            return false
        }
        dashboard = current
        return true
    }
}

/// Lets the settings page open the macOS folder picker. It only returns a path.
private final class FolderPicker: NSObject, WKScriptMessageHandlerWithReply {
    private let isAllowed: @MainActor (URL) -> Bool

    init(isAllowed: @escaping @MainActor (URL) -> Bool) { self.isAllowed = isAllowed }

    func userContentController(
        _ controller: WKUserContentController,
        didReceive message: WKScriptMessage,
        replyHandler: @escaping @MainActor @Sendable (Any?, String?) -> Void
    ) {
        guard message.frameInfo.isMainFrame, let page = message.frameInfo.request.url, isAllowed(page) else {
            return replyHandler(nil, "Not allowed.")
        }
        let open = NSOpenPanel()
        open.canChooseDirectories = true
        open.canChooseFiles = false
        open.canCreateDirectories = true
        open.message = "Choose the folder where Nadir-MLX stores its models."
        open.prompt = "Use This Folder"
        replyHandler(open.runModal() == .OK ? open.url?.path : nil, nil)
    }
}

/// The page tells which theme was chosen; the window takes the same one.
private final class ThemeFollower: NSObject, WKScriptMessageHandler {
    private let follow: @MainActor (URL, WindowTheme) -> Void

    init(follow: @escaping @MainActor (URL, WindowTheme) -> Void) { self.follow = follow }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.frameInfo.isMainFrame, let page = message.frameInfo.request.url,
              let theme = (message.body as? String).flatMap(WindowTheme.init) else { return }
        follow(page, theme)
    }
}

// MARK: Links and downloads

extension DashboardWindow: WKNavigationDelegate, WKDownloadDelegate {
    func webView(
        _ webView: WKWebView,
        decidePolicyFor action: WKNavigationAction,
        decisionHandler: @escaping @MainActor @Sendable (WKNavigationActionPolicy) -> Void
    ) {
        if action.shouldPerformDownload { return decisionHandler(.download) }
        guard let url = action.request.url, ["http", "https"].contains(url.scheme ?? ""),
              action.targetFrame?.isMainFrame ?? true, !isDashboard(url) else {
            guard shouldSignInAgain(action.request) else { return decisionHandler(.allow) }
            decisionHandler(.cancel)
            return loadDashboard()
        }
        // Hugging Face, documentation…: other sites belong in the browser.
        NSWorkspace.shared.open(url)
        decisionHandler(.cancel)
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor response: WKNavigationResponse,
        decisionHandler: @escaping @MainActor @Sendable (WKNavigationResponsePolicy) -> Void
    ) {
        let header = (response.response as? HTTPURLResponse)?.value(forHTTPHeaderField: "Content-Disposition")
        let isAttachment = header?.lowercased().hasPrefix("attachment") ?? false
        decisionHandler(isAttachment || !response.canShowMIMEType ? .download : .allow)
    }

    func webView(_ webView: WKWebView, didCommit navigation: WKNavigation!) {
        webView.alphaValue = 1
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        isSignedIn = true
        openNextPage()
    }

    func webView(
        _ webView: WKWebView,
        didFailProvisionalNavigation navigation: WKNavigation!,
        withError error: any Error
    ) {
        webView.alphaValue = 1
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        webView.reload()
    }

    func download(
        _ download: WKDownload,
        decideDestinationUsing response: URLResponse,
        suggestedFilename: String,
        completionHandler: @escaping @MainActor @Sendable (URL?) -> Void
    ) {
        let save = NSSavePanel()
        save.nameFieldStringValue = suggestedFilename
        completionHandler(save.runModal() == .OK ? save.url : nil)
    }
}

// MARK: Dialogs asked by the page

extension DashboardWindow: WKUIDelegate {
    func webView(
        _ webView: WKWebView,
        createWebViewWith configuration: WKWebViewConfiguration,
        for action: WKNavigationAction,
        windowFeatures: WKWindowFeatures
    ) -> WKWebView? {
        // A link with target="_blank": the policy above already sent other sites away.
        if let url = action.request.url, isDashboard(url) { webView.load(action.request) }
        return nil
    }

    private func alert(_ text: String, cancel: Bool) -> NSAlert {
        let alert = NSAlert()
        alert.messageText = text
        alert.addButton(withTitle: "OK")
        if cancel { alert.addButton(withTitle: "Cancel") }
        return alert
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptAlertPanelWithMessage text: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping @MainActor @Sendable () -> Void
    ) {
        alert(text, cancel: false).runModal()
        completionHandler()
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptConfirmPanelWithMessage text: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping @MainActor @Sendable (Bool) -> Void
    ) {
        completionHandler(alert(text, cancel: true).runModal() == .alertFirstButtonReturn)
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptTextInputPanelWithPrompt text: String,
        defaultText: String?,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping @MainActor @Sendable (String?) -> Void
    ) {
        let alert = alert(text, cancel: true)
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 280, height: 24))
        field.stringValue = defaultText ?? ""
        alert.accessoryView = field
        completionHandler(alert.runModal() == .alertFirstButtonReturn ? field.stringValue : nil)
    }

    func webView(
        _ webView: WKWebView,
        runOpenPanelWith parameters: WKOpenPanelParameters,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping @MainActor @Sendable ([URL]?) -> Void
    ) {
        let open = NSOpenPanel()
        open.allowsMultipleSelection = parameters.allowsMultipleSelection
        open.canChooseDirectories = parameters.allowsDirectories
        completionHandler(open.runModal() == .OK ? open.urls : nil)
    }
}
