import AppKit
import Sparkle

/// Looks for a newer Nadir-MLX on GitHub and installs it when the user asks.
/// Sparkle shows the windows, checks the signature of the file and replaces the app.
@MainActor
final class AppUpdater: NSObject {
    /// Set by build.sh for the standalone app. Without them the app has no updates.
    static let requiredKeys = ["SUFeedURL", "SUPublicEDKey"]

    static func isAvailable(in info: [String: Any]) -> Bool {
        requiredKeys.allSatisfy { !(info[$0] as? String ?? "").isEmpty }
    }

    /// The version that waits for the user, or nil.
    var onChange: ((String?) -> Void)?
    private(set) var waiting: String? {
        didSet { if waiting != oldValue { onChange?(waiting) } }
    }
    private var sparkle: SPUStandardUpdaterController?
    private let asksPermission: Bool

    /// Nil for an app that cannot be updated, such as the one around a Nadir folder.
    /// `asksPermission` is false when nobody is there to answer: Sparkle asks at the next launch.
    init?(bundle: Bundle = .main, asksPermission: Bool = true) {
        guard Self.isAvailable(in: bundle.infoDictionary ?? [:]) else { return nil }
        self.asksPermission = asksPermission
        super.init()
        sparkle = SPUStandardUpdaterController(
            startingUpdater: true, updaterDelegate: self, userDriverDelegate: self)
    }

    var canCheck: Bool { sparkle?.updater.canCheckForUpdates ?? false }

    /// Sparkle keeps this choice. It asks the user once, at the second launch.
    var checksAutomatically: Bool {
        get { sparkle?.updater.automaticallyChecksForUpdates ?? false }
        set { sparkle?.updater.automaticallyChecksForUpdates = newValue }
    }

    func check() {
        NSApp.activate(ignoringOtherApps: true)
        sparkle?.checkForUpdates(nil)
    }
}

extension AppUpdater: SPUUpdaterDelegate {
    func updaterShouldPromptForPermissionToCheck(forUpdates updater: SPUUpdater) -> Bool { asksPermission }
}

/// An update found while the user does something else waits in the menus: no window over their work.
extension AppUpdater: @preconcurrency SPUStandardUserDriverDelegate {
    var supportsGentleScheduledUpdateReminders: Bool { true }

    func standardUserDriverShouldHandleShowingScheduledUpdate(
        _ update: SUAppcastItem, andInImmediateFocus immediateFocus: Bool
    ) -> Bool {
        immediateFocus || NSApp.isActive
    }

    func standardUserDriverWillHandleShowingUpdate(
        _ handleShowingUpdate: Bool, forUpdate update: SUAppcastItem, state: SPUUserUpdateState
    ) {
        waiting = handleShowingUpdate ? nil : update.displayVersionString
    }

    func standardUserDriverWillFinishUpdateSession() {
        waiting = nil
    }
}
