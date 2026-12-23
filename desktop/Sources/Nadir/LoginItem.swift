import AppKit
import ServiceManagement

/// What macOS offers to open an app at login. Replaced in the tests.
protocol LoginService {
    var status: SMAppService.Status { get }
    func register() throws
    func unregister() throws
}

extension SMAppService: LoginService {}

/// Opens Nadir-MLX when the user's session opens. macOS keeps the choice, and the user can also
/// change it in System Settings: the state is read each time, never saved.
@MainActor
struct LoginItem {
    enum State {
        case off, on
        /// Refused in System Settings: only the user can allow it again, there.
        case needsApproval
    }

    var service: LoginService = SMAppService.mainApp

    var state: State {
        switch service.status {
        case .enabled: return .on
        case .requiresApproval: return .needsApproval
        default: return .off
        }
    }

    func turn(on: Bool) throws {
        do {
            if on { try service.register() } else { try service.unregister() }
        } catch where on && state == .needsApproval {
            // The state says it, with a way to solve it.
        }
    }

    /// True when macOS opened the app at login, and not the user.
    static func opened(by event: NSAppleEventDescriptor?) -> Bool {
        event?.eventID == AEEventID(kAEOpenApplication)
            && event?.paramDescriptor(forKeyword: AEKeyword(keyAEPropData))?.enumCodeValue
                == OSType(keyAELaunchedAsLogInItem)
    }
}

extension LoginItem.State {
    func show(in item: NSMenuItem) {
        item.title = self == .needsApproval ? "Allow Opening at Login…" : "Open at Login"
        item.state = self == .on ? .on : .off
    }
}
