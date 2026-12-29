import AppKit
import ServiceManagement
import Testing
import WebKit
@testable import NadirCore
@testable import Nadir

@MainActor
struct MenuTests {
    private func shortcuts() -> [String: Selector] {
        let items = MainMenu.make(offersUpdates: true).items.compactMap(\.submenu).flatMap(\.items)
        return Dictionary(uniqueKeysWithValues: items.compactMap { item in item.action.map { (item.title, $0) } })
    }

    /// `copy` duplicates the object and crashes a web page; `copy:` copies the selected text.
    @Test func editShortcutsActOnTheText() {
        let shortcuts = shortcuts()
        let expected = [
            "Undo": "undo:", "Redo": "redo:", "Cut": "cut:", "Copy": "copy:", "Paste": "paste:", "Select All": "selectAll:",
        ]
        for (title, action) in expected {
            #expect(shortcuts[title].map(NSStringFromSelector) == action)
        }
    }

    @Test func eachShortcutHasAReceiver() {
        let receivers: [AnyClass] = [
            NSApplication.self, DashboardWindow.self, NSWindow.self, WKWebView.self, AppDelegate.self,
        ]
        for (title, action) in shortcuts() where !["Undo", "Redo"].contains(title) {
            #expect(receivers.contains { $0.instancesRespond(to: action) }, "\(title)")
        }
    }

    @Test func anAppWithoutUpdatesDoesNotOfferThem() {
        let titles = MainMenu.make().items.compactMap(\.submenu).flatMap(\.items).map(\.title)
        #expect(!titles.contains { $0.contains("Update") })
        #expect(shortcuts()["Check for Updates…"] != nil)
    }

    @Test func helpAndViewOfferTheDocumentationAndTheSidebar() throws {
        #expect(shortcuts()["Nadir-MLX Documentation"] != nil)
        let view = try #require(MainMenu.make().items.compactMap(\.submenu).first { $0.title == "View" })
        let entry = try #require(view.items.last)
        #expect(entry.title == "Show or Hide Sidebar")
        #expect(entry.keyEquivalentModifierMask == [.control, .command])
    }

    /// MLX-264
    @Test func aboutNamesTheAuthorAndTheLicense() {
        #expect(shortcuts()["About Nadir-MLX"] == #selector(AppDelegate.openAbout))
        let credits = AboutPanel.credits
        var links: [String: String] = [:]
        credits.enumerateAttribute(.link, in: NSRange(location: 0, length: credits.length)) { link, range, _ in
            links[(credits.string as NSString).substring(with: range)] = link as? String
        }
        #expect(credits.string.contains("Aïssa Bélaïd"))
        #expect(links == [
            "LinkedIn": "https://www.linkedin.com/in/aissabelaid/",
            "GitHub": "https://github.com/assiadialeb",
            "License AGPL-3.0": "https://github.com/assiadialeb/nadir-mlx/blob/main/LICENSE",
        ])
    }

    @Test func copyFromAWebPageDoesNotCrash() throws {
        let copy = try #require(shortcuts()["Copy"])
        #expect(NSApplication.shared.sendAction(copy, to: WKWebView(), from: nil))
    }
}

@MainActor
struct StatusMenuTests {
    private let target = AppDelegate()

    private func content(_ count: Int, isOn: Bool = true) throws -> MenuContent {
        let models = (0..<count).map {
            #"{"id": \#($0), "name": "Model \#($0)", "detail": "Text, running", "is_on": \#(isOn), "off_note": "Note"}"#
        }
        let json = #"{"address": "http://127.0.0.1:11380/v1", "memory": {"used_gb": 66.6, "total_gb": 256}, "models": ["#
            + models.joined(separator: ",") + "]}"
        return try #require(MenuContent(json: Data(json.utf8)))
    }

    private func titles(_ status: StatusMenu) -> [String] {
        status.menu.items.filter { !$0.isHidden && !$0.isSeparatorItem }
            .map { ($0.view as? MenuRow)?.title.stringValue ?? $0.title }
    }

    @Test func theMenuListsTheModelsThenTheActions() throws {
        let status = StatusMenu(target: target)
        status.update(.running)
        status.show(try content(2))
        #expect(titles(status) == [
            "Ready for your apps", "Model 0", "Model 1", "Open Nadir-MLX", "Copy Address for Apps", "Settings…",
            "Open at Login", "Show Logs", "Quit Nadir-MLX",
        ])
        let header = try #require(status.menu.items[0].view as? MenuRow)
        #expect(header.detail.stringValue == "67 GB of 256 GB used by models")
    }

    @Test func aStoppedNadirOffersToStart() throws {
        let status = StatusMenu(target: target)
        status.update(.running)
        status.show(try content(2))
        status.update(.stopped)
        #expect(titles(status) == [
            "Nadir-MLX is stopped", "Start Nadir-MLX", "Open Nadir-MLX", "Copy Address for Apps", "Settings…",
            "Open at Login", "Show Logs", "Quit Nadir-MLX",
        ])
        let disabled = status.menu.items.filter { !$0.isEnabled && !$0.isSeparatorItem }.map(\.title)
        #expect(disabled == ["Copy Address for Apps", "Settings…"])
    }

    @Test func withoutNadirThereIsNothingToStart() {
        let status = StatusMenu(target: target)
        status.update(nil)
        #expect(titles(status) == [
            "Nadir-MLX was not found", "Open Nadir-MLX", "Copy Address for Apps", "Settings…",
            "Open at Login", "Show Logs", "Quit Nadir-MLX",
        ])
    }

    @Test func aLongListEndsWithALinkToTheWindow() throws {
        let status = StatusMenu(target: target)
        status.update(.running)
        status.show(try content(StatusMenu.modelLimit))
        #expect(!titles(status).contains("Show All Models"))
        status.show(try content(StatusMenu.modelLimit + 1))
        #expect(titles(status).filter { $0.hasPrefix("Model ") }.count == StatusMenu.modelLimit)
        #expect(titles(status).contains("Show All Models"))
    }

    @Test func aSwitchTellsWhichModelChanged() throws {
        let status = StatusMenu(target: target)
        var changes: [String] = []
        status.onSwitch = { changes.append("\($0.name) \($1)") }
        status.update(.running)
        status.show(try content(2, isOn: false))
        let row = try #require(status.menu.items[4].view as? MenuRow)
        row.toggle.performClick(nil)
        #expect(changes == ["Model 1 true"])
        #expect(row.toggle.accessibilityLabel() == "Run Model 1")
    }

    @Test func anUpdateThatWaitsShowsItsVersion() {
        let status = StatusMenu(target: target)
        status.update(.running)
        #expect(!titles(status).contains("Check for Updates…"))
        status.showUpdates(waiting: nil)
        #expect(titles(status).suffix(2) == ["Check for Updates…", "Quit Nadir-MLX"])
        status.showUpdates(waiting: "0.6.0")
        #expect(titles(status).suffix(2) == ["Update to 0.6.0…", "Quit Nadir-MLX"])
    }

    @Test func theLoginOptionIsReadEachTimeTheMenuOpens() throws {
        let status = StatusMenu(target: target)
        var state = LoginItem.State.on
        status.loginState = { state }
        let entry = try #require(status.menu.items.first { $0.title == "Open at Login" })
        #expect(entry.state == .off)
        status.menuWillOpen(status.menu)
        #expect(entry.state == .on)
        state = .needsApproval
        status.menuWillOpen(status.menu)
        #expect(entry.state == .off)
        #expect(entry.title == "Allow Opening at Login…")
        status.menuDidClose(status.menu)
    }

    @Test func theAddressComesFromNadir() throws {
        let status = StatusMenu(target: target)
        status.update(.running)
        status.show(try content(1))
        let entry = try #require(status.menu.items.first { $0.title == "Copy Address for Apps" })
        #expect(entry.representedObject as? String == "http://127.0.0.1:11380/v1")
        #expect(entry.isEnabled)
    }
}

@MainActor
struct AppUpdaterTests {
    @Test func onlyAnAppWithAnAddressAndAKeyIsUpdated() {
        #expect(AppUpdater.isAvailable(in: ["SUFeedURL": "https://example.com/a.xml", "SUPublicEDKey": "key"]))
        #expect(!AppUpdater.isAvailable(in: ["SUFeedURL": "https://example.com/a.xml"]))
        #expect(!AppUpdater.isAvailable(in: ["SUFeedURL": "https://example.com/a.xml", "SUPublicEDKey": ""]))
        #expect(AppUpdater(bundle: Bundle(for: NSObject.self)) == nil)
    }
}

@MainActor
struct LoginItemTests {
    private final class FakeService: LoginService {
        var status = SMAppService.Status.notFound
        var refuses = false
        func register() throws {
            status = refuses ? .requiresApproval : .enabled
            if refuses { throw CocoaError(.userCancelled) }
        }
        func unregister() throws { status = .notRegistered }
    }

    @Test func theOptionIsOffUntilTheUserTurnsItOn() throws {
        let item = LoginItem(service: FakeService())
        #expect(item.state == .off)
        try item.turn(on: true)
        #expect(item.state == .on)
        try item.turn(on: false)
        #expect(item.state == .off)
    }

    @Test func aRefusalInSystemSettingsIsAStateAndNotAnError() throws {
        let service = FakeService()
        service.refuses = true
        let item = LoginItem(service: service)
        try item.turn(on: true)
        #expect(item.state == .needsApproval)
    }

    private func openEvent(_ reason: Int?) -> NSAppleEventDescriptor {
        let event = NSAppleEventDescriptor(
            eventClass: AEEventClass(kCoreEventClass), eventID: AEEventID(kAEOpenApplication),
            targetDescriptor: nil, returnID: AEReturnID(kAutoGenerateReturnID),
            transactionID: AETransactionID(kAnyTransactionID))
        if let reason {
            event.setParam(.init(enumCode: OSType(reason)), forKeyword: AEKeyword(keyAEPropData))
        }
        return event
    }

    @Test func onlyMacOSOpensTheAppWithoutItsWindow() {
        #expect(LoginItem.opened(by: openEvent(Int(keyAELaunchedAsLogInItem))))
        #expect(!LoginItem.opened(by: openEvent(nil)))
        #expect(!LoginItem.opened(by: openEvent(Int(keyAELaunchedAsServiceItem))))
        #expect(!LoginItem.opened(by: nil))
    }
}
