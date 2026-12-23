import AppKit
import Testing
import WebKit
@testable import Nadir

@MainActor
struct MenuTests {
    private func shortcuts() -> [String: Selector] {
        let items = MainMenu.make().items.compactMap(\.submenu).flatMap(\.items)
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
        let receivers: [AnyClass] = [NSApplication.self, DashboardWindow.self, NSWindow.self, WKWebView.self]
        for (title, action) in shortcuts() where !["Undo", "Redo"].contains(title) {
            #expect(receivers.contains { $0.instancesRespond(to: action) }, "\(title)")
        }
    }

    @Test func copyFromAWebPageDoesNotCrash() throws {
        let copy = try #require(shortcuts()["Copy"])
        #expect(NSApplication.shared.sendAction(copy, to: WKWebView(), from: nil))
    }
}
