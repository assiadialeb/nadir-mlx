import AppKit

/// Under the version in "About Nadir-MLX": who made it, and the license.
enum AboutPanel {
    private static let links = [
        "LinkedIn": "https://www.linkedin.com/in/aissabelaid/",
        "GitHub": "https://github.com/assiadialeb",
        "License AGPL-3.0": "https://github.com/assiadialeb/nadir-mlx/blob/main/LICENSE",
    ]

    static var credits: NSAttributedString {
        let centered = NSMutableParagraphStyle()
        centered.alignment = .center
        centered.paragraphSpacing = 4
        let text = NSMutableAttributedString(
            string: "Made by Aïssa Bélaïd\nLinkedIn · GitHub\nLicense AGPL-3.0",
            attributes: [
                .font: NSFont.systemFont(ofSize: NSFont.smallSystemFontSize),
                .foregroundColor: NSColor.labelColor,
                .paragraphStyle: centered,
            ]
        )
        for (words, address) in links {
            text.addAttribute(.link, value: address, range: (text.string as NSString).range(of: words))
        }
        return text
    }

    @MainActor
    static func show() {
        NSApp.orderFrontStandardAboutPanel(options: [.credits: credits])
    }
}
