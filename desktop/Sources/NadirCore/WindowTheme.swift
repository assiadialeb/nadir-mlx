/// The theme chosen in the dashboard, as the page names it.
public enum WindowTheme: String, Sendable {
    case light, dark, system

    /// Name of the macOS appearance; nil follows macOS.
    public var appearanceName: String? {
        switch self {
        case .light: "NSAppearanceNameAqua"
        case .dark: "NSAppearanceNameDarkAqua"
        case .system: nil
        }
    }
}
