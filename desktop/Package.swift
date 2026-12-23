// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "Nadir",
    platforms: [.macOS(.v14)],
    dependencies: [
        // Exact: this component replaces the app, so a new version is a choice.
        .package(url: "https://github.com/sparkle-project/Sparkle", exact: "2.11.1"),
    ],
    targets: [
        .target(name: "NadirCore"),
        .executableTarget(
            name: "Nadir",
            dependencies: ["NadirCore", .product(name: "Sparkle", package: "Sparkle")],
            // Where build.sh puts Sparkle.framework.
            linkerSettings: [.unsafeFlags(["-Xlinker", "-rpath", "-Xlinker", "@executable_path/../Frameworks"])]
        ),
        .testTarget(name: "NadirCoreTests", dependencies: ["NadirCore"]),
        .testTarget(name: "NadirTests", dependencies: ["Nadir"]),
    ],
    swiftLanguageModes: [.v5]
)
