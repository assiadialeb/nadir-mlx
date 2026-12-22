// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "Nadir",
    platforms: [.macOS(.v14)],
    targets: [
        .target(name: "NadirCore"),
        .executableTarget(name: "Nadir", dependencies: ["NadirCore"]),
        .testTarget(name: "NadirCoreTests", dependencies: ["NadirCore"]),
    ],
    swiftLanguageModes: [.v5]
)
