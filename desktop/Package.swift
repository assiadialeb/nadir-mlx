// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "Nadir",
    platforms: [.macOS(.v14)],
    targets: [
        .target(name: "NadirCore"),
        .executableTarget(name: "Nadir", dependencies: ["NadirCore"]),
        .testTarget(name: "NadirCoreTests", dependencies: ["NadirCore"]),
        .testTarget(name: "NadirTests", dependencies: ["Nadir"]),
    ],
    swiftLanguageModes: [.v5]
)
