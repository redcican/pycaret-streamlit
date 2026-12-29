// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "Eido",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "EidoCore", targets: ["EidoCore"]),
        .executable(name: "Eido", targets: ["Eido"]),
    ],
    targets: [
        // -Ounchecked: the numeric kernels are bounds-checked by tests in debug builds.
        .target(name: "EidoCore", swiftSettings: [.unsafeFlags(["-Ounchecked"], .when(configuration: .release))]),
        .executableTarget(name: "Eido", dependencies: ["EidoCore"]),
        .testTarget(name: "EidoCoreTests", dependencies: ["EidoCore"]),
    ]
)
