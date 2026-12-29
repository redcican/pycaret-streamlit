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
        .target(name: "EidoCore"),
        .executableTarget(name: "Eido", dependencies: ["EidoCore"]),
        .testTarget(name: "EidoCoreTests", dependencies: ["EidoCore"]),
    ]
)
