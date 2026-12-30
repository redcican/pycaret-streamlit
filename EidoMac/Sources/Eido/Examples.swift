import SwiftUI
import EidoCore

/// A public dataset from the UCI Machine Learning Repository. The app downloads it when it is first opened and keeps a copy.
struct Example: Identifiable, Hashable {
    let id: Int, name: String, about: String, task: Store.TaskKind
    let rows: Int, columns: Int, bytes: Int
    var target = ""
    var ignored: Set<String> = []

    var url: URL { URL(string: "https://archive.ics.uci.edu/static/public/\(id)/data.csv")! }
    var page: URL { URL(string: "https://archive.ics.uci.edu/dataset/\(id)")! }
    static let folder = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Eido/Examples", isDirectory: true)
    var file: URL { Self.folder.appendingPathComponent("\(id).csv") }
    var isHere: Bool { FileManager.default.fileExists(atPath: file.path) }
}

extension Store {
    func open(_ x: Example) {
        load(x.file) { [self] in
            task = x.task
            if table?[x.target] != nil { target = x.target }
            config.ignored = x.ignored.intersection(table?.names ?? [])
            fileName = x.name
        }
    }
}

/// Downloads one example at a time and reports how far it is.
@MainActor @Observable
final class ExampleDownload {
    private(set) var current: Int?
    private(set) var progress = 0.0
    var failure: String?
    private var task: URLSessionDownloadTask?
    private var watch: NSKeyValueObservation?

    func get(_ x: Example, then done: @escaping @MainActor () -> Void) {
        if x.isHere { done(); return }
        stop(); failure = nil; current = x.id; progress = 0
        let id = x.id, file = x.file, size = Double(max(1, x.bytes)), rows = x.rows
        let t = URLSession.shared.downloadTask(with: x.url) { temp, response, error in
            // The temporary file is gone once this returns, so move it here.
            let r = Result { () -> Void in
                if let error { throw error }
                guard let temp, (response as? HTTPURLResponse)?.statusCode == 200 else { throw EidoError("The UCI website did not send the file. Try again later.") }
                // The server can stop halfway without an error, and half a CSV file still looks complete.
                guard try ExampleDownload.lines(temp) >= rows else { throw EidoError("The download stopped before the file was complete. Try again.") }
                try FileManager.default.createDirectory(at: Example.folder, withIntermediateDirectories: true)
                try? FileManager.default.removeItem(at: file)
                try FileManager.default.moveItem(at: temp, to: file)
            }
            Task { @MainActor [weak self] in
                guard let self, self.current == id else { return }
                self.current = nil; self.task = nil; self.watch = nil
                switch r { case .success: done(); case .failure(let e): self.failure = e.localizedDescription }
            }
        }
        // The server does not always announce the size, so progress follows the known one.
        watch = t.observe(\.countOfBytesReceived) { [weak self] t, _ in
            let p = min(1, Double(t.countOfBytesReceived) / size)
            Task { @MainActor in if self?.current == id { self?.progress = p } }
        }
        task = t; t.resume()
    }
    private nonisolated static func lines(_ u: URL) throws -> Int {
        let d = try Data(contentsOf: u, options: .mappedIfSafe)
        return d.withUnsafeBytes { b in b.reduce(0) { $1 == 10 ? $0 + 1 : $0 } }
    }
    func stop() { current = nil; task?.cancel(); task = nil; watch = nil }
}

struct ExamplesSheet: View {
    @Environment(Store.self) private var store
    @Environment(\.dismiss) private var dismiss
    @State private var kind = Store.TaskKind.regression
    @State private var selection: Int?
    @State private var sort = [KeyPathComparator(\Example.rows)]
    @State private var download = ExampleDownload()
    private var list: [Example] { Example.all.filter { $0.task == kind }.sorted(using: sort) }
    private var chosen: Example? { list.first { $0.id == selection } }
    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Label("Example Data", systemImage: "books.vertical").font(.title3.weight(.semibold))
                Spacer()
                IconTabs(items: Store.TaskKind.allCases.map { ($0, $0.rawValue, $0.icon) }, selection: $kind)
            }.padding(14)
            Divider()
            SwiftUI.Table(list, selection: $selection, sortOrder: $sort) {
                TableColumn("Name", value: \.name) { x in
                    VStack(alignment: .leading, spacing: 1) { Text(x.name).lineLimit(1); Text(x.about).font(.caption).foregroundStyle(.secondary).lineLimit(1) }.help(x.about)
                }.width(min: 220, ideal: 320)
                TableColumn("Rows", value: \.rows) { Text($0.rows.formatted()).monospacedDigit() }.width(76)
                TableColumn("Columns", value: \.columns) { Text("\($0.columns)").monospacedDigit() }.width(64)
                TableColumn("Size", value: \.bytes) { Text($0.bytes.formatted(.byteCount(style: .file))).monospacedDigit() }.width(76)
                TableColumn("") { x in
                    if download.current == x.id { ProgressView(value: download.progress).controlSize(.small) }
                    else if x.isHere { Image(systemName: "checkmark.circle.fill").foregroundStyle(Color.good).help("Already on this Mac") }
                    else { Image(systemName: "icloud.and.arrow.down").foregroundStyle(.secondary).help("Downloads when you open it") }
                }.width(56)
            }
            .contextMenu(forSelectionType: Int.self) { ids in
                if let x = list.first(where: { ids.contains($0.id) }) {
                    Button("Open", systemImage: "tablecells") { open(x) }
                    Link(destination: x.page) { Label("About This Dataset", systemImage: "safari") }
                    if x.isHere { Button("Show in Finder", systemImage: "folder") { NSWorkspace.shared.activateFileViewerSelecting([x.file]) } }
                }
            } primaryAction: { ids in if let x = list.first(where: { ids.contains($0.id) }) { open(x) } }
            Divider()
            HStack(spacing: 10) {
                if let f = download.failure { Label(f, systemImage: "exclamationmark.triangle.fill").symbolRenderingMode(.multicolor).lineLimit(2) }
                else if let x = chosen { Link(destination: x.page) { Label("Source and licence", systemImage: "safari") }.help("Read about this dataset on the UCI website") }
                else { Text("From the UCI Machine Learning Repository. Files download when you open them.").foregroundStyle(.secondary) }
                Spacer()
                Button("Cancel", role: .cancel) { if download.current != nil { download.stop() } else { dismiss() } }.keyboardShortcut(.cancelAction)
                Button(chosen?.isHere == false ? "Download and Open" : "Open") { if let x = chosen { open(x) } }.buttonStyle(.borderedProminent).keyboardShortcut(.defaultAction).disabled(chosen == nil || download.current != nil)
            }.font(.callout).padding(14)
        }
        .frame(width: 760, height: 520)
        .onChange(of: kind) { selection = nil }
        .onDisappear { download.stop() }
    }
    private func open(_ x: Example) { download.get(x) { dismiss(); store.open(x) } }
}

/// Row counts are those of the files, which differ slightly from UCI's pages for three of them.
extension Example {
    static let all: [Example] = [
        .init(id: 9, name: "Auto MPG", about: "Fuel use of cars from the 1970s", task: .regression, rows: 398, columns: 9, bytes: 18_935, target: "mpg", ignored: ["car_name"]),
        .init(id: 477, name: "Real Estate Valuation", about: "House prices in Taipei", task: .regression, rows: 414, columns: 8, bytes: 21_553, target: "Y house price of unit area", ignored: ["No"]),
        .init(id: 165, name: "Concrete Compressive Strength", about: "Concrete strength from its mix and age", task: .regression, rows: 1_030, columns: 9, bytes: 41_472, target: "Concrete compressive strength"),
        .init(id: 1, name: "Abalone", about: "Age of abalone from size and weight", task: .regression, rows: 4_177, columns: 9, bytes: 196_140, target: "Rings"),
        .init(id: 294, name: "Combined Cycle Power Plant", about: "Power plant output from the weather", task: .regression, rows: 9_568, columns: 5, bytes: 308_694, target: "PE"),
        .init(id: 275, name: "Bike Sharing", about: "Hourly bike rentals in Washington", task: .regression, rows: 17_379, columns: 17, bytes: 1_156_736, target: "cnt", ignored: ["instant", "dteday", "casual", "registered"]),
        .init(id: 374, name: "Appliances Energy Prediction", about: "Household energy use from room sensors", task: .regression, rows: 19_735, columns: 29, bytes: 4_489_645, target: "Appliances", ignored: ["date"]),
        .init(id: 464, name: "Superconductivity", about: "Critical temperature of superconductors, 81 inputs", task: .regression, rows: 21_263, columns: 82, bytes: 23_859_616, target: "critical_temp"),
        .init(id: 332, name: "Online News Popularity", about: "How often news articles are shared", task: .regression, rows: 39_644, columns: 61, bytes: 24_311_769, target: "shares", ignored: ["url", "timedelta"]),
        .init(id: 492, name: "Metro Interstate Traffic Volume", about: "Hourly highway traffic with weather", task: .regression, rows: 48_204, columns: 9, bytes: 3_237_208, target: "traffic_volume", ignored: ["date_time"]),
        .init(id: 109, name: "Wine", about: "Three wine growers from chemical analysis", task: .classification, rows: 178, columns: 14, bytes: 11_480, target: "class"),
        .init(id: 45, name: "Heart Disease", about: "Heart disease level from clinical tests", task: .classification, rows: 303, columns: 14, bytes: 11_334, target: "num"),
        .init(id: 17, name: "Breast Cancer Wisconsin", about: "Benign or malignant breast tumors", task: .classification, rows: 569, columns: 32, bytes: 125_031, target: "Diagnosis", ignored: ["ID"]),
        .init(id: 80, name: "Handwritten Digits", about: "Handwritten digits, 64 inputs", task: .classification, rows: 5_620, columns: 65, bytes: 834_735, target: "class"),
        .init(id: 73, name: "Mushroom", about: "Edible or poisonous mushrooms, all text", task: .classification, rows: 8_124, columns: 23, bytes: 387_093, target: "poisonous"),
        .init(id: 59, name: "Letter Recognition", about: "Printed letters, 26 classes", task: .classification, rows: 20_000, columns: 17, bytes: 712_666, target: "lettr"),
        .init(id: 222, name: "Bank Marketing", about: "Term deposit sales by phone, imbalanced", task: .classification, rows: 45_211, columns: 17, bytes: 3_542_816, target: "y", ignored: ["duration"]),
        .init(id: 296, name: "Diabetes 130-US Hospitals", about: "Hospital readmission of diabetes patients", task: .classification, rows: 101_766, columns: 50, bytes: 19_545_081, target: "readmitted", ignored: ["encounter_id", "patient_nbr"]),
        .init(id: 891, name: "CDC Diabetes Health Indicators", about: "Diabetes from a health survey, imbalanced", task: .classification, rows: 253_680, columns: 23, bytes: 13_494_568, target: "Diabetes_binary", ignored: ["ID"]),
        .init(id: 31, name: "Covertype", about: "Forest cover type, 7 classes", task: .classification, rows: 581_012, columns: 55, bytes: 75_751_077, target: "Cover_Type"),
        .init(id: 42, name: "Glass Identification", about: "Glass samples by chemical content", task: .clustering, rows: 214, columns: 11, bytes: 10_820, ignored: ["Id_number", "Type_of_glass"]),
        .init(id: 257, name: "User Knowledge Modeling", about: "Students by study habits", task: .clustering, rows: 403, columns: 6, bytes: 12_577, ignored: ["UNS"]),
        .init(id: 292, name: "Wholesale Customers", about: "Wholesale customers by yearly spending", task: .clustering, rows: 440, columns: 8, bytes: 15_021, ignored: ["Region", "Channel"]),
        .init(id: 396, name: "Weekly Sales Transactions", about: "Products by weekly sales", task: .clustering, rows: 811, columns: 107, bytes: 317_399, ignored: ["Product_Code"]),
        .init(id: 484, name: "Travel Reviews", about: "Travelers by average review scores", task: .clustering, rows: 980, columns: 11, bytes: 57_307, ignored: ["User ID"]),
        .init(id: 342, name: "Mice Protein Expression", about: "Mice by protein levels, missing values", task: .clustering, rows: 1_080, columns: 82, bytes: 1_013_790, ignored: ["MouseID", "Genotype", "Treatment", "Behavior", "class"]),
        .init(id: 488, name: "Facebook Live Sellers", about: "Facebook posts by reactions, very skewed", task: .clustering, rows: 7_050, columns: 12, bytes: 345_174, ignored: ["status_id", "status_type", "status_published"]),
        .init(id: 602, name: "Dry Bean", about: "Beans by shape measured from images", task: .clustering, rows: 13_611, columns: 17, bytes: 2_484_757, ignored: ["Class"]),
        .init(id: 372, name: "HTRU2 Pulsars", about: "Pulsar candidates from a radio survey", task: .clustering, rows: 17_898, columns: 9, bytes: 1_748_122, ignored: ["class"]),
        .init(id: 229, name: "Skin Segmentation", about: "Colors of skin and other pixels in photos", task: .clustering, rows: 245_057, columns: 4, bytes: 3_400_827, ignored: ["y"])
    ]
}
