import SwiftUI
import Charts
import EidoCore

struct DataScreen: View {
    @Environment(Store.self) private var store
    @State private var over = false
    var body: some View {
        Group { if store.table == nil { welcome } else { loaded } }
            .dropDestination(for: URL.self) { urls, _ in if let u = urls.first { store.load(u) }; return !urls.isEmpty } isTargeted: { over = $0 }
            .overlay { if over { RoundedRectangle(cornerRadius: 14).strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 3, dash: [8])).padding(8) } }
    }
    private var welcome: some View {
        VStack(spacing: 18) {
            Image(systemName: "square.and.arrow.down.on.square").font(.system(size: 46, weight: .light)).foregroundStyle(.secondary)
            Text("Drop a CSV or Excel file here").font(.title2.weight(.semibold))
            Text("Everything runs on this Mac. Your data is never uploaded.").foregroundStyle(.secondary)
            Button("Open Data…") { store.openData() }.buttonStyle(.borderedProminent).controlSize(.large)
            HStack {
                sample("Elongation (regression)", "Elongation_tiny_regression")
                sample("Iris (classification)", "iris")
            }
        }.frame(maxWidth: .infinity, maxHeight: .infinity)
    }
    @ViewBuilder private func sample(_ title: String, _ file: String) -> some View { if let u = Store.sample(file) { Button("Try \(title)") { store.load(u) }.buttonStyle(.link) } }
    private var loaded: some View {
        @Bindable var store = store
        let t = store.table!
        return Screen {
            Card("What do you want to do?") {
                Picker("Task", selection: $store.task) { ForEach(Store.TaskKind.allCases) { Text($0.rawValue).tag($0) } }.pickerStyle(.segmented).labelsHidden().frame(maxWidth: 420, alignment: .leading)
                if store.task != .clustering { Picker("Predict this column", selection: $store.target) { ForEach(t.names, id: \.self) { Text($0).tag($0) } }.frame(maxWidth: 420, alignment: .leading) }
                Text(hint).font(.callout).foregroundStyle(.secondary)
                HStack {
                    Button("Explore") { store.section = .explore }
                    Button("Continue to Prepare") { store.section = .prepare }.buttonStyle(.borderedProminent)
                    Spacer()
                    Button("Open Another File…") { store.openData() }
                }
            }
            if let p = store.profile {
                HStack(spacing: 12) {
                    Stat(label: "Rows", value: p.rows.formatted()); Stat(label: "Columns", value: "\(p.columns.count)", detail: "\(p.columns.filter(\.isNumeric).count) numeric")
                    Stat(label: "Missing cells", value: p.missingCells.formatted()); Stat(label: "Duplicate rows", value: p.duplicates.formatted())
                }.fixedSize(horizontal: false, vertical: true)
            }
            ForEach(store.profile?.columns.filter { $0.isRowNumber && $0.name != store.target && !store.config.ignored.contains($0.name) } ?? []) { c in
                HStack(spacing: 12) {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Color.warning)
                    Text("\(c.name) looks like a row number. A model can use it to learn the order of the file, which makes scores look better than they are.").fixedSize(horizontal: false, vertical: true)
                    Spacer()
                    Button("Ignore \(c.name)") { store.config.ignored.insert(c.name) }
                }.padding(14).background(Color.warning.opacity(0.12), in: RoundedRectangle(cornerRadius: 12))
            }
            Card("Preview") { DataGrid(table: t) }
        }
    }
    private var hint: String {
        switch store.task {
        case .regression: return "Regression predicts a number, such as a price or a measurement."
        case .classification: return "Classification predicts which group a row belongs to."
        case .clustering: return "Clustering finds natural groups without a column to predict."
        }
    }
}

struct ExploreScreen: View {
    @Environment(Store.self) private var store
    @State private var chosen: String?
    var body: some View {
        if let p = store.profile {
            Screen {
                if let c = p.columns.first(where: { $0.name == chosen }) ?? p.columns.first { detail(c) }
                Card("Columns", note: "Select a column to see it in detail.") {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 210), spacing: 12)], spacing: 12) { ForEach(p.columns) { tile($0) } }
                }
                if p.correlationNames.count > 1 {
                    Card("Correlation", note: "How strongly numeric columns move together. Blue is positive and red is negative.") {
                        HeatGrid(rows: p.correlationNames, cols: p.correlationNames, text: { String(format: "%.2f", p.correlation[$0, $1]) }, color: { Color.diverging(p.correlation[$0, $1]) }, cell: 44)
                    }
                }
            }
        } else { NeedsData() }
    }
    private func tile(_ c: ColumnProfile) -> some View {
        Button { chosen = c.name } label: {
            VStack(alignment: .leading, spacing: 6) {
                HStack { Text(c.name).font(.callout.weight(.medium)).lineLimit(1); Spacer(); Image(systemName: c.isNumeric ? "number" : "textformat").foregroundStyle(.secondary) }
                ColumnBars(profile: c, axes: false).frame(height: 46)
                Text(c.notes.first ?? (c.missing > 0 ? "\(c.missing) missing" : "\(c.distinct) distinct")).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
            .padding(10).background(chosen == c.name ? Color.accentColor.opacity(0.12) : Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 8)).contentShape(Rectangle())
        }.buttonStyle(.plain)
    }
    private func detail(_ c: ColumnProfile) -> some View {
        Card(c.name, note: c.notes.isEmpty ? nil : c.notes.joined(separator: ". ")) {
            HStack(alignment: .top, spacing: 24) {
                ColumnBars(profile: c).frame(height: 230)
                Grid(alignment: .leading, horizontalSpacing: 18, verticalSpacing: 5) {
                    fact("Missing", "\(c.missing)"); fact("Distinct", "\(c.distinct)")
                    if c.isNumeric {
                        fact("Mean", number(c.mean)); fact("Std deviation", number(c.std)); fact("Minimum", number(c.min)); fact("Lower quartile", number(c.q1))
                        fact("Median", number(c.median)); fact("Upper quartile", number(c.q3)); fact("Maximum", number(c.max)); fact("Outliers", "\(c.outliers)")
                    }
                }.frame(width: 210, alignment: .leading)
            }
        }
    }
    private func fact(_ a: String, _ b: String) -> some View { GridRow { Text(a).foregroundStyle(.secondary); Text(b).monospacedDigit() }.font(.callout) }
}
struct NeedsData: View {
    @Environment(Store.self) private var store
    var body: some View { EmptyPrompt(title: "No data yet", text: "Open a CSV or Excel file to begin.", icon: "tablecells", action: "Open Data…") { store.openData() } }
}
struct NeedsSetup: View {
    @Environment(Store.self) private var store
    var body: some View {
        if store.table == nil { NeedsData() } else { EmptyPrompt(title: "Prepare the data first", text: "The recommended settings work for most files.", icon: "slider.horizontal.3", action: "Prepare Now") { store.prepare() } }
    }
}

struct PrepareScreen: View {
    @Environment(Store.self) private var store
    var body: some View {
        if let t = store.table {
            VStack(spacing: 0) {
                Form { general(t); cleaning(t); features(t); selection; if store.task != .clustering { unsupervised } }.formStyle(.grouped)
                Divider()
                HStack {
                    if let s = summary { Label(s, systemImage: "checkmark.circle.fill").foregroundStyle(Color.good) } else { Text("Defaults suit most files. Change only what you need.").foregroundStyle(.secondary) }
                    Spacer()
                    Button("Reset") { store.config = PrepConfig() }
                    if summary != nil { Button("View Result") { showing = true } }
                    Button(summary == nil ? "Prepare Data" : "Continue to Train") { if summary == nil { store.prepare() } else { store.section = .train } }.buttonStyle(.borderedProminent).keyboardShortcut(.defaultAction)
                }.padding(14).background(.bar)
            }
            .sheet(isPresented: $showing) { PreparedSheet() }
        } else { NeedsData() }
    }
    @State private var showing = false
    private var summary: String? {
        if let e = store.experiment { return "\(e.Xtrain.rows.formatted()) training rows, \(e.testRows.count.formatted()) holdout rows, \(e.Xtrain.cols) features" }
        if let s = store.study { return "\(s.X.rows.formatted()) rows, \(s.X.cols) features" }
        return nil
    }
    private var inputs: [String] { store.table!.names.filter { store.task == .clustering || $0 != store.target } }
    private var numeric: [String] { inputs.filter { store.table![$0]!.isNumeric && !store.config.ignored.contains($0) } }

    @ViewBuilder private func general(_ t: EidoCore.Table) -> some View {
        @Bindable var store = store
        SwiftUI.Section("Columns and validation") {
            MultiPicker(label: "Columns to ignore", options: inputs, selection: $store.config.ignored)
            if store.task != .clustering {
                LabeledContent("Training share") { HStack { Slider(value: $store.config.trainShare, in: 0.5...0.95, step: 0.05).frame(width: 180); Text(store.config.trainShare.formatted(.percent)).monospacedDigit().frame(width: 44) } }
                if store.task == .classification { Toggle("Keep class shares equal in the holdout split", isOn: $store.config.stratifySplit) }
                EnumPicker(label: "Cross validation", selection: $store.config.foldStrategy)
                if store.config.foldStrategy == .group {
                    Picker("Group column", selection: $store.config.groupColumn) { Text("Choose…").tag(String?.none); ForEach(inputs, id: \.self) { Text($0).tag(Optional($0)) } }
                }
                IntRow(label: "Folds", value: $store.config.folds, range: 2...20)
            }
            IntRow(label: "Random seed", value: $store.config.seed, range: 0...9999)
        }
    }
    @ViewBuilder private func cleaning(_ t: EidoCore.Table) -> some View {
        @Bindable var store = store
        SwiftUI.Section("Cleaning and scaling") {
            EnumPicker(label: "Missing numbers", selection: $store.config.numericImputation)
            Toggle("Add a column that marks missing values", isOn: $store.config.missingIndicators)
            if t.columns.contains(where: { !$0.isNumeric }) {
                EnumPicker(label: "Missing categories", selection: $store.config.categoricalImputation)
                EnumPicker(label: "Treat unseen categories as", selection: $store.config.unknownLevels)
                Toggle("Combine rare categories", isOn: $store.config.combineRare)
                if store.config.combineRare { NumberRow(label: "Rare means below this share", value: $store.config.rareThreshold) }
                Toggle("Drop categories that almost never vary", isOn: $store.config.ignoreLowVariance)
            }
            EnumPicker(label: "Normalization", selection: $store.config.normalization)
            EnumPicker(label: "Make distributions more even", selection: $store.config.transformation)
            if store.task == .regression { EnumPicker(label: "Transform the target", selection: $store.config.targetTransform) }
            if store.task == .classification { Toggle("Balance the classes (SMOTE)", isOn: $store.config.fixImbalance) }
        }
    }
    private func list(_ key: WritableKeyPath<PrepConfig, [String]>) -> Binding<Set<String>> { Binding(get: { Set(store.config[keyPath: key]) }, set: { store.config[keyPath: key] = $0.sorted() }) }
    @ViewBuilder private func features(_ t: EidoCore.Table) -> some View {
        @Bindable var store = store
        SwiftUI.Section("New features") {
            if store.task != .clustering {
                Toggle("Multiply pairs of columns", isOn: $store.config.interactions)
                Toggle("Divide pairs of columns", isOn: $store.config.ratios)
                if store.config.interactions || store.config.ratios { NumberRow(label: "Share of pairs to keep", value: $store.config.interactionKeep) }
                Toggle("Polynomial combinations", isOn: $store.config.polynomial)
                if store.config.polynomial { IntRow(label: "Degree", value: $store.config.polynomialDegree, range: 2...4) }
                Toggle("Sine, cosine and tangent", isOn: $store.config.trigonometry)
                if store.config.polynomial || store.config.trigonometry { NumberRow(label: "Share of these to keep", value: $store.config.polynomialKeep) }
            }
            MultiPicker(label: "Summarize related columns together", options: numeric, selection: list(\.groupFeatures))
            MultiPicker(label: "Split into bins", options: numeric, selection: list(\.binFeatures))
        }
    }
    @ViewBuilder private var selection: some View {
        @Bindable var store = store
        SwiftUI.Section("Feature selection") {
            if store.task != .clustering {
                Toggle("Keep only the most useful features", isOn: $store.config.selectFeatures)
                if store.config.selectFeatures { NumberRow(label: "Share of importance to keep", value: $store.config.selectShare) }
            }
            Toggle("Remove highly correlated features", isOn: $store.config.removeMulticollinear)
            if store.config.removeMulticollinear { NumberRow(label: "Correlation limit", value: $store.config.multicollinearThreshold) }
            Toggle("Remove duplicate features (correlation of 1)", isOn: $store.config.removePerfectCollinear)
            EnumPicker(label: "Principal components", selection: $store.config.pca)
            if store.config.pca != .none { NumberRow(label: "Variance share, or a component count", value: $store.config.pcaComponents) }
        }
    }
    @ViewBuilder private var unsupervised: some View {
        @Bindable var store = store
        SwiftUI.Section("Clusters and outliers") {
            Toggle("Add data clusters as features", isOn: $store.config.clusterFeature)
            if store.config.clusterFeature { IntRow(label: "Clustering iterations", value: $store.config.clusterIterations, range: 1...200) }
            Toggle("Remove outliers from training rows", isOn: $store.config.removeOutliers)
            if store.config.removeOutliers { NumberRow(label: "Share to remove", value: $store.config.outlierShare) }
        }
    }
}
private struct PreparedSheet: View {
    @Environment(Store.self) private var store
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Prepared training data").font(.title3.weight(.semibold))
            if let t = table { DataGrid(table: t) }
            HStack { if let t = table { Button("Export…") { store.export(t, name: "prepared") } }; Spacer(); Button("Done") { dismiss() }.keyboardShortcut(.defaultAction) }
        }.padding(20).frame(width: 860)
    }
    private var table: EidoCore.Table? {
        guard let (X, n) = store.experiment.map({ ($0.Xtrain, $0.prep.featureNames) }) ?? store.study.map({ ($0.X, $0.prep.featureNames) }) else { return nil }
        return EidoCore.Table(columns: n.enumerated().map { Column(name: $1, values: .numeric(X.column($0))) })
    }
}
