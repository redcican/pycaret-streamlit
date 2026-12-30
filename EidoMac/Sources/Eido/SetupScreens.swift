import SwiftUI
import Charts
import EidoCore

struct DataScreen: View {
    @Environment(Store.self) private var store
    @State private var over = false
    var body: some View {
        Group { if store.table == nil { welcome } else { Fit { loaded } } }
            .dropDestination(for: URL.self) { urls, _ in if let u = urls.first { store.open(u) }; return !urls.isEmpty } isTargeted: { over = $0 }
            .overlay { if over { RoundedRectangle(cornerRadius: 14).strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 3, dash: [8])).padding(8) } }
    }
    private var welcome: some View {
        VStack(spacing: 18) {
            Image(systemName: "square.and.arrow.down.on.square").font(.system(size: 52, weight: .light)).foregroundStyle(over ? Color.accentColor : .secondary).symbolEffect(.bounce, value: over)
            Text("Drop a CSV or Excel file here").font(.title2.weight(.semibold))
            Text("Everything runs on this Mac. Your data is never uploaded.").foregroundStyle(.secondary)
            HStack {
                Button("Open Data…", systemImage: "folder") { store.openData() }.buttonStyle(.borderedProminent)
                Button("Open Model…", systemImage: "shippingbox") { store.openModel() }
                Button("Examples…", systemImage: "books.vertical") { store.showExamples = true }
            }.controlSize(.large)
        }.frame(maxWidth: .infinity, maxHeight: .infinity)
    }
    private var loaded: some View {
        @Bindable var store = store
        let t = store.table!
        return VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 10) { ForEach(Store.TaskKind.allCases) { k in ChoiceTile(title: k.rawValue, text: k.hint, icon: k.icon, selected: store.task == k) { store.task = k } } }.fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 18) {
                    if store.task != .clustering {
                        Picker(selection: $store.target) { ForEach(t.names, id: \.self) { n in Label(n, systemImage: t[n]!.isNumeric ? "number" : "textformat").tag(n) } } label: { Label("Predict", systemImage: "scope") }.fixedSize()
                    }
                    if let p = store.profile {
                        fact("tablecells", "\(p.rows.formatted()) rows, \(p.columns.count) columns")
                        fact("square.dashed", p.missingCells == 0 ? "No missing cells" : "\(p.missingCells.formatted()) missing cells")
                        fact("doc.on.doc", p.duplicates == 0 ? "No duplicate rows" : "\(p.duplicates.formatted()) duplicate \(p.duplicates == 1 ? "row" : "rows")")
                    }
                }
                ChecksPanel()
            }.padding(16)
            Divider()
            PaneHeader(title: store.fileName ?? "Data", icon: "tablecells", note: store.task == .clustering ? nil : "◎ marks the column to predict") { EmptyView() }
            Divider()
            DataGrid(table: t, fills: true, target: store.task == .clustering ? nil : store.target)
        }
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Button { store.section = .explore } label: { Label("Explore", systemImage: "chart.bar.xaxis").labelStyle(.titleAndIcon) }.help("Look at every column")
                RunButton(title: "Prepare", icon: "wand.and.stars") { store.section = .prepare; if !store.isDone(.prepare) { store.prepare() } }
            }
        }
    }
    private func fact(_ icon: String, _ text: String) -> some View { Label(text, systemImage: icon).font(.callout).foregroundStyle(.secondary).lineLimit(1) }
}

struct ExploreScreen: View {
    @Environment(Store.self) private var store
    @State private var chosen: String?
    @State private var search = ""
    // Column names never start with a zero character.
    private static let map = "\u{0}correlation", related = "\u{0}target", spread = "\u{0}map", unusual = "\u{0}unusual"
    var body: some View {
        if let p = store.profile {
            HSplitView {
                List(selection: $chosen) {
                    if p.columns.count > 1 {
                        SwiftUI.Section("Overview") {
                            if store.task != .clustering { SideRow(title: "Related to \(store.target)", icon: "scope", detail: "Each column against it").tag(Self.related) }
                            SideRow(title: "Correlation", icon: "square.grid.3x3.fill", detail: "Every pair of columns").tag(Self.map)
                            SideRow(title: "Data Map", icon: "map", detail: "All rows in one picture").tag(Self.spread)
                            SideRow(title: "Unusual Rows", icon: "exclamationmark.magnifyingglass", detail: "Rows unlike the rest").tag(Self.unusual)
                        }
                    }
                    SwiftUI.Section("Columns") {
                        ForEach(p.columns.filter { search.isEmpty || $0.name.localizedCaseInsensitiveContains(search) }) { c in
                            HStack {
                                SideRow(title: c.name, icon: c.isNumeric ? "number" : "textformat", detail: c.notes.first ?? (c.missing > 0 ? "\(c.missing) missing" : "\(c.distinct) distinct"))
                                Spacer(minLength: 4)
                                ColumnBars(profile: c, axes: false).frame(width: 54, height: 24).allowsHitTesting(false)
                            }.tag(c.name)
                            .contextMenu {
                                if store.config.ignored.contains(c.name) { Button("Use Column", systemImage: "eye") { store.config.ignored.remove(c.name) } }
                                else if c.name != store.target || store.task == .clustering { Button("Ignore Column", systemImage: "eye.slash") { store.config.ignored.insert(c.name) } }
                                if store.task != .clustering && c.name != store.target { Button("Predict This Column", systemImage: "scope") { store.target = c.name } }
                            }
                        }
                    }
                }
                .safeAreaInset(edge: .top, spacing: 0) {
                    HStack(spacing: 6) { Image(systemName: "magnifyingglass").foregroundStyle(.secondary); TextField("Find a column", text: $search).textFieldStyle(.plain); if !search.isEmpty { Button { search = "" } label: { Label("Clear", systemImage: "xmark.circle.fill") }.buttonStyle(IconStyle()) } }
                        .padding(.horizontal, 9).frame(height: 28).background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 7)).padding(8).background(.bar)
                }
                .frame(minWidth: 220, idealWidth: 270, maxWidth: 300, maxHeight: .infinity)
                Group {
                    if chosen == Self.map { CorrelationPanel() }
                    else if chosen == Self.related && store.task != .clustering { TargetPanel { chosen = $0 } }
                    else if chosen == Self.spread { DataMapPanel() }
                    else if chosen == Self.unusual { UnusualPanel() }
                    else if let c = p.columns.first(where: { $0.name == chosen }) ?? p.columns.first { Screen { detail(c) } }
                }.frame(minWidth: 460, maxWidth: .infinity, maxHeight: .infinity)
            }
            .onAppear { if chosen == nil { chosen = p.columns.first?.name } }
            .onChange(of: store.demoTab) {
                switch store.demoTab {
                case 1: chosen = Self.map
                case 2..<8: chosen = Self.related
                case 8, 9: chosen = Self.spread
                case 10, 11: chosen = Self.unusual
                case 12..<15: chosen = p.columns.indices.contains(store.demoTab - 12) ? p.columns[store.demoTab - 12].name : chosen
                default: break
                }
            }
            .toolbar { ToolbarItem(placement: .primaryAction) { RunButton(title: "Prepare", icon: "wand.and.stars") { store.section = .prepare; if !store.isDone(.prepare) { store.prepare() } } } }
        } else { NeedsData() }
    }
    private func detail(_ c: ColumnProfile) -> some View {
        Group {
            HStack(spacing: 10) {
                Label(c.name, systemImage: c.isNumeric ? "number" : "textformat").font(.title2.weight(.semibold))
                if c.name == store.target && store.task != .clustering { Tag(text: "to predict", icon: "scope", color: .accentColor) }
                Spacer()
                if c.name != store.target || store.task == .clustering {
                    let off = store.config.ignored.contains(c.name)
                    Button(off ? "Use Column" : "Ignore Column", systemImage: off ? "eye" : "eye.slash") { if off { store.config.ignored.remove(c.name) } else { store.config.ignored.insert(c.name) } }.help(off ? "Let models use this column again" : "Leave this column out of every model")
                }
            }
            ForEach(c.notes, id: \.self) { Label($0, systemImage: "info.circle").foregroundStyle(.secondary) }
            Card { ColumnBars(profile: c).frame(height: 220) }
            RelationCard(column: c.name).id(c.name)
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 130), spacing: 10)], spacing: 10) {
                Stat(label: "Missing", value: c.missing.formatted()); Stat(label: "Distinct", value: c.distinct.formatted())
                if c.isNumeric {
                    Stat(label: "Mean", value: number(c.mean)); Stat(label: "Std deviation", value: number(c.std)); Stat(label: "Minimum", value: number(c.min)); Stat(label: "Lower quartile", value: number(c.q1))
                    Stat(label: "Median", value: number(c.median)); Stat(label: "Upper quartile", value: number(c.q3)); Stat(label: "Maximum", value: number(c.max)); Stat(label: "Outliers", value: "\(c.outliers)")
                }
            }
        }
    }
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
                    if let s = summary { Label(s, systemImage: "checkmark.circle.fill").symbolRenderingMode(.multicolor) } else { Label("Defaults suit most files. Change only what you need.", systemImage: "lightbulb").foregroundStyle(.secondary) }
                    Spacer()
                }.padding(.horizontal, 14).frame(height: 34).background(.bar)
            }
            .toolbar {
                ToolbarItemGroup(placement: .primaryAction) {
                    Button { store.resetConfig() } label: { Label("Reset", systemImage: "arrow.counterclockwise") }.help("Back to the recommended settings").disabled(store.busy != nil)
                    Button { showing = true } label: { Label("View Result", systemImage: "eye") }.help("Look at the prepared data").disabled(summary == nil)
                    if summary == nil { RunButton(title: "Prepare Data", icon: "wand.and.stars") { store.prepare() } }
                    else { RunButton(title: "Train Models", icon: "arrow.right") { store.section = .train } }
                }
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
        SwiftUI.Section {
            MultiPicker(label: "Columns to ignore", options: inputs, selection: $store.config.ignored)
            if store.task != .clustering {
                LabeledContent("Training share") { HStack { Slider(value: $store.config.trainShare, in: 0.5...0.95, step: 0.05).frame(width: 180); Text(store.config.trainShare.formatted(.percent)).monospacedDigit().frame(width: 44) } }
                if store.task == .classification { Toggle("Keep class shares equal in the holdout split", isOn: $store.config.stratifySplit) }
                EnumPicker(label: "Cross validation", selection: $store.config.foldStrategy)
                if store.config.foldStrategy == .group {
                    Picker("Group column", selection: $store.config.groupColumn) { Text("Choose…").tag(String?.none); ForEach(inputs, id: \.self) { Text($0).tag(Optional($0)) } }
                }
                if store.config.foldStrategy != .group {
                    Toggle("Repeat the folds on small files", isOn: Binding(get: { store.config.repeatBelow > 0 }, set: { store.config.repeatBelow = $0 ? 500 : 0 })).help("With at most 500 training rows, scores average 5 folds repeated 5 times. That is slower but much steadier.")
                }
                IntRow(label: "Folds", value: $store.config.folds, range: 2...20)
            }
            IntRow(label: "Random seed", value: $store.config.seed, range: 0...9999)
        } header: { Label("Columns and validation", systemImage: "checkmark.shield") }
    }
    @ViewBuilder private func cleaning(_ t: EidoCore.Table) -> some View {
        @Bindable var store = store
        SwiftUI.Section {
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
        } header: { Label("Cleaning and scaling", systemImage: "bubbles.and.sparkles") }
    }
    private func list(_ key: WritableKeyPath<PrepConfig, [String]>) -> Binding<Set<String>> { Binding(get: { Set(store.config[keyPath: key]) }, set: { store.config[keyPath: key] = $0.sorted() }) }
    @ViewBuilder private func features(_ t: EidoCore.Table) -> some View {
        @Bindable var store = store
        SwiftUI.Section {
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
        } header: { Label("New features", systemImage: "plus.square.on.square") }
    }
    @ViewBuilder private var selection: some View {
        @Bindable var store = store
        SwiftUI.Section {
            if store.task != .clustering {
                Toggle("Keep only the most useful features", isOn: $store.config.selectFeatures)
                if store.config.selectFeatures { NumberRow(label: "Share of importance to keep", value: $store.config.selectShare) }
            }
            Toggle("Remove highly correlated features", isOn: $store.config.removeMulticollinear)
            if store.config.removeMulticollinear { NumberRow(label: "Correlation limit", value: $store.config.multicollinearThreshold) }
            Toggle("Remove duplicate features (correlation of 1)", isOn: $store.config.removePerfectCollinear)
            EnumPicker(label: "Principal components", selection: $store.config.pca)
            if store.config.pca != .none { NumberRow(label: "Variance share, or a component count", value: $store.config.pcaComponents) }
        } header: { Label("Feature selection", systemImage: "line.3.horizontal.decrease") }
    }
    @ViewBuilder private var unsupervised: some View {
        @Bindable var store = store
        SwiftUI.Section {
            Toggle("Add data clusters as features", isOn: $store.config.clusterFeature)
            if store.config.clusterFeature { IntRow(label: "Clustering iterations", value: $store.config.clusterIterations, range: 1...200) }
            Toggle("Remove outliers from training rows", isOn: $store.config.removeOutliers)
            if store.config.removeOutliers { NumberRow(label: "Share to remove", value: $store.config.outlierShare) }
        } header: { Label("Clusters and outliers", systemImage: "circle.hexagongrid") }
    }
}
private struct PreparedSheet: View {
    @Environment(Store.self) private var store
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("Prepared training data", systemImage: "wand.and.stars").font(.title3.weight(.semibold))
            if let t = table { DataGrid(table: t) }
            HStack { if let t = table { Button("Export…", systemImage: "square.and.arrow.up") { store.export(t, name: "prepared") } }; Spacer(); Button("Done") { dismiss() }.keyboardShortcut(.defaultAction) }
        }.padding(20).frame(width: 860)
    }
    private var table: EidoCore.Table? {
        guard let (X, n) = store.experiment.map({ ($0.Xtrain, $0.prep.featureNames) }) ?? store.study.map({ ($0.X, $0.prep.featureNames) }) else { return nil }
        return EidoCore.Table(columns: n.enumerated().map { Column(name: $1, values: .numeric(X.column($0))) })
    }
}
