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
        let t = store.table!
        return VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 10) { ForEach(Store.TaskKind.allCases) { k in ChoiceTile(title: k.rawValue, text: k.hint, icon: k.icon, selected: store.task == k, disabled: !store.allows(k)) { store.choose(task: k) }.help(store.allows(k) ? k.hint : "\(store.target) holds text, and regression needs a number") } }.fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 18) {
                    if store.task != .clustering {
                        Picker(selection: Binding(get: { store.target }, set: { n in DispatchQueue.main.async { store.choose(target: n) } })) { ForEach(t.names, id: \.self) { n in Label(n, systemImage: t[n]!.isNumeric ? "number" : "tag").tag(n) } } label: { Label("Predict", systemImage: "scope").fontWeight(.semibold).foregroundStyle(Color.target) }.fixedSize()
                            .padding(.horizontal, 10).padding(.vertical, 5).background(Color.target.opacity(0.13), in: RoundedRectangle(cornerRadius: 8))
                    }
                    if let p = store.profile {
                        fact("tablecells", "\(p.rows.formatted()) rows, \(p.columns.count) columns")
                        fact("square.dashed", p.missingCells == 0 ? "No missing cells" : "\(p.missingCells.formatted()) missing cells")
                        fact("doc.on.doc", p.duplicates == 0 ? "No duplicate rows" : "\(p.duplicates.formatted()) duplicate \(p.duplicates == 1 ? "row" : "rows")")
                    }
                }
                if store.task == .clustering && store.config.ignored.contains(store.target) {
                    HStack { Label("\(store.target) is left out, because it looks like an answer and not a trait of the rows.", systemImage: "eye.slash").font(.callout).foregroundStyle(.secondary); Button("Use It Too") { store.config.ignored.remove(store.target) }.controlSize(.small) }
                }
                ChecksPanel()
            }.padding(16)
            Divider()
            PaneHeader(title: store.fileName ?? "Data", icon: "tablecells", note: store.task == .clustering ? nil : "\(store.target) ◎ is the column to predict, shown first") { EmptyView() }
            Divider()
            let goal = store.task == .clustering ? nil : store.target
            DataGrid(table: t.leading(goal.map { [$0] } ?? []), fills: true, target: goal)
        }
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Button { store.section = .explore } label: { Label("Explore", systemImage: "chart.bar.xaxis").labelStyle(.titleAndIcon) }.help("Look at every column")
                PrepareButton()
                TrainButton()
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
                            if store.task != .clustering { SideRow(title: "Related to \(store.target)", icon: "scope", detail: "Each column against it", color: chosen != Self.related ? .target : nil).tag(Self.related) }
                            SideRow(title: "Correlation", icon: "square.grid.3x3.fill", detail: "Every pair of columns").tag(Self.map)
                            SideRow(title: "Data Map", icon: "map", detail: "All rows in one picture").tag(Self.spread)
                            SideRow(title: "Unusual Rows", icon: "exclamationmark.magnifyingglass", detail: "Rows unlike the rest").tag(Self.unusual)
                        }
                    }
                    SwiftUI.Section("Columns") {
                        ForEach(p.columns.filter { search.isEmpty || $0.name.localizedCaseInsensitiveContains(search) }) { c in
                            let goal = c.name == store.target && store.task != .clustering
                            HStack {
                                // On the blue of a selected row the usual white is easier to read.
                                SideRow(title: c.name, icon: goal ? "scope" : c.isNumeric ? "number" : "tag", detail: goal ? "to predict" : c.notes.first ?? (c.missing > 0 ? "\(c.missing) missing" : "\(c.distinct) distinct"), color: goal && chosen != c.name ? .target : nil)
                                Spacer(minLength: 4)
                                ColumnBars(profile: c, axes: false, color: goal ? .target : .series[0]).frame(width: 54, height: 24).allowsHitTesting(false)
                            }.tag(c.name)
                            .contextMenu {
                                if store.config.ignored.contains(c.name) { Button("Use Column", systemImage: "eye") { store.config.ignored.remove(c.name) } }
                                else if c.name != store.target || store.task == .clustering { Button("Ignore Column", systemImage: "eye.slash") { store.config.ignored.insert(c.name) } }
                                if store.task != .clustering && c.name != store.target { Button("Predict This Column", systemImage: "scope") { store.choose(target: c.name) } }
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
            .toolbar { ToolbarItemGroup(placement: .primaryAction) { PrepareButton(); TrainButton() } }
        } else { NeedsData() }
    }
    private func detail(_ c: ColumnProfile) -> some View {
        Group {
            HStack(spacing: 10) {
                Label(c.name, systemImage: c.isNumeric ? "number" : "tag").font(.title2.weight(.semibold))
                if c.name == store.target && store.task != .clustering { Tag(text: "to predict", icon: "scope", color: .target) }
                Spacer()
                if c.name != store.target || store.task == .clustering {
                    let off = store.config.ignored.contains(c.name)
                    Button(off ? "Use Column" : "Ignore Column", systemImage: off ? "eye" : "eye.slash") { if off { store.config.ignored.remove(c.name) } else { store.config.ignored.insert(c.name) } }.help(off ? "Let models use this column again" : "Leave this column out of every model")
                }
            }
            ForEach(c.notes, id: \.self) { Label($0, systemImage: "info.circle").foregroundStyle(.secondary) }
            Card { ColumnBars(profile: c, color: c.name == store.target && store.task != .clustering ? .target : .series[0]).frame(height: 220) }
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
private struct PrepareButton: View {
    @Environment(Store.self) private var store
    var body: some View { Button { store.section = .prepare } label: { Label("Prepare", systemImage: Store.Section.prepare.icon).labelStyle(.titleAndIcon) }.help("Change how the data is cleaned and tested. The recommended settings suit most files") }
}
/// The shortest way from data to models. Preparation runs by itself.
private struct TrainButton: View {
    @Environment(Store.self) private var store
    var body: some View { RunButton(title: store.task == .clustering ? "Find Clusters" : "Train Models", icon: "arrow.right") { store.startTraining() } }
}
struct NeedsData: View {
    @Environment(Store.self) private var store
    var body: some View { EmptyPrompt(title: "No data yet", text: "Open a CSV or Excel file to begin.", icon: "tablecells", action: "Open Data…") { store.openData() } }
}
/// Preparation needs no decision, so it starts by itself when its result is needed.
struct NeedsSetup: View {
    @Environment(Store.self) private var store
    var body: some View {
        if store.table == nil { NeedsData() }
        else if store.busy != nil { ContentUnavailableView { Label("Preparing the data", systemImage: "wand.and.stars") } description: { Text("This uses the settings in Prepare.") } }
        else { EmptyPrompt(title: "The data is not prepared yet", text: "Prepare holds the settings. The recommended ones suit most files.", icon: "slider.horizontal.3", action: "Prepare Now") { store.prepare() } }
    }
}

struct PrepareScreen: View {
    @Environment(Store.self) private var store
    @State private var open = Set<String>()
    @State private var showing = false
    private static let plain = PrepConfig()
    var body: some View {
        if let t = store.table {
            VStack(spacing: 0) {
                Form { main(t); if store.task != .clustering { validation }; if t.columns.contains(where: { !$0.isNumeric }) { categories }; scaling; features; fewer; if store.task != .clustering { extras } }.formStyle(.grouped)
                Divider()
                HStack { status; Spacer() }.padding(.horizontal, 14).frame(height: 34).background(.bar)
            }
            .toolbar {
                ToolbarItemGroup(placement: .primaryAction) {
                    Button { store.resetConfig() } label: { Label("Reset", systemImage: "arrow.counterclockwise") }.help("Back to the recommended settings. Ignored columns stay ignored").disabled(store.busy != nil)
                    Button { store.whenPrepared { showing = true } } label: { Label("Preview", systemImage: "eye") }.help("Look at the data as the models will see it").disabled(store.busy != nil)
                    RunButton(title: store.task == .clustering ? "Find Clusters" : "Train Models", icon: "arrow.right") { store.startTraining() }
                }
            }
            .sheet(isPresented: $showing) { PreparedSheet() }
        } else { NeedsData() }
    }
    @ViewBuilder private var status: some View {
        if store.isPrepared, let s = summary { Label(s, systemImage: "checkmark.circle.fill").symbolRenderingMode(.multicolor) }
        else if store.stale { Label("Settings changed. The next training run uses them, and models you already trained stay.", systemImage: "arrow.triangle.2.circlepath").foregroundStyle(.secondary) }
        else { Label("Nothing here is required. The recommended settings suit most files.", systemImage: "lightbulb").foregroundStyle(.secondary) }
    }
    private var summary: String? {
        if let e = store.experiment { return "\(e.Xtrain.rows.formatted()) training rows, \(e.testRows.count.formatted()) test rows, \(e.Xtrain.cols) features" }
        if let s = store.study { return "\(s.X.rows.formatted()) rows, \(s.X.cols) features" }
        return nil
    }
    private var inputs: [String] { store.table!.names.filter { store.task == .clustering || $0 != store.target } }
    private var numeric: [String] { inputs.filter { store.table![$0]!.isNumeric && !store.config.ignored.contains($0) } }
    private func list(_ key: WritableKeyPath<PrepConfig, [String]>) -> Binding<Set<String>> { Binding(get: { Set(store.config[keyPath: key]) }, set: { store.config[keyPath: key] = $0.sorted() }) }

    /// What most people may want to change stays open.
    @ViewBuilder private func main(_ t: EidoCore.Table) -> some View {
        @Bindable var store = store
        SwiftUI.Section {
            MultiPicker(label: "Columns to ignore", options: inputs, selection: $store.config.ignored, none: "None")
            if store.task != .clustering {
                ShareRow(label: "Rows kept aside for the final test", value: Binding(get: { 1 - store.config.trainShare }, set: { store.config.trainShare = ((1 - $0) * 100).rounded() / 100 }), range: 0.05...0.5)
                Picker("Keep rows together by", selection: Binding(get: { store.config.foldStrategy == .group ? store.config.groupColumn : nil }, set: { group($0) })) {
                    Text("Nothing, rows are independent").tag(String?.none)
                    ForEach(inputs, id: \.self) { Text($0).tag(Optional($0)) }
                }.help("For rows that belong together, such as several measurements of one person or batch. Models are then tested on groups they have never seen")
            }
            if numeric.contains(where: { t[$0]!.missing > 0 }) { EnumPicker(label: "Fill missing numbers with", selection: $store.config.numericImputation) }
            if store.task == .classification { Toggle("Balance the classes (SMOTE)", isOn: $store.config.fixImbalance).help("Invents training rows for the rarer classes. Test rows stay as they are") }
        } header: { Label("Basics", systemImage: "checkmark.shield") }
    }
    private func group(_ name: String?) {
        store.config.groupColumn = name
        store.config.foldStrategy = name != nil ? .group : (store.task == .classification ? .stratified : .kfold)
    }
    /// A closed group of rarer settings that says how many of them were changed.
    private func part<C: View>(_ title: String, _ icon: String, changed: [Bool], @ViewBuilder _ content: @escaping () -> C) -> some View {
        let n = changed.filter { $0 }.count
        return SwiftUI.Section {
            DisclosureGroup(isExpanded: Binding(get: { open.contains(title) }, set: { if $0 { open.insert(title) } else { open.remove(title) } })) { content() } label: {
                HStack { Label(title, systemImage: icon); Spacer(); if n > 0 { Tag(text: "\(n) changed", color: .accentColor) } }
                    .contentShape(Rectangle()).onTapGesture { if open.contains(title) { open.remove(title) } else { open.insert(title) } }
            }
        }
    }
    private var validation: some View {
        @Bindable var store = store
        let c = store.config, d = Store.defaults
        return part("Validation", "checkmark.seal", changed: [c.folds != d.folds, c.repeatBelow != d.repeatBelow, c.seed != d.seed]) {
            Picker("Cross-validation folds", selection: $store.config.folds) { Text("Automatic").tag(0); ForEach([3, 5, 10, 20], id: \.self) { Text("\($0)").tag($0) } }.help("Automatic takes 10 folds, 5 above 5,000 training rows and 3 above 100,000")
            if c.foldStrategy != .group {
                if store.task == .regression { Toggle("Spread low and high targets evenly over the folds", isOn: Binding(get: { store.config.foldStrategy == .stratified }, set: { store.config.foldStrategy = $0 ? .stratified : .kfold })) }
                Toggle("Repeat the folds on small files", isOn: Binding(get: { store.config.repeatBelow > 0 }, set: { store.config.repeatBelow = $0 ? 500 : 0 })).help("With at most 500 training rows, scores average 5 folds repeated 5 times. That is slower but much steadier.")
            }
            IntRow(label: "Random seed", value: $store.config.seed, range: 0...9999)
        }
    }
    private var categories: some View {
        @Bindable var store = store
        let c = store.config, d = Self.plain
        return part("Categories", "tag", changed: [c.categoricalImputation != d.categoricalImputation, c.unknownLevels != d.unknownLevels, c.combineRare, c.ignoreLowVariance]) {
            EnumPicker(label: "Fill missing categories with", selection: $store.config.categoricalImputation)
            EnumPicker(label: "Treat unseen categories as", selection: $store.config.unknownLevels)
            Toggle("Combine rare categories", isOn: $store.config.combineRare)
            if c.combineRare { ShareRow(label: "Rare means below this share", value: $store.config.rareThreshold, range: 0.01...0.3, step: 0.01) }
            Toggle("Drop columns that almost always hold the same category", isOn: $store.config.ignoreLowVariance)
        }
    }
    private var scaling: some View {
        @Bindable var store = store
        let c = store.config, d = Self.plain
        return part("Numbers", "number", changed: [c.missingIndicators, c.normalization != d.normalization, c.transformation != d.transformation, store.task == .regression && c.targetTransform != d.targetTransform]) {
            Toggle("Add a column that marks missing values", isOn: $store.config.missingIndicators)
            EnumPicker(label: "Scale", selection: $store.config.normalization).help("Models that need scaled numbers already scale them, so this rarely changes a score")
            EnumPicker(label: "Make distributions more even", selection: $store.config.transformation)
            if store.task == .regression { EnumPicker(label: "Transform the target", selection: $store.config.targetTransform).help("Can help when most targets are small and a few are very large") }
        }
    }
    private var features: some View {
        @Bindable var store = store
        let c = store.config, guided = store.task != .clustering
        return part("New features", "plus.square.on.square", changed: [guided && c.interactions, guided && c.ratios, guided && c.polynomial, guided && c.trigonometry, !c.groupFeatures.isEmpty, !c.binFeatures.isEmpty]) {
            if guided {
                Toggle("Multiply pairs of columns", isOn: $store.config.interactions)
                Toggle("Divide pairs of columns", isOn: $store.config.ratios)
                if c.interactions || c.ratios { ShareRow(label: "Pairs to keep, most useful first", value: $store.config.interactionKeep) }
                Toggle("Polynomial combinations", isOn: $store.config.polynomial)
                if c.polynomial { IntRow(label: "Degree", value: $store.config.polynomialDegree, range: 2...4) }
                Toggle("Sine, cosine and tangent", isOn: $store.config.trigonometry)
                if c.polynomial || c.trigonometry { ShareRow(label: "Of these to keep, most useful first", value: $store.config.polynomialKeep) }
            }
            MultiPicker(label: "Summarize related columns together", options: numeric, selection: list(\.groupFeatures))
            MultiPicker(label: "Split into bins", options: numeric, selection: list(\.binFeatures))
        }
    }
    private var fewer: some View {
        @Bindable var store = store
        let c = store.config, guided = store.task != .clustering
        return part("Fewer features", "line.3.horizontal.decrease", changed: [guided && c.selectFeatures, c.removeMulticollinear, c.removePerfectCollinear, c.pca != .none]) {
            if guided {
                Toggle("Keep only the most useful features", isOn: $store.config.selectFeatures)
                if c.selectFeatures { ShareRow(label: "Importance to keep", value: $store.config.selectShare, range: 0.1...1) }
            }
            Toggle("Remove highly correlated features", isOn: $store.config.removeMulticollinear)
            if c.removeMulticollinear { ShareRow(label: "Correlation limit", value: $store.config.multicollinearThreshold, range: 0.5...0.99, step: 0.01) }
            else { Toggle("Remove exact copies of features", isOn: $store.config.removePerfectCollinear) }
            // Incremental gives the same result as linear, so it is not offered twice.
            Picker("Replace with principal components", selection: $store.config.pca) { ForEach([PCAMethod.none, .linear, .kernel], id: \.self) { Text($0.rawValue).tag($0) } }
            if c.pca != .none { NumberRow(label: "Share of variance, or number of components", value: $store.config.pcaComponents) }
        }
    }
    private var extras: some View {
        @Bindable var store = store
        let c = store.config
        return part("Clusters and outliers", "circle.hexagongrid", changed: [c.clusterFeature, c.removeOutliers]) {
            Toggle("Add data clusters as features", isOn: $store.config.clusterFeature)
            if c.clusterFeature { IntRow(label: "Clustering iterations", value: $store.config.clusterIterations, range: 1...200) }
            Toggle("Remove outliers from training rows", isOn: $store.config.removeOutliers)
            if c.removeOutliers { ShareRow(label: "Rows to remove", value: $store.config.outlierShare, range: 0.01...0.3, step: 0.01) }
        }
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
