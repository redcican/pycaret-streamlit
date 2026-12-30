import SwiftUI
import Charts
import EidoCore

struct TrainScreen: View {
    @Environment(Store.self) private var store
    var body: some View { if let e = store.experiment { TrainBody(e: e) } else { NeedsSetup().onAppear { store.prepareQuietly() } } }
}
struct MetricPicker: View {
    let metrics: [Metric]
    @Binding var selection: String
    var label = "Rank by"
    var body: some View { Picker(label, selection: $selection) { ForEach(metrics) { Text($0.id).tag($0.id) } } }
}
struct AlgorithmPicker: View {
    let e: Experiment
    @Binding var id: String
    var label = "Model"
    var body: some View {
        Picker(label, selection: $id) {
            ForEach(Algorithm.Family.allCases, id: \.self) { f in
                SwiftUI.Section(f.rawValue) { ForEach(Catalog.algorithms(for: e.objective).filter { $0.family == f }) { Label($0.name, systemImage: f.icon).tag($0.id) } }
            }
        }
    }
}
extension Algorithm.Family {
    var icon: String {
        switch self {
        case .linear: return "line.diagonal"
        case .boosting: return "bolt"
        case .trees: return "tree"
        case .kernel: return "circle.dashed"
        case .neighbors: return "person.2"
        case .bayesian: return "percent"
        case .neural: return "brain"
        }
    }
}
extension Recipe {
    func icon(_ o: Objective) -> String {
        switch self {
        case .single(let id, _): return Catalog.find(id, o)?.family.icon ?? "cube"
        case .bagging, .boosting: return "square.on.square"
        case .blend: return "drop.halffull"
        case .stack: return "square.stack.3d.up"
        }
    }
}

/// Results fill the window, options sit in the inspector and the main action is in the toolbar.
private struct TrainBody: View {
    @Environment(Store.self) private var store
    let e: Experiment
    @State private var lower: CGFloat = 230
    var body: some View {
        @Bindable var store = store
        VStack(spacing: 0) {
            TabBar(items: TrainOptions.Mode.allCases.map { ($0, $0.rawValue, $0.icon) }, selection: $store.options.mode)
            Fit { panes }
        }
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                RunButton(title: action, disabled: blocked, action: run)
                InspectorButton()
            }
        }
        .inspector(isPresented: $store.inspector) { TrainInspector(e: e).inspectorColumnWidth(min: 270, ideal: 300, max: 400) }
        .onChange(of: store.demoTab) { if (20..<24).contains(store.demoTab) { store.options.mode = TrainOptions.Mode.allCases[store.demoTab - 20] } }
    }
    private var panes: some View {
        Group {
            if store.options.mode == .compare || store.options.mode == .tune {
                StackedPanes(lower: $lower) { if store.options.mode == .compare { ComparePane(e: e) } else { TunePane(e: e) } } bottom: { TrainedPane(e: e) }
            } else { TrainedPane(e: e) }
        }
    }
    private var action: String { switch store.options.mode { case .compare: return "Compare Models"; case .single, .ensemble: return "Train"; case .tune: return "Tune" } }
    private var blocked: Bool {
        let o = store.options
        switch o.mode {
        case .tune: return Catalog.find(o.tuneID, e.objective)?.space.isEmpty ?? true
        case .ensemble: return (o.kind == .blend || o.kind == .stack) && o.layer.isEmpty
        default: return false
        }
    }
    private func run() { store.runTraining() }
}
extension Store {
    /// Prepares the data when a screen needs it and nothing else is going on.
    func prepareQuietly() { if table != nil && busy == nil && !isPrepared { prepare() } }
}
extension Store {
    /// Starts whatever the Train inspector is set to.
    func runTraining() { whenPrepared { [self] in runPrepared() } }
    private func runPrepared() {
        guard let e = experiment else { return }
        let o = options
        func usable(_ id: String, _ fallback: String) -> String { Catalog.find(id, e.objective) == nil ? fallback : id }
        switch o.mode {
        case .compare:
            let all = Set(Catalog.algorithms(for: e.objective).map(\.id)), chosen = o.chosen.intersection(all)
            compare(chosen.isEmpty ? all : chosen, folds: nil, crossValidation: true, metric: rankMetric)
        case .single: train(.single(usable(o.id, "lightgbm"), o.params))
        case .tune: var q = o.tune; q.metric = rankMetric; q.folds = min(5, e.scheme.folds); tune(usable(o.tuneID, "lightgbm"), options: q)
        case .ensemble:
            let rs = o.layer.sorted().compactMap { layerRecipe($0) }
            switch o.kind {
            case .bagging: train(.bagging(.single(usable(o.base, "dt"), [:]), count: o.count))
            case .boosting: train(.boosting(.single(usable(o.base, "dt"), [:]), count: o.count))
            case .blend: train(.blend(rs, weights: rs.map { _ in 1 }))
            case .stack: train(.stack(rs, meta: .single(usable(o.meta, "lr"), [:]), passthrough: o.pass))
            }
        }
    }
    /// Ensembles can use models with default settings and models trained here, such as tuned ones.
    func layerRecipe(_ id: String) -> Recipe? {
        if let m = models.first(where: { $0.id.uuidString == id }) { return m.model.recipe }
        return objective.flatMap { Catalog.find(id, $0) }.map { .single($0.id, [:]) }
    }
}

// MARK: - Options

private struct TrainInspector: View {
    @Environment(Store.self) private var store
    let e: Experiment
    var body: some View {
        Form {
            switch store.options.mode {
            case .compare: compare
            case .single: single
            case .tune: tune
            case .ensemble: ensemble
            }
            SwiftUI.Section {
                Label(scheme, systemImage: "checkmark.shield").font(.caption).foregroundStyle(.secondary)
                if store.stale { Label("Settings in Prepare changed. The next run uses them.", systemImage: "arrow.triangle.2.circlepath").font(.caption).foregroundStyle(.secondary) }
            }
        }.formStyle(.grouped)
    }
    private var scheme: String {
        let s = e.scheme
        return s.repeats > 1 ? "This is a small file, so scores average \(s.folds) folds repeated \(s.repeats) times." : "Scores average \(s.folds) folds. You can change this in Prepare, under Validation."
    }
    private var all: [Algorithm] { Catalog.algorithms(for: e.objective) }
    private var metric: Binding<String> { Binding(get: { store.rankMetric.id }, set: { store.options.metric = $0 }) }
    @ViewBuilder private var compare: some View {
        @Bindable var store = store
        SwiftUI.Section {
            MultiPicker(label: "Models", options: all.map(\.id), selection: $store.options.chosen, names: { id in all.first { $0.id == id }?.name ?? id }, none: "All \(all.count)")
            MetricPicker(metrics: e.metrics, selection: metric)
            if let u = store.uneven { Text("One class holds \(u.formatted(.percent.precision(.fractionLength(0)))) of the rows. Accuracy would reward always guessing it, so AUC is the better judge here.").font(.caption).foregroundStyle(.secondary) }
        } header: { Label("Compare", systemImage: "list.number") } footer: { Text("Every model gets the same folds. The best one is then trained for use. Double-click any other to use it instead.").font(.caption).foregroundStyle(.secondary) }
        SwiftUI.Section {
            Button { store.autoBlend(store.rankMetric) } label: { Label("Build Best Blend", systemImage: "drop.halffull").frame(maxWidth: .infinity) }.controlSize(.large).disabled(!store.canBlend)
        } footer: { Text("Mixes the compared and tuned models. It picks the mix that predicts held-out folds best, then scores it on new folds.").font(.caption).foregroundStyle(.secondary) }
    }
    @ViewBuilder private var single: some View {
        @Bindable var store = store
        if let a = Catalog.find(store.options.id, e.objective) ?? all.first {
            SwiftUI.Section { AlgorithmPicker(e: e, id: Binding(get: { a.id }, set: { store.options.id = $0; store.options.params = [:] })) } header: { Label("Model", systemImage: "cube") }
            if !a.space.isEmpty {
                SwiftUI.Section {
                    ForEach(a.space) { s in ParamRow(spec: s, value: Binding(get: { store.options.params[s.id] ?? a.defaults[s.id] ?? s.range.lowerBound }, set: { store.options.params[s.id] = $0 })) }
                } header: {
                    HStack { Label("Settings", systemImage: "slider.horizontal.3"); Spacer(); Button { store.options.params = [:] } label: { Label("Reset", systemImage: "arrow.counterclockwise") }.buttonStyle(IconStyle()).help("Back to the defaults").disabled(store.options.params.isEmpty) }
                }
            }
        }
    }
    @ViewBuilder private var tune: some View {
        @Bindable var store = store
        SwiftUI.Section {
            AlgorithmPicker(e: e, id: $store.options.tuneID)
            MetricPicker(metrics: e.metrics, selection: metric, label: "Optimize")
        } header: { Label("Tune", systemImage: "dial.medium") }
        SwiftUI.Section {
            EnumPicker(label: "Method", selection: $store.options.tune.search)
            IntRow(label: "Trials", value: $store.options.tune.iterations, range: 5...300)
        } header: { Label("Search", systemImage: "magnifyingglass") } footer: { Text("Bayesian search learns from earlier trials and usually needs the fewest. Weak trials stop early. The winner is scored again on new folds, and the default stays if it does better there. With more than \(Experiment.searchRows.formatted()) rows in a fold, trials use a random part of them.").font(.caption).foregroundStyle(.secondary) }
    }
    @ViewBuilder private var ensemble: some View {
        @Bindable var store = store
        SwiftUI.Section {
            EnumPicker(label: "Type", selection: $store.options.kind)
            if store.options.kind == .bagging || store.options.kind == .boosting {
                AlgorithmPicker(e: e, id: $store.options.base, label: "Base model")
                IntRow(label: "Copies", value: $store.options.count, range: 2...100)
            } else {
                MultiPicker(label: store.options.kind == .blend ? "Models" : "First layer", options: store.models.filter { $0.experiment === store.experiment }.map(\.id.uuidString) + all.map(\.id), selection: $store.options.layer,
                            names: { id in store.models.first { $0.id.uuidString == id }.map { "★ " + $0.model.name } ?? all.first { $0.id == id }?.name ?? id })
                if store.options.kind == .stack { AlgorithmPicker(e: e, id: $store.options.meta, label: "Final model"); Toggle("Final model sees the original features", isOn: $store.options.pass) }
            }
        } header: { Label("Ensemble", systemImage: "square.stack.3d.up") } footer: { Text(note).font(.caption).foregroundStyle(.secondary) }
    }
    private var note: String {
        switch store.options.kind {
        case .bagging: return "Trains copies on random samples and averages them, which steadies unstable models."
        case .boosting: return "Trains copies in sequence, each focusing on what the last ones got wrong."
        case .blend: return "Averages the predictions of different models. ★ marks models you trained."
        case .stack: return "A final model learns how to combine the first layer. ★ marks models you trained."
        }
    }
}
private struct ParamRow: View {
    let spec: ParamSpec
    @Binding var value: Double
    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack { Text(spec.label); Spacer(); Text(value == 0 && spec.endsOpen ? "no limit" : (value == 0 && spec.id == "max_features" ? "auto" : number(value))).monospacedDigit().foregroundStyle(.secondary) }
            Slider(value: Binding(get: { spec.toUnit(value) }, set: { value = spec.fromUnit($0) }), in: 0...1).labelsHidden().controlSize(.small)
        }
    }
}

// MARK: - Comparison

private struct RankedRow: Identifiable {
    let row: LeaderboardRow
    let rank: Int?              // nil for guessing and for failed models
    let tied: Bool
    var id: String { row.id }
    var isGuess: Bool { row.id == RankedRow.guess }
    static let guess = "guess"
}
/// Sorts by a metric, best first, or by name or time.
private struct RankSort: SortComparator, Hashable {
    var key: String
    var higherIsBetter = false
    var order = SortOrder.forward
    func compare(_ a: RankedRow, _ b: RankedRow) -> ComparisonResult {
        if key == "name" { let r = a.row.name.localizedStandardCompare(b.row.name); return order == .forward ? r : (r == .orderedAscending ? .orderedDescending : (r == .orderedDescending ? .orderedAscending : r)) }
        let x = key == "time" ? a.row.result?.seconds : a.row.result?.mean[key], y = key == "time" ? b.row.result?.seconds : b.row.result?.mean[key]
        // Rows without a value stay at the bottom in both directions.
        guard let x, x.isFinite else { return y?.isFinite == true ? .orderedDescending : .orderedSame }
        guard let y, y.isFinite else { return .orderedAscending }
        if x == y { return .orderedSame }
        return ((x < y) != higherIsBetter) == (order == .forward) ? .orderedAscending : .orderedDescending
    }
}
private struct ComparePane: View {
    @Environment(Store.self) private var store
    let e: Experiment
    @State private var selection: String?
    @State private var sort: [RankSort] = []
    var body: some View {
        VStack(spacing: 0) {
            PaneHeader(title: "Leaderboard", icon: "trophy", note: note) {
                if !store.leaderboard.isEmpty {
                    Button { use(selection) } label: { Label("Use Model", systemImage: "plus.circle") }.disabled(!usable(selection)).help("Train the selected model for Analyze, Predict and Inverse Design")
                    Button { tune(selection) } label: { Label("Tune", systemImage: "dial.medium") }.disabled(!usable(selection)).help("Search for better settings of the selected model")
                }
            }
            Divider()
            if store.leaderboard.isEmpty {
                EmptyPrompt(title: store.busy == nil ? "Compare models" : "Comparing", text: "Trains every model on the same folds and ranks them, with guessing as the yardstick.", icon: "list.number", action: store.busy == nil ? "Compare Models" : nil) { store.runTraining() }
                    .frame(maxHeight: .infinity)
            } else { table }
        }
        .onChange(of: store.rankMetric) { sort = [] }
    }
    private var note: String? {
        if store.stale { return "From earlier settings" }
        let tied = ranked.filter { $0.tied }.count
        return tied > 0 ? "\(tied) tied with the best" : nil
    }
    private var ranked: [RankedRow] {
        let m = store.rankMetric
        let s = store.leaderboard.sorted { m.isBetter($0.result?.mean[m.id] ?? .nan, than: $1.result?.mean[m.id] ?? .nan) }, best = s.first?.result
        var out = s.enumerated().map { i, r in RankedRow(row: r, rank: r.result == nil ? nil : i + 1, tied: i > 0 && best != nil && r.result?.tied(with: best!, on: m) == true) }
        if let b = store.baseline {
            let guess = RankedRow(row: LeaderboardRow(id: RankedRow.guess, name: e.objective.isClassification ? "Guess: class shares" : "Guess: the average", recipe: .single("", [:]), result: b, failure: nil), rank: nil, tied: false)
            out.insert(guess, at: out.firstIndex { !m.isBetter($0.row.result?.mean[m.id] ?? .nan, than: b.mean[m.id] ?? .nan) } ?? out.count)
        }
        return out
    }
    private var table: some View {
        let rows = sort.isEmpty ? ranked : ranked.sorted(using: sort), main = store.rankMetric
        return SwiftUI.Table(rows, selection: $selection, sortOrder: $sort) {
            TableColumn("Model", sortUsing: RankSort(key: "name")) { r in name(r) }.width(min: 240, ideal: 270)
            TableColumnForEach(e.metrics) { m in
                TableColumn(m.id, sortUsing: RankSort(key: m.id, higherIsBetter: m.higherIsBetter)) { r in
                    Text(short(r.row.result?.mean[m.id])).monospacedDigit().fontWeight(m == main && !r.isGuess ? .semibold : .regular).foregroundStyle(r.isGuess ? .secondary : .primary)
                        .help("\(number(r.row.result?.mean[m.id])) ± \(short(r.row.result?.std[m.id], 2)) across folds")
                }.width(min: 68, ideal: 74)
            }
            TableColumn("Seconds", sortUsing: RankSort(key: "time")) { r in Text(r.isGuess ? "" : String(format: "%.2f", r.row.result?.seconds ?? 0)).monospacedDigit().foregroundStyle(.secondary) }.width(min: 54, ideal: 64)
        }
        .contextMenu(forSelectionType: String.self) { ids in
            Button("Use Model", systemImage: "plus.circle") { use(ids.first) }.disabled(!usable(ids.first))
            Button("Tune…", systemImage: "dial.medium") { tune(ids.first) }.disabled(!usable(ids.first))
        } primaryAction: { use($0.first) }
    }
    private func name(_ r: RankedRow) -> some View {
        HStack(spacing: 7) {
            Group { if r.rank == 1 { Image(systemName: "trophy.fill").foregroundStyle(Color.warning) } else { Text(r.rank.map(String.init) ?? "").foregroundStyle(.secondary).monospacedDigit() } }.frame(width: 22)
            Image(systemName: r.isGuess ? "die.face.5" : r.row.recipe.icon(e.objective)).foregroundStyle(.secondary).frame(width: 18)
            Text(r.row.name).fontWeight(r.rank == 1 ? .semibold : .regular).foregroundStyle(r.isGuess ? .secondary : .primary).lineLimit(1)
            if r.tied { Image(systemName: "equal.circle").foregroundStyle(.secondary).help("The difference to the best model could be chance") }
            if let f = r.row.failure { Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Color.warning).help(f) }
        }
    }
    private func row(_ id: String?) -> LeaderboardRow? { store.leaderboard.first { $0.id == id } }
    private func usable(_ id: String?) -> Bool { store.busy == nil && !store.stale && row(id)?.result != nil }
    private func use(_ id: String?) { if usable(id), let r = row(id) { store.use(r) } }
    private func tune(_ id: String?) { if usable(id), let id { store.options.tuneID = id; store.options.mode = .tune; store.inspector = true } }
}
private struct TunePane: View {
    @Environment(Store.self) private var store
    let e: Experiment
    var body: some View {
        let ok = store.trials.filter { $0.score.isFinite }
        VStack(spacing: 0) {
            PaneHeader(title: "Trials", icon: "chart.dots.scatter", note: store.trials.isEmpty ? nil : "\(store.trials.count) tried, trial 0 is the default") { EmptyView() }
            Divider()
            if ok.isEmpty {
                EmptyPrompt(title: "Tune a model", text: "Choose a model in the inspector, then search for better settings.", icon: "dial.medium", action: store.busy == nil ? "Start Tuning" : nil) { store.runTraining() }.frame(maxHeight: .infinity)
            } else { ScrollView { PointChart(points: ok.map { CurvePoint($0) }, style: .scatter, x: "Trial", y: store.trialMetric, height: 300).padding(16) } }
        }
    }
}
extension CurvePoint {
    init(_ t: TrialRecord) { self.init(id: t.id, x: Double(t.id), y: t.score, band: t.std, series: t.pruned ? "Stopped early" : "Completed") }
}

// MARK: - Trained models

private struct TrainedPane: View {
    @Environment(Store.self) private var store
    let e: Experiment
    @State private var renaming: UUID?
    @State private var text = ""
    var body: some View {
        @Bindable var store = store
        VStack(spacing: 0) {
            PaneHeader(title: "Trained Models", icon: "cube", note: store.models.isEmpty ? nil : "Scored on test rows") {
                if store.current != nil {
                    Button { store.section = .analyze } label: { Label("Analyze", systemImage: "chart.xyaxis.line") }.help("Check and explain the selected model")
                    Button { store.section = .predict } label: { Label("Predict", systemImage: "sparkles") }.help("Use the selected model on new rows")
                    Button { store.saveModel(finalize: false) } label: { Label("Save", systemImage: "square.and.arrow.down") }.buttonStyle(IconStyle()).help("Save the selected model")
                    Button { if let id = store.currentID { store.remove(id) } } label: { Label("Delete", systemImage: "trash") }.buttonStyle(IconStyle()).help("Remove the selected model from the list").disabled(store.busy != nil)
                }
            }
            Divider()
            if store.models.isEmpty && store.busy != nil { Color.clear.frame(maxHeight: .infinity) }     // the progress bar stands here
            else if store.models.isEmpty {
                EmptyPrompt(title: "No trained models yet", text: empty, icon: "cube").frame(maxHeight: .infinity)
            } else {
                SwiftUI.Table(store.models, selection: $store.currentID) {
                    TableColumn("Model") { m in
                        HStack(spacing: 7) {
                            Image(systemName: store.currentID == m.id ? "checkmark.circle.fill" : m.model.recipe.icon(m.model.objective)).foregroundStyle(store.currentID == m.id ? Color.accentColor : .secondary).frame(width: 20)
                            Text(m.model.name).lineLimit(1).truncationMode(.middle).help(m.model.name)
                            if m.opened { Tag(text: "opened", icon: "folder") }
                            else if m.experiment !== store.experiment { Image(systemName: "clock.arrow.circlepath").foregroundStyle(.secondary).help("Trained before you changed the settings in Prepare. Compare its test scores with care if you changed which rows are kept aside") }
                        }
                    }.width(min: 160, ideal: 270)
                    TableColumnForEach(Array(e.metrics.prefix(4))) { k in
                        TableColumn(k.id) { (m: ModelEntry) in Text(short(m.model.testScores[k.id])).monospacedDigit().help(m.model.cvScores[k.id].map { "Cross validation: \(number($0))" } ?? "Not cross-validated") }.width(min: 66, ideal: 74)
                    }
                }
                .contextMenu(forSelectionType: UUID.self) { ids in
                    if let id = ids.first {
                        Button("Analyze", systemImage: "chart.xyaxis.line") { store.currentID = id; store.section = .analyze }
                        Button("Predict", systemImage: "sparkles") { store.currentID = id; store.section = .predict }
                        Divider()
                        Button("Rename…", systemImage: "pencil") { text = store.models.first { $0.id == id }?.model.name ?? ""; renaming = id }
                        Button("Save…", systemImage: "square.and.arrow.down") { store.currentID = id; store.saveModel(finalize: false) }
                        Button("Delete", systemImage: "trash", role: .destructive) { store.remove(id) }.disabled(store.busy != nil)
                    }
                } primaryAction: { if let id = $0.first { store.currentID = id; store.section = .analyze } }
            }
        }
        .alert("Rename Model", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
            TextField("Name", text: $text)
            Button("Cancel", role: .cancel) { renaming = nil }
            Button("Rename") { if let id = renaming { store.rename(id, text) }; renaming = nil }
        }
    }
    private var empty: String {
        switch store.options.mode {
        case .compare: return "The best model appears here when comparing ends."
        case .tune: return "The best settings appear here when tuning ends."
        default: return "Set the options on the right, then choose Train."
        }
    }
}

struct ClusterTrainScreen: View {
    @Environment(Store.self) private var store
    @State private var id = "kmeans"
    @State private var k = 4
    @State private var top = 10
    @State private var supervised = false
    @State private var target = ""
    @State private var classify = false
    @State private var estimator = "lr"
    @State private var metric = ""
    @State private var folds = 5
    var body: some View {
        if let s = store.study {
            let a = ClusterAlgorithm.all.first { $0.id == id }!
            Screen {
                if let c = store.clusters {
                    HStack(spacing: 12) {
                        Stat(label: "Clusters", value: "\(c.model.clusterCount)", detail: c.name, icon: "circle.hexagongrid")
                        ForEach(["Silhouette", "Calinski-Harabasz", "Davies-Bouldin"], id: \.self) { Stat(label: $0, value: number(c.scores[$0]), detail: $0 == "Davies-Bouldin" ? "lower is better" : "higher is better") }
                    }.fixedSize(horizontal: false, vertical: true)
                    HStack { Button("Analyze", systemImage: "chart.xyaxis.line") { store.section = .analyze }; Button("Assign New Rows", systemImage: "sparkles") { store.section = .predict } }
                }
                Card("Method", note: a.needsCount ? "Choose the number of clusters on the right." : "This method decides the number of clusters itself.") {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 230), spacing: 10)], spacing: 10) {
                        ForEach(ClusterAlgorithm.all) { m in ChoiceTile(title: m.name, text: hint(m.id), icon: icon(m.id), selected: id == m.id) { id = m.id } }
                    }
                }
                if a.needsCount && !store.clusterTuning.isEmpty { tuningChart }
            }
            .onChange(of: store.clusters?.created) { if let c = store.clusters, a.needsCount { k = c.model.clusterCount } }
            .toolbar { ToolbarItemGroup(placement: .primaryAction) { RunButton(title: "Find Clusters") { store.whenPrepared { store.cluster(id, k: k) } }; InspectorButton() } }
            .inspector(isPresented: Bindable(store).inspector) {
                Form {
                    if a.needsCount { SwiftUI.Section { IntRow(label: "Clusters", value: $k, range: 1...50) } header: { Label(a.name, systemImage: icon(id)) }; tuning(s) }
                    else { Label("This method has nothing to set.", systemImage: "checkmark.circle").foregroundStyle(.secondary) }
                }.formStyle(.grouped).inspectorColumnWidth(min: 270, ideal: 300, max: 400)
            }
        } else { NeedsSetup().onAppear { store.prepareQuietly() } }
    }
    private var goal: Objective { classify ? .classification(classes: 2) : .regression }
    private var judge: Metric { let ms = Metric.all(for: goal); return ms.first { $0.id == metric } ?? ms[0] }
    @ViewBuilder private func tuning(_ s: ClusterStudy) -> some View {
        SwiftUI.Section {
            IntRow(label: "Try up to", value: $top, range: 3...30)
            Toggle("Judge by a known column", isOn: $supervised)
            if supervised {
                Picker("Column", selection: $target) { Text("Choose…").tag(""); ForEach(s.table.names, id: \.self) { Text($0).tag($0) } }
                Toggle("Holds categories", isOn: $classify)
                Picker("Model", selection: $estimator) { ForEach(Catalog.algorithms(for: goal)) { Text($0.name).tag($0.id) } }
                MetricPicker(metrics: Metric.all(for: goal), selection: Binding(get: { judge.id }, set: { metric = $0 }), label: "Metric")
                IntRow(label: "Folds", value: $folds, range: 2...10)
            }
            Button {
                let est = Catalog.find(estimator, goal) == nil ? "lr" : estimator
                store.tuneClusters(id, range: 2...top, supervised: supervised ? (target, classify, est, judge) : nil, folds: folds)
            } label: { Label("Find Best Count", systemImage: "wand.and.stars").frame(maxWidth: .infinity) }.controlSize(.large).disabled((supervised && target.isEmpty) || store.busy != nil)
        } header: { Label("Choose the count for me", systemImage: "wand.and.stars") } footer: {
            Text(supervised ? "Scores each count by how much the clusters help predict the column. That column is left out of the clusters." : "Scores each count by how well separated the clusters are (silhouette).").font(.caption).foregroundStyle(.secondary)
        }
    }
    private var tuningChart: some View {
        Card("Score for each number of clusters") {
            PointChart(points: store.clusterTuning.filter { $0.score.isFinite }.map { CurvePoint(id: $0.k, x: Double($0.k), y: $0.score, band: 0, series: "Score") }, x: "Clusters", y: supervised ? judge.id : "Silhouette", height: 240)
        }
    }
    private func icon(_ id: String) -> String {
        ["kmeans": "circle.hexagongrid", "gmm": "circle.circle", "ap": "envelope", "meanshift": "arrow.down.right.and.arrow.up.left", "sc": "point.3.connected.trianglepath.dotted",
         "hclust": "list.bullet.indent", "dbscan": "circle.dotted", "optics": "mountain.2", "birch": "leaf", "kmodes": "square.grid.3x3"][id] ?? "circle.hexagongrid"
    }
    private func hint(_ id: String) -> String {
        ["kmeans": "Fast, for round groups", "gmm": "Groups may overlap", "ap": "Picks typical rows as centers", "meanshift": "Follows the densest areas", "sc": "Follows curved shapes",
         "hclust": "Merges the closest groups step by step", "dbscan": "Dense areas, marks noise", "optics": "Like DBSCAN, for uneven density", "birch": "Suits large files", "kmodes": "For mostly categorical data"][id] ?? ""
    }
}
