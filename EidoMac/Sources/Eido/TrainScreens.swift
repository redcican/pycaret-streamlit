import SwiftUI
import Charts
import EidoCore

struct TrainScreen: View {
    enum Mode: String, CaseIterable { case compare = "Compare", single = "Single Model", tune = "Tune", ensemble = "Ensemble" }
    @Environment(Store.self) private var store
    @State private var mode = Mode.compare
    var body: some View {
        if let e = store.experiment {
            Screen {
                Picker("", selection: $mode) { ForEach(Mode.allCases, id: \.self) { Text($0.rawValue).tag($0) } }.pickerStyle(.segmented).labelsHidden().frame(maxWidth: 520, alignment: .leading)
                switch mode {
                case .compare: ComparePanel(e: e, mode: $mode)
                case .single: SinglePanel(e: e)
                case .tune: TunePanel(e: e)
                case .ensemble: EnsemblePanel(e: e)
                }
                if !store.models.isEmpty { TrainedList(e: e) }
            }.onChange(of: store.demoTab) { if (20..<24).contains(store.demoTab) { mode = Mode.allCases[store.demoTab - 20] } }
        } else { NeedsSetup() }
    }
}
struct MetricPicker: View {
    let metrics: [Metric]
    @Binding var selection: String
    var label = "Rank by"
    var body: some View { Picker(label, selection: $selection) { ForEach(metrics) { Text($0.id).tag($0.id) } }.fixedSize() }
}
struct AlgorithmPicker: View {
    let e: Experiment
    @Binding var id: String
    var label = "Model"
    var body: some View {
        Picker(label, selection: $id) {
            ForEach(Algorithm.Family.allCases, id: \.self) { f in
                SwiftUI.Section(f.rawValue) { ForEach(Catalog.algorithms(for: e.objective).filter { $0.family == f }) { Text($0.name).tag($0.id) } }
            }
        }.frame(maxWidth: 420, alignment: .leading)
    }
}

private struct ComparePanel: View {
    @Environment(Store.self) private var store
    let e: Experiment
    @Binding var mode: TrainScreen.Mode
    @State private var chosen = Set<String>()
    @State private var metric = ""
    @State private var cross = true
    private var m: Metric { e.metrics.first { $0.id == metric } ?? e.metrics[0] }
    var body: some View {
        Card("Compare models", note: "Trains every model with the same folds and ranks them. Leave the list empty to try all \(all.count).") {
            HStack(spacing: 18) {
                MultiPicker(label: "Models", options: all.map(\.id), selection: $chosen, names: { id in all.first { $0.id == id }?.name ?? id }).fixedSize()
                MetricPicker(metrics: e.metrics, selection: Binding(get: { m.id }, set: { metric = $0 }))
                Toggle("Cross validation", isOn: $cross)
                Spacer()
                Button("Compare Models") { store.compare(chosen.isEmpty ? Set(all.map(\.id)) : chosen, folds: nil, crossValidation: cross, metric: m) }.buttonStyle(.borderedProminent)
            }
            if !store.leaderboard.isEmpty { Leaderboard(rows: ranked, metrics: e.metrics, sort: m) }
        }
        if store.leaderboard.filter({ $0.result != nil }).count > 1 && store.busy == nil {
            Card("Best blend", note: "Combines the models above. It chooses the mix that would have predicted the held-out folds best.") {
                Button("Build Best Blend") { store.autoBlend(m) }.disabled(!cross)
            }
        }
    }
    private var all: [Algorithm] { Catalog.algorithms(for: e.objective) }
    private var ranked: [LeaderboardRow] { store.leaderboard.sorted { m.isBetter($0.result?.mean[m.id] ?? .nan, than: $1.result?.mean[m.id] ?? .nan) } }
}
private struct Leaderboard: View {
    @Environment(Store.self) private var store
    let rows: [LeaderboardRow], metrics: [Metric], sort: Metric
    var body: some View {
        ScrollView(.horizontal) {
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 0) {
                GridRow { Text("Model"); ForEach(metrics) { Text($0.id).foregroundStyle($0.id == sort.id ? .primary : .secondary) }; Text("Seconds"); Text("") }.font(.caption.weight(.semibold)).padding(.vertical, 6)
                ForEach(Array(rows.enumerated()), id: \.element.id) { i, r in
                    Divider().gridCellUnsizedAxes(.horizontal)
                    row(i, r).padding(.vertical, 5)
                }
            }
        }
    }
    private func row(_ i: Int, _ r: LeaderboardRow) -> some View {
        GridRow {
            HStack(spacing: 6) {
                Text("\(i + 1)").foregroundStyle(.secondary).frame(width: 20, alignment: .trailing)
                Text(r.name).fontWeight(i == 0 ? .semibold : .regular)
                if let f = r.failure { Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Color.warning).help(f) }
            }.frame(width: 260, alignment: .leading)
            ForEach(metrics) { m in Text(number(r.result?.mean[m.id])).fontWeight(m.id == sort.id ? .semibold : .regular).help("± \(number(r.result?.std[m.id])) across folds") }
            Text(String(format: "%.2f", r.result?.seconds ?? 0)).foregroundStyle(.secondary)
            Button("Use") { store.train(r.recipe, cv: r.result?.folds.count ?? 0 > 1 ? r.result : nil) }.controlSize(.small).disabled(r.result == nil || store.busy != nil)
        }.font(.callout.monospacedDigit())
    }
}
private struct SinglePanel: View {
    @Environment(Store.self) private var store
    let e: Experiment
    @State private var id = "lightgbm"
    @State private var params = Params()
    @State private var cross = true
    var body: some View {
        let a = Catalog.find(id, e.objective)!
        Card("Train one model", note: "Start from the defaults, or set values by hand.") {
            AlgorithmPicker(e: e, id: $id).onChange(of: id) { params = [:] }
            ForEach(a.space) { s in ParamRow(spec: s, value: Binding(get: { params[s.id] ?? a.defaults[s.id] ?? s.range.lowerBound }, set: { params[s.id] = $0 })) }
            HStack { Toggle("Cross validation", isOn: $cross); Spacer(); Button("Train") { store.train(.single(id, params), crossValidation: cross) }.buttonStyle(.borderedProminent) }
        }
    }
}
private struct ParamRow: View {
    let spec: ParamSpec
    @Binding var value: Double
    var body: some View {
        HStack {
            Text(spec.label).frame(width: 170, alignment: .leading)
            HStack {
                Slider(value: Binding(get: { spec.isLog ? log(max(value, spec.range.lowerBound)) : value }, set: { let v = spec.isLog ? exp($0) : $0; value = spec.isInteger ? v.rounded() : v }),
                       in: spec.isLog ? log(spec.range.lowerBound)...log(spec.range.upperBound) : spec.range).frame(width: 240)
                Text(value == 0 && ["max_depth", "max_features"].contains(spec.id) ? "auto" : number(value)).monospacedDigit().frame(width: 70, alignment: .trailing)
            }
        }
    }
}
private struct TunePanel: View {
    @Environment(Store.self) private var store
    let e: Experiment
    @State private var id = "lightgbm"
    @State private var metric = ""
    @State private var o = TuneOptions(metric: Metric.regression[0])
    @State private var folds = 5
    var body: some View {
        let m = e.metrics.first { $0.id == metric } ?? e.metrics[0]
        Card("Tune a model", note: "Searches for better settings. Bayesian search learns from earlier trials and usually needs the fewest.") {
            AlgorithmPicker(e: e, id: $id)
            HStack(spacing: 18) {
                EnumPicker(label: "Search", selection: $o.search).fixedSize()
                MetricPicker(metrics: e.metrics, selection: Binding(get: { m.id }, set: { metric = $0 }), label: "Optimize")
                IntRow(label: "Trials", value: $o.iterations, range: 5...300).frame(width: 130, alignment: .leading)
                IntRow(label: "Folds", value: $folds, range: 2...10).frame(width: 110, alignment: .leading)
            }
            HStack(spacing: 18) {
                Toggle("Stop weak trials early", isOn: $o.prune)
                Toggle("Keep the default if it scores better", isOn: $o.chooseBetter)
                Spacer()
                Button("Tune") { var q = o; q.metric = m; q.folds = folds; store.tune(id, options: q) }.buttonStyle(.borderedProminent).disabled(Catalog.find(id, e.objective)!.space.isEmpty)
            }
            if !store.trials.isEmpty { history }
        }
    }
    private var history: some View {
        let ok = store.trials.filter { $0.score.isFinite }
        return PointChart(points: ok.map { CurvePoint($0) }, style: .scatter, x: "Trial", y: store.trialMetric, height: 220)
    }
}
extension CurvePoint {
    init(_ t: TrialRecord) { self.init(id: t.id, x: Double(t.id), y: t.score, band: t.std, series: t.pruned ? "Stopped early" : "Completed") }
}
private struct EnsemblePanel: View {
    enum Kind: String, CaseIterable { case bagging = "Bagging", boosting = "Boosting", blend = "Blend", stack = "Stack" }
    @Environment(Store.self) private var store
    let e: Experiment
    @State private var kind = Kind.stack
    @State private var base = "dt"
    @State private var count = 10
    @State private var layer = Set<String>()
    @State private var meta = "ridge"
    @State private var pass = true
    var body: some View {
        Card("Build an ensemble", note: note) {
            Picker("", selection: $kind) { ForEach(Kind.allCases, id: \.self) { Text($0.rawValue).tag($0) } }.pickerStyle(.segmented).labelsHidden().frame(maxWidth: 420, alignment: .leading)
            if kind == .bagging || kind == .boosting {
                AlgorithmPicker(e: e, id: $base, label: "Base model")
                IntRow(label: "Copies", value: $count, range: 2...100).frame(width: 180, alignment: .leading)
            } else {
                MultiPicker(label: kind == .blend ? "Models" : "First layer", options: Catalog.algorithms(for: e.objective).map(\.id), selection: $layer, names: { Catalog.find($0, e.objective)?.name ?? $0 }).fixedSize()
                if kind == .stack { AlgorithmPicker(e: e, id: $meta, label: "Final model"); Toggle("Let the final model also see the original features", isOn: $pass) }
            }
            HStack { Spacer(); Button("Train Ensemble") { store.train(recipe) }.buttonStyle(.borderedProminent).disabled((kind == .blend || kind == .stack) && layer.isEmpty) }
        }
    }
    private var recipe: Recipe {
        let rs = layer.sorted().map { Recipe.single($0, [:]) }
        switch kind {
        case .bagging: return .bagging(.single(base, [:]), count: count)
        case .boosting: return .boosting(.single(base, [:]), count: count)
        case .blend: return .blend(rs, weights: rs.map { _ in 1 })
        case .stack: return .stack(rs, meta: .single(meta, [:]), passthrough: pass)
        }
    }
    private var note: String {
        switch kind {
        case .bagging: return "Trains copies on random samples and averages them, which steadies unstable models."
        case .boosting: return "Trains copies in sequence, each focusing on what the last ones got wrong."
        case .blend: return "Averages the predictions of different models."
        case .stack: return "A final model learns how to combine the predictions of the first layer."
        }
    }
}
private struct TrainedList: View {
    @Environment(Store.self) private var store
    let e: Experiment
    var body: some View {
        Card("Trained models", note: "The selected model is used in Analyze, Predict and Inverse Design. Holdout scores come from rows no model has seen.") {
            ForEach(store.models) { m in
                Button { store.currentID = m.id } label: {
                    HStack(spacing: 14) {
                        Image(systemName: store.currentID == m.id ? "checkmark.circle.fill" : "circle").foregroundStyle(store.currentID == m.id ? Color.accentColor : .secondary)
                        Text(m.model.name).lineLimit(1).frame(maxWidth: .infinity, alignment: .leading)
                        ForEach(e.metrics.prefix(3)) { k in
                            VStack(alignment: .trailing, spacing: 1) {
                                Text(number(m.model.testScores[k.id])).monospacedDigit().fontWeight(.medium)
                                Text(m.model.cvScores[k.id].map { "\(k.id), CV \(number($0))" } ?? k.id).font(.caption2).foregroundStyle(.secondary)
                            }.frame(width: 130, alignment: .trailing)
                        }
                    }.contentShape(Rectangle()).padding(.vertical, 5)
                }.buttonStyle(.plain)
            }
            HStack { Spacer(); Button("Analyze") { store.section = .analyze }; Button("Predict") { store.section = .predict } }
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
                Card("Find clusters", note: a.needsCount ? nil : "This method decides the number of clusters itself.") {
                    HStack(spacing: 18) {
                        Picker("Method", selection: $id) { ForEach(ClusterAlgorithm.all) { Text($0.name).tag($0.id) } }.frame(maxWidth: 320, alignment: .leading)
                        if a.needsCount { IntRow(label: "Clusters", value: $k, range: 1...50).frame(width: 150, alignment: .leading) }
                        Spacer()
                        Button("Find Clusters") { store.cluster(id, k: k) }.buttonStyle(.borderedProminent)
                    }
                }
                if a.needsCount { tuning(s) }
                if let c = store.clusters {
                    HStack(spacing: 12) {
                        Stat(label: "Clusters", value: "\(c.model.clusterCount)", detail: c.name)
                        ForEach(["Silhouette", "Calinski-Harabasz", "Davies-Bouldin"], id: \.self) { Stat(label: $0, value: number(c.scores[$0]), detail: $0 == "Davies-Bouldin" ? "lower is better" : "higher is better") }
                    }.fixedSize(horizontal: false, vertical: true)
                    Button("Analyze Clusters") { store.section = .analyze }.buttonStyle(.borderedProminent)
                }
            }
        } else { NeedsSetup() }
    }
    private func tuning(_ s: ClusterStudy) -> some View {
        let o: Objective = classify ? .classification(classes: 2) : .regression, ms = Metric.all(for: o), m = ms.first { $0.id == metric } ?? ms[0]
        return Card("Choose the number of clusters", note: "Scores each count by silhouette, or by how much the clusters help predict another column.") {
            Toggle("Judge by a known column", isOn: $supervised)
            if supervised {
                HStack(spacing: 14) {
                    Picker("Column", selection: $target) { Text("Choose…").tag(""); ForEach(s.table.names, id: \.self) { Text($0).tag($0) } }.fixedSize()
                    Toggle("Categories", isOn: $classify)
                    Picker("Model", selection: $estimator) { ForEach(Catalog.algorithms(for: o)) { Text($0.name).tag($0.id) } }.fixedSize()
                    MetricPicker(metrics: ms, selection: Binding(get: { m.id }, set: { metric = $0 }), label: "Metric")
                    IntRow(label: "Folds", value: $folds, range: 2...10).frame(width: 110, alignment: .leading)
                }
            }
            HStack {
                IntRow(label: "Try up to", value: $top, range: 3...30).frame(width: 160, alignment: .leading)
                Spacer()
                Button("Find Best Count") {
                    let est = Catalog.find(estimator, o) == nil ? "lr" : estimator
                    store.tuneClusters(id, range: 2...top, supervised: supervised ? (target, classify, est, m) : nil, folds: folds)
                }.disabled(supervised && target.isEmpty)
            }
            if !store.clusterTuning.isEmpty {
                PointChart(points: store.clusterTuning.filter { $0.score.isFinite }.map { CurvePoint(id: $0.k, x: Double($0.k), y: $0.score, band: 0, series: "Score") }, x: "Clusters", y: supervised ? m.id : "Silhouette", height: 200)
            }
        }
    }
}
