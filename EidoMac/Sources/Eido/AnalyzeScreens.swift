import SwiftUI
import Charts
import EidoCore

/// Runs a slow computation off the main thread, and again whenever its key changes.
struct Computed<Value, Content: View>: View {
    let key: String
    let work: () throws -> Value
    @ViewBuilder let content: (Value) -> Content
    // A result belongs to its key. When another file is opened, the old one must not meet the new table.
    @State private var value: (key: String, value: Value)?
    @State private var failure: String?
    var body: some View {
        Group {
            if let value, value.key == key { content(value.value) }
            else if let failure { Label(failure, systemImage: "exclamationmark.triangle").foregroundStyle(.secondary) }
            else { HStack { ProgressView().controlSize(.small); Text("Calculating").foregroundStyle(.secondary) }.frame(maxWidth: .infinity, minHeight: 160) }
        }
        .task(id: key) {
            value = nil; failure = nil
            DemoMode.pending += 1; defer { DemoMode.pending -= 1 }
            let job = Task.detached(priority: .userInitiated) { [work] in
                let activity = ProcessInfo.processInfo.beginActivity(options: .userInitiated, reason: "Calculating a chart")
                defer { ProcessInfo.processInfo.endActivity(activity) }
                return Result { try work() }
            }
            let r = await withTaskCancellationHandler { await job.value } onCancel: { job.cancel() }
            if Task.isCancelled { return }
            switch r { case .success(let v): value = (key, v); case .failure(let e): failure = e.localizedDescription }
        }
    }
}

struct AnalyzeScreen: View {
    @Environment(Store.self) private var store
    var body: some View {
        if let e = store.experiment {
            if let m = store.current, m.opened { EmptyPrompt(title: "Opened models can only predict", text: "Analysis needs the data a model was trained on. Select a model you trained here.", icon: "cpu", action: "Go to Train") { store.section = .train } }
            else if let m = store.current { AnalyzeBody(e: e, m: m).id(m.id) }
            else { EmptyPrompt(title: "Train a model first", text: "Analysis explains the model you select in Train.", icon: "cpu", action: "Go to Train") { store.section = .train } }
        } else { NeedsSetup() }
    }
}
private enum Plot: String, CaseIterable, Identifiable {
    case actual = "Actual and predicted", residuals = "Residuals", errors = "Error distribution", cooks = "Influential rows (Cook's distance)"
    case roc = "ROC curve", pr = "Precision and recall", threshold = "Decision threshold", confusion = "Confusion matrix", report = "Class report", calibration = "Calibration", boundary = "Decision boundary", radviz = "Feature pull (RadViz)"
    case learning = "Learning curve", validation = "Validation curve", elimination = "Feature elimination", pca = "Data map (PCA)", tsne = "Data map (t-SNE)"
    var id: String { rawValue }
    static let regression: [Plot] = [.actual, .residuals, .errors, .cooks, .learning, .validation, .elimination, .pca, .tsne]
    static let classification: [Plot] = [.confusion, .report, .roc, .pr, .threshold, .calibration, .boundary, .radviz, .learning, .validation, .elimination, .pca, .tsne]
    var note: String {
        switch self {
        case .actual: return "Holdout rows close to the dashed line were predicted well."
        case .residuals: return "Errors should scatter evenly around zero."
        case .errors: return "How far holdout predictions were from the truth."
        case .cooks: return "Rows with tall values pull a linear fit strongly and deserve a check."
        case .roc: return "Curves nearer the top left separate the classes better."
        case .pr: return "Most useful when the class you care about is rare."
        case .threshold: return "What changes as you demand more certainty before saying yes."
        case .confusion: return "Blue cells are right, red ones are mistakes. Percentages are shares of the actual class."
        case .report: return "Scores for each class on holdout rows."
        case .calibration: return "On the dashed line, a 70% prediction is right 70% of the time."
        case .boundary: return "The same model refitted on two principal components, so it is a sketch and not the exact model."
        case .radviz: return "Each feature pulls rows toward its place on the circle."
        case .learning: return "If the validation line is still improving at the right, more data should help."
        case .validation: return "How one setting changes the score. A wide gap between lines means overfitting."
        case .elimination: return "The score as the weakest features are removed."
        case .pca, .tsne: return "Rows that are alike appear close together."
        }
    }
}
extension Plot {
    var icon: String {
        switch self {
        case .actual: return "chart.dots.scatter"
        case .residuals: return "plusminus"
        case .errors: return "chart.bar"
        case .cooks: return "scalemass"
        case .roc: return "chart.line.uptrend.xyaxis"
        case .pr: return "target"
        case .threshold: return "slider.horizontal.below.rectangle"
        case .confusion: return "square.grid.2x2"
        case .report: return "list.bullet.rectangle"
        case .calibration: return "gauge.with.dots.needle.50percent"
        case .boundary: return "square.split.diagonal"
        case .radviz: return "circle.dashed"
        case .learning: return "graduationcap"
        case .validation: return "slider.horizontal.3"
        case .elimination: return "line.3.horizontal.decrease"
        case .pca, .tsne: return "map"
        }
    }
}
private struct AnalyzeBody: View {
    @Environment(Store.self) private var store
    let e: Experiment, m: ModelEntry
    @State private var plot: Plot?
    @State private var tab = 0
    private var all: [Plot] { e.objective.isClassification ? Plot.classification : Plot.regression }
    var body: some View {
        VStack(spacing: 0) {
            TabBar(items: [(0, "Trust", "checkmark.seal"), (1, "Performance", "chart.xyaxis.line"), (2, "Explain", "lightbulb")], selection: $tab)
            switch tab {
            case 0: Screen { scores; TrustPanel(e: e, m: m) }
            case 1:
                let p = plot ?? all[0]
                HSplitView {
                    List(selection: Binding<Plot?>(get: { p }, set: { if let q = $0 { plot = q } })) { ForEach(all) { SideRow(title: $0.rawValue, icon: $0.icon).tag($0) } }.frame(minWidth: 200, idealWidth: 250, maxWidth: 270, maxHeight: .infinity)
                    Screen { Card(p.rawValue, note: p.note + ([.actual, .residuals, .cooks].contains(p) && e.yTrain.count > Diagnostics.shownRows ? " Large files show a random part of the rows." : "")) { PlotView(e: e, m: m.model, plot: p).id(p) } }.frame(minWidth: 460, maxWidth: .infinity, maxHeight: .infinity)
                }
            default: Screen { ExplainPanel(e: e, m: m.model) }
            }
        }
        .toolbar {
            ToolbarItem(placement: .primaryAction) { Button { store.section = .predict } label: { Label("Predict", systemImage: "sparkles").labelStyle(.titleAndIcon) }.help("Use this model on new rows") }
        }
        .onChange(of: store.demoTab) {
            let d = store.demoTab
            tab = d >= 100 ? 1 : (d > 0 ? 2 : 0)
            if d >= 100 && d - 100 < all.count { plot = all[d - 100] }
        }
    }
    private var scores: some View {
        HStack(spacing: 12) { ForEach(e.metrics.prefix(5)) { k in Stat(label: "Holdout \(k.id)", value: number(m.model.testScores[k.id]), detail: m.cv.map { "CV \(short($0.mean[k.id])) ± \(short($0.std[k.id], 2))" }) } }.fixedSize(horizontal: false, vertical: true)
    }
}
private struct PlotView: View {
    let e: Experiment, m: TrainedModel, plot: Plot
    static let height: CGFloat = 400        // every chart, so that nothing jumps when another one is chosen
    static let full: CGFloat = height + 29  // with the row for the table button, which some views do not have
    @State private var positive: Int?
    @State private var param = ""
    private var groups: [String] { e.objective.isClassification ? e.yTrain.map { e.classes[Int($0)] } : tertiles }
    private var tertiles: [String] {
        let s = e.yTrain.sorted(), a = Stats.quantile(sorted: s, 1 / 3), b = Stats.quantile(sorted: s, 2 / 3)
        return e.yTrain.map { $0 <= a ? "Low \(e.target)" : ($0 <= b ? "Middle \(e.target)" : "High \(e.target)") }
    }
    private var metric: Metric { e.metrics[0] }
    var body: some View {
        switch plot {
        case .actual, .residuals: fit
        case .errors: Computed(key: "err", work: { zip(e.yTest, m.output(e.Xtest).data).map { $1 - $0 } }) { Histogram(values: $0, label: "Prediction minus actual", height: Self.height) }
        case .cooks: Computed(key: "cook", work: { Diagnostics.cooks(e) }) { PointChart(points: $0, style: .scatter, x: "Training row", y: "Cook's distance", height: Self.height) }
        case .roc: Computed(key: "roc", work: { Diagnostics.roc(e.yTest, m.output(e.Xtest), e.classes) }) { PointChart(points: $0, x: "False positive rate", y: "True positive rate", unit: true, diagonal: "Chance", height: Self.height) }
        case .pr: Computed(key: "pr", work: { Diagnostics.precisionRecall(e.yTest, m.output(e.Xtest), e.classes) }) { PointChart(points: $0, x: "Recall", y: "Precision", unit: true, height: Self.height) }
        case .threshold, .calibration: perClass
        case .confusion: confusion
        case .report: report
        case .boundary: Computed(key: "bound", work: { try Diagnostics.boundary(e, m.recipe) }) { BoundaryView(grid: $0, classes: e.classes) }
        case .radviz: Computed(key: "rad", work: { Diagnostics.radViz(e.XtrainRaw, groups, e.prep.featureNames) }) { RadVizView(points: $0.points, anchors: $0.anchors) }
        case .learning: Computed(key: "learn", work: { try Diagnostics.learningCurve(e, m.recipe, metric) }) { PointChart(points: $0, x: "Training rows", y: metric.id, height: Self.height) }
        case .validation: validation
        case .elimination: elimination
        case .pca: Computed(key: "pca", work: { Diagnostics.pcaMap(e.XtrainRaw, groups) }) { PointChart(points: $0, style: .scatter, x: "Component 1", y: "Component 2", height: Self.height) }
        case .tsne: Computed(key: "tsne", work: { Diagnostics.tsneMap(e.XtrainRaw, groups) }) { PointChart(points: $0, style: .scatter, x: "Dimension 1", y: "Dimension 2", height: Self.height) }
        }
    }
    private var fit: some View {
        Computed(key: "fit", work: { () -> [CurvePoint] in
            Diagnostics.fitted(e, m, residuals: plot == .residuals)
        }) { PointChart(points: $0, style: .scatter, x: plot == .residuals ? "Predicted \(e.target)" : "Actual \(e.target)", y: plot == .residuals ? "Actual minus predicted" : "Predicted \(e.target)", diagonal: plot == .actual ? "Perfect prediction" : nil, height: Self.height) }
    }
    @ViewBuilder private var perClass: some View {
        let k = positive ?? (e.classes.count == 2 ? 1 : 0)      // for two classes, start with the one that scores treat as positive
        Picker("Class", selection: Binding(get: { k }, set: { positive = $0 })) { ForEach(e.classes.indices, id: \.self) { Text(e.classes[$0]).tag($0) } }.fixedSize()
        if plot == .threshold { Computed(key: "thr\(k)", work: { Diagnostics.threshold(e.yTest, m.output(e.Xtest), positive: k) }) { PointChart(points: $0, x: "Probability needed", y: "Share", unit: true, height: Self.height) } }
        else { Computed(key: "cal\(k)", work: { Diagnostics.calibration(e.yTest, m.output(e.Xtest), positive: k) }) { PointChart(points: $0, x: "Predicted probability", y: "Actual share", unit: true, diagonal: "Perfectly calibrated", height: Self.height) } }
    }
    private func matrix() -> [[Int]] { Metrics.confusion(e.yTest, Metrics.labels(m.output(e.Xtest)), classes: e.classes.count) }
    private var confusion: some View {
        Computed(key: "conf", work: { matrix() }) { c in
            ConfusionView(counts: c, classes: e.classes)
        }
    }
    private var report: some View {
        Computed(key: "rep", work: { Metrics.report(matrix()) }) { r in
            ReportView(rows: r.indices.map { .init(id: $0, name: e.classes[$0], precision: r[$0].precision, recall: r[$0].recall, f1: r[$0].f1, count: r[$0].support) })
        }
    }
    @ViewBuilder private var validation: some View {
        if case .single(let id, let base) = m.recipe, let a = Catalog.find(id, e.objective), let first = a.space.first {
            let s = a.space.first { $0.id == param } ?? first
            Picker("Setting", selection: Binding(get: { s.id }, set: { param = $0 })) { ForEach(a.space) { Text($0.label).tag($0.id) } }.fixedSize()
            Computed(key: "val\(s.id)", work: { try Diagnostics.validationCurve(e, id, base, s, metric) }) { PointChart(points: $0, x: s.label, y: metric.id, logX: s.isLog, height: Self.height) }
        } else { Text("This chart needs a single model that has adjustable settings.").foregroundStyle(.secondary) }
    }
    private var elimination: some View {
        Computed(key: "rfe", work: { try Diagnostics.featureElimination(e, m.recipe, metric) }) { r in
            PointChart(points: r.curve, x: "Features kept", y: metric.id, height: Self.height)
            Text("Most useful first: " + r.order.prefix(12).joined(separator: ", ")).font(.callout).foregroundStyle(.secondary)
        }
    }
}
/// Actual classes against predicted ones. The cells fill the card, and with very many classes the picture grows downward.
private struct ConfusionView: View {
    let counts: [[Int]], classes: [String]
    private struct Spot: Equatable { let row: Int, col: Int, at: CGPoint }
    @State private var hover: Spot?
    private func share(_ i: Int, _ j: Int) -> Double { Double(counts[i][j]) / Double(max(1, counts[i].reduce(0, +))) }
    var body: some View {
        let n = CGFloat(max(1, classes.count)), left = min(150, max(56, CGFloat(classes.map(\.count).max() ?? 0) * 6.6 + 14)) + 20, top: CGFloat = 40
        GeometryReader { g in
            let cell = CGSize(width: max(4, (g.size.width - left) / n), height: (g.size.height - top) / n)
            Canvas { c, _ in draw(c, cell, left, top) }
                .overlay(alignment: .topLeading) { if let h = hover { readout(h, g.size) } }
                .contentShape(Rectangle())
                .onContinuousHover { phase in
                    guard case .active(let p) = phase, p.x >= left, p.y >= top else { hover = nil; return }
                    let i = Int((p.y - top) / cell.height), j = Int((p.x - left) / cell.width)
                    hover = classes.indices.contains(i) && classes.indices.contains(j) ? Spot(row: i, col: j, at: p) : nil
                }
        }
        .frame(height: max(PlotView.full, top + n * 22))
        .accessibilityElement().accessibilityLabel("Confusion matrix. " + classes.indices.prefix(20).map { "\(classes[$0]): \(counts[$0][$0]) of \(counts[$0].reduce(0, +)) right" }.joined(separator: ", "))
    }
    private func draw(_ c: GraphicsContext, _ cell: CGSize, _ left: CGFloat, _ top: CGFloat) {
        let gap: CGFloat = min(cell.width, cell.height) > 24 ? 3 : 1, big = min(22, max(9, min(cell.height * 0.3, cell.width * 0.22)))
        let digits = CGFloat(counts.joined().map { String($0).count }.max() ?? 1), shows = cell.width >= digits * 6 + 4, detailed = cell.height >= 54 && cell.width >= 60
        func label(_ s: String, _ width: CGFloat, _ on: Bool) -> Text {
            let room = max(2, Int(width / 6.6))
            return Text(s.count > room ? s.prefix(room - 1) + "…" : s).font(.system(size: 11, weight: on ? .semibold : .regular)).foregroundStyle(on ? Color.primary : Color.secondary)
        }
        let width = cell.width * CGFloat(classes.count), height = cell.height * CGFloat(classes.count)
        c.draw(Text("Predicted").font(.caption.weight(.semibold)).foregroundStyle(.secondary), at: CGPoint(x: left + width / 2, y: 8))
        var turned = c
        turned.translateBy(x: 8, y: top + height / 2); turned.rotate(by: .degrees(-90))
        turned.draw(Text("Actual").font(.caption.weight(.semibold)).foregroundStyle(.secondary), at: .zero)
        for i in classes.indices {
            let y = top + cell.height * CGFloat(i), x = left + cell.width * CGFloat(i)
            c.draw(label(classes[i], left - 28, hover?.row == i), at: CGPoint(x: left - 8, y: y + cell.height / 2), anchor: .trailing)
            c.draw(label(classes[i], cell.width - 8, hover?.col == i), at: CGPoint(x: x + cell.width / 2, y: top - 5), anchor: .bottom)
            for j in classes.indices {
                let v = share(i, j), box = CGRect(x: left + cell.width * CGFloat(j), y: y, width: cell.width - gap, height: cell.height - gap), path = Path(roundedRect: box, cornerRadius: min(8, cell.height / 6))
                // Right answers are blue and mistakes red, both stronger with the share of the class.
                c.fill(path, with: .color((i == j ? Color.series[0] : Color.series[7]).opacity(counts[i][j] == 0 ? 0.05 : 0.1 + 0.6 * v)))
                if shows { c.draw(Text(counts[i][j].formatted()).font(.system(size: big, weight: .semibold).monospacedDigit()).foregroundStyle(counts[i][j] == 0 ? Color.secondary : Color.primary), at: CGPoint(x: box.midX, y: box.midY - (detailed ? big * 0.45 : 0))) }
                if shows && detailed { c.draw(Text("\(Int((100 * v).rounded()))%").font(.system(size: max(10, big * 0.6)).monospacedDigit()).foregroundStyle(Color.primary.opacity(0.7)), at: CGPoint(x: box.midX, y: box.midY + big * 0.75)) }
                if hover?.row == i && hover?.col == j { c.stroke(path, with: .color(.primary), lineWidth: 1.5) }
            }
        }
    }
    private func readout(_ h: Spot, _ size: CGSize) -> some View {
        let n = counts[h.row][h.col], all = counts[h.row].reduce(0, +)
        return Readout(title: h.row == h.col ? "\(classes[h.row]), predicted correctly" : "\(classes[h.row]), predicted as \(classes[h.col])", lines: ["\(n.formatted()) of \(all.formatted()) rows (\(String(format: "%.1f", 100 * share(h.row, h.col)))%)"])
            .lineLimit(1).frame(width: 250, alignment: h.at.x + 266 > size.width ? .trailing : .leading)
            .offset(x: h.at.x + 266 > size.width ? h.at.x - 260 : h.at.x + 14, y: h.at.y + 64 > size.height ? h.at.y - 58 : h.at.y + 14).allowsHitTesting(false)
    }
}
/// Precision, recall and F1 of every class as bars from 0 to 1.
private struct ReportView: View {
    struct Row: Identifiable { let id: Int; let name: String; let precision: Double, recall: Double, f1: Double; let count: Int }
    let rows: [Row]
    var body: some View {
        let head: CGFloat = 28, height = max(30, (PlotView.full - head) / CGFloat(max(1, rows.count)))
        VStack(spacing: 0) {
            line { Text("Class") } bars: { k in Text(["Precision", "Recall", "F1"][k]).frame(maxWidth: .infinity, alignment: .leading) } end: { Text("Rows") }
                .font(.caption.weight(.semibold)).foregroundStyle(.secondary).frame(height: head)
            ForEach(rows) { r in
                line { Text(r.name).lineLimit(2).help(r.name) } bars: { k in bar([r.precision, r.recall, r.f1][k], Color.series[k], min(28, max(10, height * 0.3)), above: height >= 56) } end: { Text(r.count.formatted()).monospacedDigit().foregroundStyle(.secondary) }
                    .frame(height: height).overlay(alignment: .top) { Divider() }
                    .accessibilityElement().accessibilityLabel("\(r.name): precision \(short(r.precision, 3)), recall \(short(r.recall, 3)), F1 \(short(r.f1, 3)), \(r.count) rows")
            }
        }
    }
    private func line<A: View, B: View, C: View>(@ViewBuilder name: () -> A, @ViewBuilder bars: @escaping (Int) -> B, @ViewBuilder end: () -> C) -> some View {
        HStack(spacing: 20) {
            name().frame(width: min(110, max(40, CGFloat(rows.map(\.name.count).max() ?? 0) * 7.5)), alignment: .leading)
            ForEach(0..<3, id: \.self) { bars($0) }
            end().frame(width: 60, alignment: .trailing)
        }
    }
    /// The number stands above the bar where the row is tall enough, which leaves more room for the bar.
    private func bar(_ v: Double, _ color: Color, _ thick: CGFloat, above: Bool) -> some View {
        let value = Text(v.isFinite ? String(format: "%.3f", v) : "–").monospacedDigit()
        return HStack(spacing: 8) {
            if above { VStack(alignment: .leading, spacing: 4) { value; track(v, color, thick).frame(height: thick) } }
            else { track(v, color, thick); value.frame(width: 44, alignment: .trailing) }
        }.frame(maxWidth: .infinity)
    }
    private func track(_ v: Double, _ color: Color, _ thick: CGFloat) -> some View {
        GeometryReader { g in
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: 4).fill(Color.primary.opacity(0.05))
                RoundedRectangle(cornerRadius: 4).fill(color).frame(width: v > 0 ? max(2, g.size.width * CGFloat(min(1, v))) : 0)
            }.frame(height: thick).frame(maxHeight: .infinity)
        }
    }
}
private struct BoundaryView: View {
    let grid: BoundaryGrid, classes: [String]
    private func color(_ k: Int) -> Color { k < 8 ? Color.series[k] : .other }
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Canvas { c, size in
                let n = grid.size, w = size.width / Double(n), h = size.height / Double(n)
                for i in 0..<n { for j in 0..<n { c.fill(Path(CGRect(x: Double(j) * w, y: size.height - Double(i + 1) * h, width: w, height: h)), with: .color(color(grid.cells[i * n + j]).opacity(0.22)), style: FillStyle(antialiased: false)) } }
                for p in grid.points {
                    let x = (p.x - grid.x.lowerBound) / (grid.x.upperBound - grid.x.lowerBound) * size.width, y = size.height - (p.y - grid.y.lowerBound) / (grid.y.upperBound - grid.y.lowerBound) * size.height
                    let dot = Path(ellipseIn: CGRect(x: x - 4, y: y - 4, width: 8, height: 8))
                    c.fill(dot, with: .color(color(classes.firstIndex(of: p.series) ?? 0))); c.stroke(dot, with: .color(.panel), lineWidth: 1)
                }
            }.frame(height: PlotView.height).clipShape(RoundedRectangle(cornerRadius: 8))
            HStack(spacing: 14) { ForEach(classes.indices.prefix(8), id: \.self) { k in HStack(spacing: 5) { Circle().fill(color(k)).frame(width: 8, height: 8); Text(classes[k]).font(.caption) } } }
        }
    }
}
private struct RadVizView: View {
    let points: [CurvePoint], anchors: [CurvePoint]
    var body: some View {
        let names = points.reduce(into: [String]()) { if !$0.contains($1.series) { $0.append($1.series) } }
        VStack(alignment: .leading, spacing: 8) {
            Canvas { c, size in
                let r = min(size.width, size.height) / 2 - 36, mid = CGPoint(x: size.width / 2, y: size.height / 2)
                func at(_ p: CurvePoint, _ k: Double = 1) -> CGPoint { CGPoint(x: mid.x + p.x * r * k, y: mid.y - p.y * r * k) }
                c.stroke(Path(ellipseIn: CGRect(x: mid.x - r, y: mid.y - r, width: 2 * r, height: 2 * r)), with: .color(.secondary.opacity(0.4)))
                for p in points { let q = at(p), k = names.firstIndex(of: p.series) ?? 0; c.fill(Path(ellipseIn: CGRect(x: q.x - 3.5, y: q.y - 3.5, width: 7, height: 7)), with: .color((k < 8 ? Color.series[k] : .other).opacity(0.7))) }
                for a in anchors { c.draw(Text(a.series).font(.caption2), at: at(a, 1.1)) }
            }.frame(height: PlotView.height)
            HStack(spacing: 14) { ForEach(names.indices.prefix(8), id: \.self) { k in HStack(spacing: 5) { Circle().fill(Color.series[k]).frame(width: 8, height: 8); Text(names[k]).font(.caption) } } }
        }
    }
}

// MARK: - Explanations

private struct ExplainPanel: View {
    enum View_: String, CaseIterable { case bar = "Importance", swarm = "Beeswarm", heat = "Heatmap", spread = "Spread"
        var icon: String { switch self { case .bar: return "chart.bar.doc.horizontal"; case .swarm: return "circle.grid.3x3.fill"; case .heat: return "square.grid.3x3.fill"; case .spread: return "arrow.left.and.right" } }
    }
    let e: Experiment, m: TrainedModel
    @Environment(Store.self) private var store
    @State private var output = 0
    @State private var kind = View_.bar
    @State private var top = 10
    @State private var row = 0
    var body: some View {
        HStack(spacing: 18) {
            if e.objective.isClassification { Picker("Explain class", selection: $output) { ForEach(e.classes.indices, id: \.self) { Text(e.classes[$0]).tag($0) } }.fixedSize() }
            IntRow(label: "Features shown", value: $top, range: 1...40).frame(width: 190, alignment: .leading)
        }
        Computed(key: "shap\(output)", work: { Explainer.shap(m, e.XtrainRaw.selectRows(Array(0..<min(200, e.XtrainRaw.rows))), background: e.XtrainRaw, output: output) }) { s in
            Card("What the model relies on", note: "SHAP values for \(s.values.rows) training rows, in \(s.unit). \(s.exact ? "These are exact." : "These are estimated by sampling.")") {
                IconTabs(items: View_.allCases.map { ($0, $0.rawValue, $0.icon) }, selection: $kind)
                switch kind {
                case .bar: BarList(items: s.ranking.prefix(top).map { .init(id: $0.feature, name: s.features[$0.feature], value: $0.importance) })
                case .swarm: Beeswarm(s: s, top: top)
                case .heat: ShapHeat(s: s, top: top)
                case .spread: ShapSpread(s: s, top: top)
                }
            }.onChange(of: store.demoTab) { if (10..<14).contains(store.demoTab) { kind = View_.allCases[store.demoTab - 10] } }
        }
        Card("Why one row got its prediction") {
            Stepper(value: $row, in: 0...max(0, e.Xtest.rows - 1)) { Text("Holdout row \(row + 1) of \(e.Xtest.rows)") }.fixedSize()
            Computed(key: "one\(output)-\(row)", work: { Explainer.shap(m, e.Xtest.selectRows([row]), background: e.XtrainRaw, output: output, permutations: 40) }) { s in
                let v = s.ranking.prefix(top), shown = v.reduce(0) { $0 + s.values[0, $1.feature] }, total = s.values.row(0).reduce(0, +)
                Text("Average \(number(s.base)), this row \(number(s.base + total)) (\(s.unit)). Actual: \(e.objective.isClassification ? e.classes[Int(e.yTest[row])] : number(e.yTest[row])).").font(.callout)
                BarList(items: v.map { .init(id: $0.feature, name: "\(s.features[$0.feature]) = \(number(s.inputs[0, $0.feature]))", value: s.values[0, $0.feature]) }
                        + (s.features.count > top ? [.init(id: -1, name: "All other features", value: total - shown)] : []), signed: true)
            }
        }
    }
}
private struct Beeswarm: View {
    let s: Explanation, top: Int
    var body: some View {
        let r = Array(s.ranking.prefix(top))
        let m = max(r.flatMap { q in s.values.column(q.feature).map(abs) }.max() ?? 1, 1e-12)
        VStack(alignment: .leading, spacing: 4) {
            ForEach(r, id: \.feature) { q in
                HStack {
                    Text(s.features[q.feature]).font(.caption).lineLimit(1).frame(width: 170, alignment: .trailing)
                    Canvas { c, size in
                        let v = s.values.column(q.feature), x = s.inputs.column(q.feature), lo = x.min() ?? 0, hi = max(x.max() ?? 1, lo + 1e-12)
                        c.stroke(Path { $0.move(to: .init(x: size.width / 2, y: 0)); $0.addLine(to: .init(x: size.width / 2, y: size.height)) }, with: .color(.secondary.opacity(0.4)))
                        var used = [Int: Int]()
                        for i in v.indices {
                            let px = size.width / 2 + v[i] / m * (size.width / 2 - 6), slot = Int(px / 4), n = used[slot, default: 0]
                            used[slot] = n + 1
                            let dy = Double((n + 1) / 2) * 3 * (n % 2 == 0 ? 1 : -1), y = min(size.height - 3, max(3, size.height / 2 + dy))
                            c.fill(Path(ellipseIn: CGRect(x: px - 2.5, y: y - 2.5, width: 5, height: 5)), with: .color(Color.series[0].opacity(0.2 + 0.8 * (x[i] - lo) / (hi - lo))))
                        }
                    }.frame(height: 26)
                }
            }
            Text("Each dot is a row. Right raises the prediction by up to \(number(m)), left lowers it. More solid dots have higher feature values.").font(.caption).foregroundStyle(.secondary)
        }
    }
}
private struct ShapHeat: View {
    let s: Explanation, top: Int
    var body: some View {
        let r = Array(s.ranking.prefix(top)), order = (0..<s.values.rows).sorted { s.values.row($0).reduce(0, +) < s.values.row($1).reduce(0, +) }
        let m = max(r.flatMap { q in s.values.column(q.feature).map(abs) }.max() ?? 1, 1e-12)
        VStack(alignment: .leading, spacing: 3) {
            ForEach(r, id: \.feature) { q in
                HStack {
                    Text(s.features[q.feature]).font(.caption).lineLimit(1).frame(width: 170, alignment: .trailing)
                    Canvas { c, size in
                        let w = size.width / Double(max(1, order.count))
                        for (k, i) in order.enumerated() { c.fill(Path(CGRect(x: Double(k) * w, y: 0, width: w + 0.5, height: size.height)), with: .color(.diverging(s.values[i, q.feature] / m))) }
                    }.frame(height: 20)
                }
            }
            Text("Rows run from the lowest prediction to the highest. Blue raises the prediction and red lowers it.").font(.caption).foregroundStyle(.secondary)
        }
    }
}
private struct ShapSpread: View {
    let s: Explanation, top: Int
    private struct Box: Identifiable { let id: Int; let name: String; let q: [Double] }
    var body: some View {
        let boxes = s.ranking.prefix(top).map { r -> Box in let v = s.values.column(r.feature).sorted(); return Box(id: r.feature, name: s.features[r.feature], q: [0.05, 0.25, 0.5, 0.75, 0.95].map { Stats.quantile(sorted: v, $0) }) }
        Chart(boxes) { b in
            RuleMark(xStart: .value("Contribution", b.q[0]), xEnd: .value("Contribution", b.q[4]), y: .value("Feature", b.name)).foregroundStyle(Color.series[0].opacity(0.5))
            BarMark(xStart: .value("Contribution", b.q[1]), xEnd: .value("Contribution", b.q[3]), y: .value("Feature", b.name), height: .fixed(12)).foregroundStyle(Color.series[0]).cornerRadius(4)
            PointMark(x: .value("Contribution", b.q[2]), y: .value("Feature", b.name)).foregroundStyle(Color.panel).symbolSize(28)
        }
        .chartYScale(domain: boxes.map(\.name))
        .chartYAxis { AxisMarks(preset: .extended, position: .leading) { _ in AxisValueLabel(centered: true) } }
        .frame(height: CGFloat(boxes.count) * 28 + 40)
        Text("Bars cover the middle half of rows, thin lines cover 90%, and dots mark the median.").font(.caption).foregroundStyle(.secondary)
    }
}

// MARK: - Clusters

struct ClusterAnalyzeScreen: View {
    enum View_: String, CaseIterable { case pca = "Cluster map (PCA)", tsne = "Cluster map (t-SNE)", elbow = "Elbow", silhouette = "Silhouette", distance = "Distance between clusters", distribution = "Distribution"
        var icon: String { switch self { case .pca, .tsne: return "map"; case .elbow: return "chart.line.downtrend.xyaxis"; case .silhouette: return "chart.bar.doc.horizontal"; case .distance: return "arrow.left.and.right"; case .distribution: return "chart.bar" } }
    }
    @Environment(Store.self) private var store
    @State private var kind = View_.pca
    @State private var column = ""
    var body: some View {
        if let s = store.study {
            if let c = store.clusters {
                HSplitView {
                    List(selection: Binding<View_?>(get: { kind }, set: { if let k = $0 { kind = k } })) { ForEach(View_.allCases, id: \.self) { SideRow(title: $0.rawValue, icon: $0.icon).tag($0) } }.frame(minWidth: 200, idealWidth: 250, maxWidth: 270, maxHeight: .infinity)
                    Screen { Card(kind.rawValue, note: note) { chart(s, c).id("\(c.created)\(kind.rawValue)") } }.frame(minWidth: 460, maxWidth: .infinity, maxHeight: .infinity)
                }
                .toolbar { ToolbarItem(placement: .primaryAction) { Button { store.section = .predict } label: { Label("Assign New Rows", systemImage: "sparkles").labelStyle(.titleAndIcon) }.help("Find the cluster of new rows") } }
                .onChange(of: store.demoTab) { if (100..<106).contains(store.demoTab) { kind = View_.allCases[store.demoTab - 100] } }
            } else { EmptyPrompt(title: "Find clusters first", text: "Choose a method in Train.", icon: "cpu", action: "Go to Train") { store.section = .train } }
        } else { NeedsSetup() }
    }
    private var note: String {
        switch kind {
        case .pca, .tsne: return "Rows that are alike appear close together."
        case .elbow: return "Look for the bend, after which more clusters add little."
        case .silhouette: return "Values near 1 fit their cluster well. Values below 0 may belong elsewhere." + ((store.clusters?.model.labels.count ?? 0) > 2000 ? " Measured on 2,000 random rows." : "")
        case .distance: return "Larger circles hold more rows."
        case .distribution: return "How each cluster is spread over one column."
        }
    }
    @ViewBuilder private func chart(_ s: ClusterStudy, _ c: TrainedClusters) -> some View {
        let labels = c.model.labels
        switch kind {
        case .pca: Computed(key: "p", work: { Diagnostics.pcaMap(s.X, Self.names(labels)).sorted { $0.series < $1.series } }) { PointChart(points: $0, style: .scatter, x: "Component 1", y: "Component 2", height: 420) }
        case .tsne: Computed(key: "t", work: { Diagnostics.tsneMap(s.X, Self.names(labels)).sorted { $0.series < $1.series } }) { PointChart(points: $0, style: .scatter, x: "Dimension 1", y: "Dimension 2", height: 420) }
        case .elbow: Computed(key: "e", work: { Diagnostics.elbow(s.X) }) { PointChart(points: $0, x: "Clusters", y: "Within-cluster distance") }
        case .distance: Computed(key: "d", work: { Diagnostics.distances(s.X, c.model.labels) }) { PointChart(points: $0, style: .scatter, x: "Component 1", y: "Component 2", sizes: true, height: 420) }
        case .silhouette: Computed(key: "s", work: { () -> [BarList.Item] in
            let v = Clusterers.silhouettes(s.X, labels), size = labels.reduce(into: [Int: Int]()) { $0[$1, default: 0] += 1 }
            return Dictionary(grouping: v) { $0.cluster }.sorted { $0.key < $1.key }.map { .init(id: $0.key, name: "Cluster \($0.key + 1) (\(size[$0.key] ?? 0) rows)", value: Stats.mean($0.value.map(\.value))) }
        }) { BarList(items: $0, signed: true) }
        case .distribution:
            let cols = s.table.names, pick = cols.contains(column) ? column : cols[0]
            Picker("Column", selection: Binding(get: { pick }, set: { column = $0 })) { ForEach(cols, id: \.self) { Text($0).tag($0) } }.fixedSize()
            Computed(key: "b" + pick, work: { Self.bins(s.table[pick]!, labels) }) { distribution(pick, $0) }
        }
    }
    private struct Bin: Identifiable { let id: String; let x: String; let group: String; let n: Int }
    private struct Bins { var shown: [String], labels: [String], bins: [Bin] }
    nonisolated private static func names(_ labels: [Int]) -> [String] { labels.map { $0 < 0 ? "Noise" : "Cluster \($0 + 1)" } }
    /// Counting takes a moment with millions of rows, so it runs outside the window's own thread.
    nonisolated private static func bins(_ c: Column, _ clusters: [Int]) -> Bins {
        let p = DataProfile(EidoCore.Table(columns: [c])).columns[0]
        var at = [String: Int](), counts = [Int: [Int]]()
        for (i, b) in p.bins.enumerated() where at[b.label] == nil { at[b.label] = i }
        for i in clusters.indices {
            let b: Int?
            if c.isNumeric { let v = c.numbers[i]; b = p.bins.lastIndex { v >= $0.low } } else { b = c.string(i).flatMap { at[$0] } }
            if let b { counts[clusters[i], default: [Int](repeating: 0, count: p.bins.count)][b] += 1 }
        }
        let groups = Set(clusters).map { ($0, names([$0])[0]) }.sorted { $0.1 < $1.1 }
        let shown = groups.count > 8 ? groups.prefix(7).map(\.1) + ["Other"] : groups.map(\.1)
        let bins = p.bins.enumerated().flatMap { q, b in groups.compactMap { g in
            counts[g.0].flatMap { $0[q] > 0 ? Bin(id: "\(b.id)|\(g.1)", x: b.label, group: shown.contains(g.1) ? g.1 : "Other", n: $0[q]) : nil }
        } }
        return Bins(shown: shown, labels: p.bins.map(\.label), bins: bins)
    }
    private func distribution(_ column: String, _ d: Bins) -> some View {
        Chart(d.bins) { BarMark(x: .value(column, $0.x), y: .value("Rows", $0.n)).foregroundStyle(by: .value("Cluster", $0.group)) }
            .chartXScale(domain: d.labels).chartForegroundStyleScale(domain: d.shown, range: Array(Color.series.prefix(d.shown.count))).frame(height: 320)
    }
}
