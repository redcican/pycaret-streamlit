import SwiftUI
import Charts
import EidoCore

struct PredictScreen: View {
    @Environment(Store.self) private var store
    @State private var values: [String: String] = [:]
    @State private var coverage = 0.9
    @State private var single: Prediction?
    @State private var singleCluster: String?
    var body: some View {
        let fields = store.task == .clustering ? store.clusters?.fields : store.current?.model.fields
        if let fields {
            Screen {
                form(fields)
                batch
                keep
            }
            .toolbar {
                ToolbarItemGroup(placement: .primaryAction) {
                    Button { pick() } label: { Label("Predict a File", systemImage: "doc.badge.gearshape") }.help("Predict every row of a CSV or Excel file").disabled(store.busy != nil)
                    RunButton(title: "Predict", icon: "sparkles") { predict(fields) }
                }
            }
            .onChange(of: store.currentID) { reset() }
            .onChange(of: store.clusters?.created) { reset() }
            .onChange(of: store.demoTab) { if store.demoTab == 1 { predict(fields) } }
        } else {
            EmptyPrompt(title: "No model selected", text: "Train a model, or open a saved one with File > Open Model.", icon: "sparkles", action: store.table == nil ? "Open Model…" : "Train Models") { if store.table == nil { store.openModel() } else { store.startTraining() } }
        }
    }
    private func form(_ fields: [InputField]) -> some View {
        Card("Predict one row", note: store.task == .clustering ? store.clusters?.name : store.current?.model.name) {
            HStack(alignment: .top, spacing: 24) {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 210), spacing: 14)], spacing: 10) { ForEach(fields) { FieldInput(field: $0, text: bind($0)) } }.frame(maxWidth: .infinity)
                result.padding(12).frame(width: 280, alignment: .leading)
                    .background(Color.target.opacity(single == nil && singleCluster == nil ? 0 : 0.1), in: RoundedRectangle(cornerRadius: 10))
            }.onSubmit { predict(fields) }
            HStack { Button("Reset Values", systemImage: "arrow.counterclockwise") { reset() }.disabled(values.isEmpty).help("Back to typical values"); Spacer() }
        }
    }
    private func standard(_ f: InputField) -> String { f.isNumeric ? Column.format(f.typical) : (f.options.first ?? "") }
    private func bind(_ f: InputField) -> Binding<String> { Binding(get: { values[f.name] ?? standard(f) }, set: { values[f.name] = $0; single = nil; singleCluster = nil }) }
    private func reset() { values = [:]; single = nil; singleCluster = nil }
    func predict(_ fields: [InputField]) {
        single = nil; singleCluster = nil
        // An unreadable number must not turn into a missing value, because missing values are filled in silently.
        for f in fields where f.isDate == true {
            let s = (values[f.name] ?? standard(f)).trimmingCharacters(in: .whitespaces)
            if !s.isEmpty && !Dates.Style.allCases.contains(where: { Dates.parse(s, $0) != nil }) { store.error = "“\(s)” is not a date for \(f.name). Write it as in the data, such as \(standard(f))."; return }
        }
        for f in fields where f.isNumeric {
            let s = (values[f.name] ?? standard(f)).trimmingCharacters(in: .whitespaces)
            if !s.isEmpty && Double(s)?.isFinite != true { store.error = "“\(s)” is not a number for \(f.name). Use a point for decimals, such as 1.5, or leave it empty if the value is unknown."; return }
        }
        let t = EidoCore.Table(columns: fields.map { f in
            let s = values[f.name] ?? standard(f)
            return Column(name: f.name, values: f.isNumeric ? .numeric([Double(s.trimmingCharacters(in: .whitespaces)) ?? .nan]) : .text([s.isEmpty ? nil : s]))
        })
        do {
            if store.task == .clustering { singleCluster = try store.clusters?.score(t).columns.last?.string(0) }
            else { single = try store.current?.model.predict(t, coverage: coverage).first }
        } catch { store.error = error.localizedDescription }
    }
    @ViewBuilder private var result: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let c = singleCluster { Text("Cluster").font(.caption).foregroundStyle(.secondary); Text(c).font(.system(size: 30, weight: .semibold)).foregroundStyle(Color.target) }
            else if let p = single, let m = store.current?.model {
                Text("Predicted \(m.target)").font(.caption).foregroundStyle(.secondary)
                Text(m.objective.isClassification ? p.label : number(p.value)).font(.system(size: 34, weight: .semibold)).foregroundStyle(Color.target).lineLimit(1).minimumScaleFactor(0.5)
                if let i = p.interval { Text("\(coverage.formatted(.percent)) range: \(number(i.lowerBound)) to \(number(i.upperBound))").font(.callout) }
                ForEach(p.probabilities.indices.sorted { p.probabilities[$0] > p.probabilities[$1] }.prefix(5), id: \.self) { k in
                    HStack { Text(m.classes[k]).lineLimit(1); ProgressView(value: min(1, max(0, p.probabilities[k]))).tint(Color.target); Text(p.probabilities[k].formatted(.percent.precision(.fractionLength(0)))).monospacedDigit().frame(width: 40, alignment: .trailing) }.font(.caption)
                }
                if p.plausible.count > 1 { Text("Not clear-cut. At \(coverage.formatted(.percent)) confidence it could be \(p.plausible.joined(separator: " or ")).").font(.caption).foregroundStyle(.secondary) }
            } else { Label("Set the values and choose Predict.", systemImage: "sparkles").foregroundStyle(.secondary) }
            if store.task != .clustering {
                Picker("Confidence", selection: $coverage) { ForEach([0.8, 0.9, 0.95], id: \.self) { Text($0.formatted(.percent)).tag($0) } }.fixedSize().onChange(of: coverage) { single = nil }
            }
        }
    }
    /// The last step: a file that can be opened again on another day.
    private var keep: some View {
        let clusters = store.task == .clustering, opened = clusters || store.current?.opened == true
        return Card("Keep this model", note: clusters ? "Save the clusters to assign new rows on another day." : opened ? "This model came from a file." : "It was trained without the test rows. For daily use you can train it once more on every row. Its scores stay the ones measured before.") {
            HStack {
                if !opened { Button("Train on All Rows and Save…", systemImage: "arrow.triangle.2.circlepath") { store.saveModel(finalize: true) } }
                Button(clusters ? "Save Clusters…" : opened ? "Save a Copy…" : "Save as It Is…", systemImage: "square.and.arrow.down") { store.saveModel(finalize: false) }
            }.disabled(store.busy != nil)
        }
    }
    private var batch: some View {
        Card("Predict a file", note: "Choose a CSV or Excel file with the same columns. Extra columns are kept.") {
            HStack {
                Button("Choose File…", systemImage: "doc") { pick() }
                if store.table != nil { Button("Use the Open Data", systemImage: "tablecells") { if let t = store.table { score(t) } } }
                Spacer()
                if let s = store.scored { Button("Export…", systemImage: "square.and.arrow.up") { store.export(s.table, name: "prediction") } }
            }
            if let s = store.scored {
                // Next to the prediction, the true value is easy to compare when the file has it.
                let truth = store.task == .clustering ? nil : store.current?.model.target
                DataGrid(table: s.table.leading(Array(s.answers.prefix(1)) + (truth.map { [$0] } ?? []) + Array(s.answers.dropFirst())), target: truth, predicted: s.answers.first, extra: Set(s.answers.dropFirst())).id(s.id)     // a new scoring starts at the prediction again
                Text("✦ \(s.answers.first ?? "") is the model's answer\(truth.map { s.table[$0] == nil ? "" : ", next to the true \($0) ◎ from the file" } ?? ""). An exported file keeps its own column order, with the predictions last.").font(.caption).foregroundStyle(.secondary)
            }
        }
    }
    private func pick() { if let u = store.chooseFile(Store.dataTypes) { score { try EidoCore.Table.load(u) } } }
    private func score(_ t: EidoCore.Table) { score { t } }
    private func score(_ load: @escaping () throws -> EidoCore.Table) {
        let m = store.current?.model, c = store.clusters, clustering = store.task == .clustering, q = coverage, id = store.currentID
        store.run("Predicting", { () -> Store.Scored in
            let t = try load()
            if clustering, let c { return Store.Scored(try c.score(t), inputs: t.columns.count) }
            guard let m else { throw EidoError("Select a model first.") }
            return Store.Scored(try m.score(t, coverage: q), inputs: t.columns.count)
        }) { if store.currentID == id && store.clusters?.created == c?.created { store.scored = $0 } }     // the model may have changed meanwhile
    }
}
private struct FieldInput: View {
    let field: InputField
    @Binding var text: String
    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(field.name).font(.caption).foregroundStyle(.secondary).lineLimit(1).help(field.name)
            if field.isNumeric { TextField("", text: $text).textFieldStyle(.roundedBorder).help("Seen in the data: \(number(field.low)) to \(number(field.high))") }
            else if field.isDate == true { TextField("", text: $text).textFieldStyle(.roundedBorder).help("Write the date as in the data, such as \(field.options.first ?? "")") }
            else { Picker("", selection: $text) { ForEach(field.options, id: \.self) { Text($0).tag($0) } }.labelsHidden() }
        }.frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct DesignScreen: View {
    @Environment(Store.self) private var store
    var body: some View {
        if let m = store.current {
            if m.model.objective.isClassification { EmptyPrompt(title: "Only for regression", text: "Inverse design searches for inputs that give a wanted number.", icon: "scope") }
            else if m.opened { EmptyPrompt(title: "Opened models can only predict", text: "Inverse design needs the data a model was trained on. Select a model you trained here.", icon: "scope", action: "Go to Train") { store.section = .train } }
            else if let e = m.experiment { DesignBody(e: e, m: m.model).id(m.id) }
        } else if store.task != .regression { EmptyPrompt(title: "Only for regression", text: "Inverse design searches for inputs that give a wanted number.", icon: "scope") }
        else if store.table == nil { NeedsData() }
        else { EmptyPrompt(title: "Train a model first", text: "Inverse design runs your model backwards.", icon: "scope", action: "Train Models") { store.startTraining() } }
    }
}
private struct DesignBody: View {
    enum Goal: String, CaseIterable { case reach = "Reach a value", maximize = "As high as possible", minimize = "As low as possible"
        var icon: String { switch self { case .reach: return "scope"; case .maximize: return "arrow.up.to.line"; case .minimize: return "arrow.down.to.line" } }
        var hint: String { switch self { case .reach: return "Aim for one number"; case .maximize: return "Find the highest result"; case .minimize: return "Find the lowest result" } }
    }
    @Environment(Store.self) private var store
    let e: Experiment, m: TrainedModel
    @State private var goal = Goal.reach
    @State private var wanted = 0.0
    @State private var realism = 0.3
    @State private var row = 0
    @State private var fixed = Set<String>()
    @State private var low: [String: Double] = [:]
    @State private var high: [String: Double] = [:]
    @State private var found: DesignResult?
    @State private var kind = Generator.copula
    @State private var count = 500
    @State private var o = GeneratorOptions()
    @State private var advanced = false
    var body: some View {
        VStack(spacing: 0) {
            TabBar(items: [(0, "Find Inputs", "scope"), (1, "Generate Data", "wand.and.stars")], selection: Bindable(store).designTab)
            Screen { if store.designTab == 0 { search } else { generate } }
        }
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                if store.designTab == 0 { RunButton(title: "Find Inputs", icon: "scope") { find() } } else { RunButton(title: "Generate", icon: "wand.and.stars") { create() } }
            }
        }
        .onAppear { if wanted == 0 { wanted = Stats.quantile(sorted: e.y.sorted(), 0.9) } }
        .onChange(of: store.demoTab) { if store.demoTab == 1 { find() } else if store.demoTab == 2 { store.designTab = 1; create() } }
    }
    private var reference: EidoCore.Table { EidoCore.Table(columns: e.features.columns + [Column(name: e.target, values: .numeric(e.y))]) }
    @ViewBuilder private var search: some View {
        Card("What should \(e.target) be?", note: "Searches for inputs the model expects to give this result, while staying close to rows that really exist.") {
            HStack(spacing: 10) { ForEach(Goal.allCases, id: \.self) { g in ChoiceTile(title: g.rawValue, text: g.hint, icon: g.icon, selected: goal == g) { goal = g } } }
            HStack(spacing: 18) {
                if goal == .reach { NumberRow(label: "Value", value: $wanted).fixedSize(); Text("Seen: \(number(e.y.min())) to \(number(e.y.max()))").font(.callout).foregroundStyle(.secondary) }
            }
            HStack { Label("Adventurous", systemImage: "sparkles"); Slider(value: Binding(get: { realism }, set: { realism = $0 }), in: 0...1).frame(width: 200); Label("Realistic", systemImage: "checkmark.shield") }.font(.callout)
        }
        if let f = found { results(f) }
        Card("Limits", note: "Start from a row, tick the values you cannot change, and narrow the others if needed.") {
            Stepper(value: $row, in: 0...(e.y.count - 1)) { Text("Starting row \(row + 1), \(e.target) = \(number(e.y[row]))") }.fixedSize()
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 6) {
                GridRow { Text("Keep"); Text("Column"); Text("Starting value"); Text("Lowest"); Text("Highest") }.font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                ForEach(m.fields) { limit($0) }
            }
        }
    }
    private func limit(_ f: InputField) -> some View {
        GridRow {
            Toggle("", isOn: Binding(get: { fixed.contains(f.name) }, set: { if $0 { fixed.insert(f.name) } else { fixed.remove(f.name) } })).labelsHidden()
            Text(f.name).lineLimit(1)
            Text(e.features[f.name]?.string(row) ?? "–").monospacedDigit().foregroundStyle(.secondary)
            if f.isNumeric {
                bound(Binding(get: { low[f.name] ?? f.low }, set: { low[f.name] = $0 })).disabled(fixed.contains(f.name))
                bound(Binding(get: { high[f.name] ?? f.high }, set: { high[f.name] = $0 })).disabled(fixed.contains(f.name))
            } else { Text("any"); Text("") }
        }.font(.callout)
    }
    private func bound(_ v: Binding<Double>) -> some View { TextField("", value: v, format: .number.precision(.significantDigits(1...6)).grouping(.never)).textFieldStyle(.roundedBorder).frame(width: 90) }
    private func find() {
        var q = DesignRequest(goal: goal == .reach ? .reach(wanted) : (goal == .maximize ? .maximize : .minimize))
        q.plausibility = realism
        for f in m.fields {
            if fixed.contains(f.name) { q.fixed[f.name] = e.features[f.name]?.string(row) ?? "" }
            else if f.isNumeric { let a = low[f.name] ?? f.low, b = high[f.name] ?? f.high; q.bounds[f.name] = min(a, b)...max(a, b) }
        }
        let t = reference
        store.run("Searching for inputs", { try InverseDesigner.optimize(m, reference: t, q) }) { found = $0 }
    }
    private func results(_ f: DesignResult) -> some View {
        let t = EidoCore.Table(columns: [Column(name: "Predicted \(e.target)", values: .numeric(f.predictions)), Column(name: "Distance from real rows", values: .numeric(f.distance))] + f.suggestions.columns)
        return Card("Suggestions", note: "These are model predictions, not guarantees. Check them in practice, especially when the distance from real rows is large.") {
            if let best = f.predictions.first { Gauge(best: best, start: e.y[row], range: (e.y.min()!)...(e.y.max()!), wanted: goal == .reach ? wanted : nil) }
            DataGrid(table: t, predicted: "Predicted \(e.target)")
            HStack { Spacer(); Button("Export…", systemImage: "square.and.arrow.up") { store.export(t, name: "suggestions") } }
        }
    }
    private struct Gauge: View {
        let best: Double, start: Double, range: ClosedRange<Double>, wanted: Double?
        var body: some View {
            let pad = max((range.upperBound - range.lowerBound) * 0.05, 1e-9)
            Chart {
                BarMark(xStart: .value("v", range.lowerBound), xEnd: .value("v", range.upperBound), y: .value("r", ""), height: .fixed(10)).foregroundStyle(Color.primary.opacity(0.08)).cornerRadius(5)
                PointMark(x: .value("v", start), y: .value("r", "")).foregroundStyle(Color.other).symbolSize(120).annotation(position: .bottom) { Text("Start \(number(start))").font(.caption) }
                PointMark(x: .value("v", best), y: .value("r", "")).foregroundStyle(Color.target).symbolSize(160).annotation(position: .top) { Text("Best \(number(best))").font(.caption.weight(.semibold)) }
                if let wanted { RuleMark(x: .value("v", wanted)).foregroundStyle(.secondary).lineStyle(StrokeStyle(lineWidth: 1.5, dash: [6, 4])) }
            }.chartYAxis(.hidden).chartXScale(domain: (min(range.lowerBound, best) - pad)...(max(range.upperBound, best) + pad)).frame(height: 110)
        }
    }
    @ViewBuilder private var generate: some View {
        Card("Generate new rows", note: "Learns the shape of your inputs, invents new rows and predicts each one. The copula is fast and suits small files.") {
            HStack(spacing: 18) { EnumPicker(label: "Method", selection: $kind).fixedSize(); IntRow(label: "Rows", value: $count, range: 10...20000).frame(width: 170, alignment: .leading) }
            if kind != .copula {
                DisclosureGroup("Training settings", isExpanded: $advanced) {
                    VStack(alignment: .leading) {
                        IntRow(label: "Epochs", value: $o.epochs, range: 10...3000); IntRow(label: "Batch size", value: $o.batch, range: 10...5000); IntRow(label: "Latent size", value: $o.latent, range: 2...256)
                        IntRow(label: "Hidden units per layer", value: Binding(get: { o.hidden[0] }, set: { v in o.hidden = o.hidden.map { _ in v } }), range: 8...512)
                        IntRow(label: "Hidden layers", value: Binding(get: { o.hidden.count }, set: { o.hidden = [Int](repeating: o.hidden[0], count: $0) }), range: 1...4)
                        NumberRow(label: "Learning rate", value: $o.rate); NumberRow(label: "Weight decay", value: $o.decay)
                        if kind != .tvae { IntRow(label: "Critic steps", value: $o.criticSteps, range: 1...10) }
                    }.frame(width: 320).padding(.top, 8)
                }
            }
        }
        if let g = store.generated {
            let p = g["Prediction"]?.numbers ?? []
            Card("Generated rows") {
                Histogram(values: p, label: "Predicted \(e.target)", color: .target)
                HStack { NumberRow(label: "Closest to", value: $wanted).fixedSize(); Spacer(); Button("Export All…", systemImage: "square.and.arrow.up") { store.export(g, name: "generated") } }
                Text("Five rows closest to \(number(wanted))").font(.callout.weight(.medium))
                DataGrid(table: g.leading(["Prediction", "Lower", "Upper"]).select(rows: InverseDesigner.nearest(p, to: wanted)), predicted: "Prediction", extra: ["Lower", "Upper"])
            }
        }
    }
    private func create() {
        let t = EidoCore.Table(columns: e.features.columns.filter { c in m.fields.contains { $0.name == c.name } }), k = kind, n = count, q = o, id = store.currentID
        store.run("Generating \(n) rows", { try m.score(try Synthesizer.generate(t, k, count: n, options: q)) }) { if store.currentID == id { store.generated = $0 } }
    }
}

// MARK: - Self check

/// With EIDO_DEMO=<folder>, walks through the app on a data file and saves a picture of every screen.
/// EIDO_ALL=1 adds every chart and panel. EIDO_SIZE=1040x700 sets the window size and EIDO_LOOK=light or dark the appearance.
/// An app may capture its own window, so it needs no screen recording permission.
enum DemoMode {
    @MainActor static var pending = 0     // charts still being calculated
    @MainActor static func runIfRequested(_ s: Store) async {
        let env = ProcessInfo.processInfo.environment
        guard let folder = env["EIDO_DEMO"], let data = env["EIDO_DATA"] else { return }
        let all = env["EIDO_ALL"] != nil
        func idle() async { try? await Task.sleep(for: .milliseconds(300)); while s.busy != nil || pending > 0 { try? await Task.sleep(for: .milliseconds(200)) }; try? await Task.sleep(for: .seconds(1.5)) }
        func shoot(_ n: String) {
            guard let w = NSApp.windows.first(where: { $0.isVisible }), let rep = picture(w) else { print("DEMO no window"); return }
            try? rep.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: folder).appendingPathComponent(n + ".png"))
            print("DEMO", n, s.error ?? "ok")
        }
        func shootBottom(_ n: String) async {
            func scrolls(_ v: NSView) -> [NSScrollView] { ((v as? NSScrollView).map { [$0] } ?? []) + v.subviews.flatMap(scrolls) }
            guard let root = NSApp.windows.first(where: { $0.isVisible })?.contentView,
                  let page = scrolls(root).filter({ ($0.documentView?.frame.height ?? 0) > $0.contentSize.height + 1 }).max(by: { $0.frame.width * $0.frame.height < $1.frame.width * $1.frame.height }), let d = page.documentView else { return }
            page.contentView.scroll(to: NSPoint(x: 0, y: d.isFlipped ? d.frame.height - page.contentSize.height + page.contentInsets.bottom : 0)); page.reflectScrolledClipView(page.contentView)
            await idle(); shoot(n)
        }
        func tour(_ tabs: [Int], _ name: String) async { for t in tabs { s.demoTab = t; await idle(); shoot("\(name)-\(t)") }; s.demoTab = 0; await idle() }
        if let l = env["EIDO_LOOK"] { NSApp.appearance = NSAppearance(named: l == "light" ? .aqua : .darkAqua) }
        if let z = env["EIDO_SIZE"]?.split(separator: "x").compactMap({ Double($0) }), z.count == 2 { NSApp.windows.first { $0.isVisible }?.setContentSize(NSSize(width: z[0], height: z[1])) }
        if env["EIDO_NOINSPECTOR"] != nil { s.inspector = false }
        await idle(); shoot("0-welcome")
        s.load(URL(fileURLWithPath: data)); await idle(); shoot("1-data")
        if let t = env["EIDO_TASK"], let k = Store.TaskKind(rawValue: t) { s.task = k }
        if s.task == .clustering { s.config.ignored = [s.target] }      // the known answer must not shape the clusters
        s.section = .explore; await idle(); shoot("2-explore"); s.demoTab = 1; await idle(); shoot("2-explore-more"); s.demoTab = 0
        if all { await tour(Array(2..<12), "2-explore"); s.demoTab = 12; await idle(); await shootBottom("2-explore-column"); s.demoTab = 0 }
        s.section = .prepare; await idle(); shoot("3-prepare"); s.prepare(); await idle()
        s.section = .train; await idle()
        if s.task == .clustering {
            s.cluster("kmeans", k: 3); await idle(); shoot("4-train"); s.section = .analyze; await idle(); shoot("5-analyze")
            if all { await tour(Array(101..<106), "5-analyze") }
        } else if let e = s.experiment {
            s.compare(["lightgbm", "catboost", "rf", "et", "ridge", "lr", "knn"], folds: nil, crossValidation: true, metric: e.metrics[0]); await idle()
            s.autoBlend(e.metrics[0]); await idle()
            s.train(.single("et", [:])); await idle(); shoot("4-train")
            if all { await tour([21, 22, 23], "4-train") }
            s.section = .analyze; await idle(); shoot("5-analyze")
            s.demoTab = 1; await idle(); try? await Task.sleep(for: .seconds(2)); shoot("6-explain"); await shootBottom("6-explain-more")
            if all { await tour([11, 12, 13], "6-explain"); await tour(Array(101..<(e.objective.isClassification ? 111 : 107)), "5-analyze") }
        }
        s.demoTab = 0
        s.section = .predict; await idle(); s.demoTab = 1; await idle(); shoot("7-predict"); s.demoTab = 0
        if s.task == .regression { s.section = .design; await idle(); s.demoTab = 1; await idle(); shoot("8-design"); await shootBottom("8-design-more") }
        if all && s.task == .regression { await tour([2], "8-design") }
        NSApp.terminate(nil)
    }
    /// The window server's picture includes the sidebar and title bar, which cacheDisplay leaves blank.
    /// The function is gone from the newest SDKs but still in the system, so debug builds look it up by name.
    /// Release builds never call it.
    @MainActor private static func picture(_ w: NSWindow) -> NSBitmapImageRep? {
        #if DEBUG
        typealias Capture = @convention(c) (CGRect, UInt32, UInt32, UInt32) -> Unmanaged<CGImage>?
        if let f = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "CGWindowListCreateImage"),
           let image = unsafeBitCast(f, to: Capture.self)(.null, 1 << 3, UInt32(w.windowNumber), 1)?.takeRetainedValue() { return NSBitmapImageRep(cgImage: image) }
        #endif
        guard let v = w.contentView, let rep = v.bitmapImageRepForCachingDisplay(in: v.bounds) else { return nil }
        v.cacheDisplay(in: v.bounds, to: rep)
        return rep
    }
}
