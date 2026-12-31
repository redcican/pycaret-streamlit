import SwiftUI
import UniformTypeIdentifiers
import EidoCore

struct ModelEntry: Identifiable {
    let id = UUID()
    var model: TrainedModel
    let cv: CVResult?
    var experiment: Experiment?     // the data and settings it was trained with. Nil when it came from a file, so it may expect other columns
    var checks: [DataCheck]?        // the warnings of its time, once the columns in use have changed
    var opened: Bool { experiment == nil }
}

/// Everything set in the Train inspector. It lives in the store, so it survives a visit to another step.
struct TrainOptions {
    enum Mode: String, CaseIterable {
        case compare = "Compare", single = "One Model", tune = "Tune", ensemble = "Ensemble"
        var icon: String { switch self { case .compare: return "list.number"; case .single: return "cube"; case .tune: return "dial.medium"; case .ensemble: return "square.stack.3d.up" } }
    }
    enum Kind: String, CaseIterable { case bagging = "Bagging", boosting = "Boosting", blend = "Blend", stack = "Stack" }
    var mode = Mode.compare
    var metric = ""
    var chosen = Set<String>()
    var id = "lightgbm", params = Params()
    var tuneID = "lightgbm", tune = TuneOptions(metric: Metric.regression[0])
    var kind = Kind.stack, base = "dt", count = 10, layer = Set<String>(), meta = "ridge", pass = true
}

@MainActor @Observable
final class Store {
    static let shared = Store()
    enum Section: String, CaseIterable, Identifiable {
        case data = "Data", explore = "Explore", prepare = "Prepare", train = "Train", analyze = "Analyze", predict = "Predict", design = "Inverse Design"
        var id: String { rawValue }
        var icon: String {
            switch self {
            case .data: return "tablecells"
            case .explore: return "chart.bar.xaxis"
            case .prepare: return "slider.horizontal.3"
            case .train: return "cpu"
            case .analyze: return "chart.xyaxis.line"
            case .predict: return "sparkles"
            case .design: return "scope"
            }
        }
    }
    enum TaskKind: String, CaseIterable, Identifiable { case regression = "Regression", classification = "Classification", clustering = "Clustering"
        var id: String { rawValue }
        var icon: String { switch self { case .regression: return "chart.line.uptrend.xyaxis"; case .classification: return "tag"; case .clustering: return "circle.hexagongrid" } }
        var hint: String { switch self { case .regression: return "Predict a number, such as a price or a measurement"; case .classification: return "Predict which group a row belongs to"; case .clustering: return "Find natural groups, with nothing to predict" } }
    }

    var section = Section.data
    var table: EidoCore.Table? { didSet { loads += 1 } }
    private(set) var loads = 0       // tells results of one table from those of the next, even when the file has the same name
    var fileName: String?
    var task = TaskKind.regression {
        didSet {
            guard task != oldValue else { return }
            matchFolds(); clearWork(); refreshChecks()
        }
    }
    var target = "" { didSet { if target != oldValue { config.ignored.remove(target); clearWork(); refreshChecks() } } }
    static var defaults: PrepConfig { var c = PrepConfig(); c.repeatBelow = 500; c.folds = 0; return c }
    /// Changing a setting keeps every result. The next training run prepares the data again.
    var config = Store.defaults {
        didSet {
            guard config.ignored != oldValue.ignored else { return }
            for i in models.indices where models[i].checks == nil { models[i].checks = checks }
            refreshChecks()
        }
    }
    private var prepared: PrepConfig?       // the settings behind the current experiment
    /// The settings have changed since the data was prepared.
    var stale: Bool { prepared != nil && prepared != config }
    var isPrepared: Bool { (experiment != nil || study != nil) && !stale }
    var profile: DataProfile?

    var experiment: Experiment?
    var study: ClusterStudy?
    var leaderboard: [LeaderboardRow] = []
    var trials: [TrialRecord] = []
    var trialMetric = ""
    var models: [ModelEntry] = []
    // Scored and generated rows belong to one model, so they go when it changes.
    var currentID: UUID? { didSet { if currentID != oldValue { scored = nil; generated = nil } } }
    var clusters: TrainedClusters? { didSet { if clusters?.created != oldValue?.created { scored = nil } } }
    var clusterTuning: [(k: Int, score: Double)] = []
    var baseline: CVResult?         // what guessing scores, with the folds of the leaderboard
    var checks: [DataCheck] = []
    var options = TrainOptions()
    var inspector = true
    var showExamples = false
    var designTab = 0
    var generated: EidoCore.Table?
    var scored: Scored?
    /// A file with its predictions, which are the last columns.
    struct Scored: Sendable {
        let id = UUID(), table: EidoCore.Table, answers: [String]
        init(_ t: EidoCore.Table, inputs: Int) { table = t; answers = Array(t.names.dropFirst(inputs)) }
    }

    var demoTab = 0             // lets the self check switch tabs
    var busy: String?
    var busyIn: Section?
    var progress: Double?
    var error: String?
    private var job: Task<Void, Never>?
    private var ticket = 0

    var current: ModelEntry? { models.first { $0.id == currentID } }
    var objective: Objective? { experiment?.objective }
    /// The share of the most common class, when it is so large that accuracy would reward always guessing it.
    var unevenShare: Double? {
        guard let e = experiment, e.objective.isClassification else { return nil }
        var n = [Double](repeating: 0, count: e.classes.count)
        for v in e.yTrain { n[Int(v)] += 1 }
        let top = (n.max() ?? 0) / Double(max(1, e.yTrain.count))
        return top >= 0.75 ? top : nil
    }
    private(set) var uneven: Double?        // the same, worked out once for each preparation
    var defaultMetric: Metric { task == .classification ? Metric.classification[uneven == nil ? 0 : 1] : Metric.regression[0] }
    /// The metric chosen for ranking, or the usual one for the task.
    var rankMetric: Metric { (objective.map(Metric.all(for:)) ?? []).first { $0.id == options.metric } ?? defaultMetric }
    var canBlend: Bool { busy == nil && !stale && blendable.count > 1 }
    /// The steps that make sense for the task.
    var steps: [Section] { Section.allCases.filter { $0 != .design || task == .regression } }
    var stepGroups: [(String, [Section])] { [("Data", [.data, .explore, .prepare]), ("Model", [.train, .analyze]), ("Use", steps.filter { $0 == .predict || $0 == .design })] }
    func isDone(_ s: Section) -> Bool {
        switch s {
        case .data: return table != nil
        case .prepare: return isPrepared
        case .train: return clusters != nil || !models.isEmpty
        default: return false
        }
    }
    func step(_ d: Int) { let a = steps, i = (a.firstIndex(of: section) ?? 0) + d; if a.indices.contains(i) { section = a[i] } }
    func open(_ u: URL) { if u.pathExtension.lowercased() == "eidomodel" { openModel(at: u) } else { section = .data; load(u) } }

    /// Results answer one question about one file, so they go when either changes.
    private func clearWork() {
        cancel()
        prepared = nil
        if !steps.contains(section) { section = .predict }
        experiment = nil; study = nil; leaderboard = []; baseline = nil; trials = []; models = []; currentID = nil
        clusters = nil; clusterTuning = []; generated = nil; scored = nil
    }

    /// Rare classes would otherwise be missing from some folds.
    private func matchFolds() {
        config.stratifySplit = task == .classification
        if config.foldStrategy != .group { config.foldStrategy = task == .classification ? .stratified : .kfold }
    }
    func resetConfig() { let kept = config.ignored; config = Store.defaults; config.ignored = kept; matchFolds() }

    // MARK: Changing the question

    private static func naturalTask(_ c: Column) -> TaskKind {
        if !c.isNumeric { return .classification }
        var seen = Set<Double>()
        for v in c.numbers where !v.isNaN { seen.insert(v); if seen.count > 10 { return .regression } }
        return .classification
    }
    /// Asks before trained models are thrown away.
    private func mayClear(_ title: String) -> Bool {
        let n = models.filter { !$0.opened }.count
        if n == 0 && clusters == nil { return true }
        let a = NSAlert()
        a.messageText = title
        a.informativeText = (n == 0 ? "This clears the clusters you found." : "This clears the \(n == 1 ? "model" : "\(n) models") you trained here.") + " Save what you want to keep first."
        a.addButton(withTitle: "Cancel"); a.addButton(withTitle: "Continue and Clear")
        return a.runModal() == .alertSecondButtonReturn
    }
    func choose(target name: String) {
        guard name != target, let c = table?[name], mayClear("Predict \(name) instead?") else { return }
        target = name
        if task != .clustering { task = Store.naturalTask(c) }
    }
    func choose(task kind: TaskKind) {
        guard kind != task, mayClear("Switch to \(kind.rawValue.lowercased())?") else { return }
        // The answer to predict would shape the clusters if it stayed among the inputs.
        if kind == .clustering { config.ignored.insert(target) } else if task == .clustering { config.ignored.remove(target) }
        task = kind
    }
    /// What is being predicted, named at the top of every screen. A model from a file can have a target of its own.
    var goal: String? {
        if task == .clustering { return nil }
        if let c = current, c.opened, [.analyze, .predict, .design].contains(section) { return c.model.target }
        return table == nil || target.isEmpty ? nil : target
    }
    /// A number can be a class as well, but text can never be a regression target.
    func allows(_ kind: TaskKind) -> Bool { kind != .regression || table?[target]?.isNumeric != false }

    private var checking: Task<Void, Never>?
    /// Looks for problems in the data quietly in the background, whenever the columns or the target change.
    private func refreshChecks() {
        checking?.cancel(); checks = []
        guard let table, let profile else { return }
        let t = task == .clustering ? nil : target, kind = task == .classification, skip = config.ignored
        checking = Task { [weak self] in
            DemoMode.pending += 1; defer { DemoMode.pending -= 1 }
            try? await Task.sleep(for: .milliseconds(250))
            if Task.isCancelled { return }
            let found = await Task.detached(priority: .utility) { DataChecks.run(table, profile: profile, target: t, classification: kind, ignored: skip) }.value
            if !Task.isCancelled { self?.checks = found }
        }
    }

    // MARK: Background work

    func run<T>(_ label: String, _ work: @escaping () throws -> T, then done: @escaping @MainActor (T) -> Void) {
        cancel()
        ticket += 1
        let mine = ticket
        busy = label; progress = nil; busyIn = section
        job = Task.detached(priority: .userInitiated) { [weak self] in
            // Without this macOS slows the work down while another app is in front, or lets the Mac go to sleep.
            let activity = ProcessInfo.processInfo.beginActivity(options: .userInitiated, reason: label)
            defer { ProcessInfo.processInfo.endActivity(activity) }
            let r = Result { try work() }
            let stopped = Task.isCancelled
            await self?.finish(mine, r, stopped, done)
        }
    }
    private func finish<T>(_ mine: Int, _ r: Result<T, Error>, _ stopped: Bool, _ done: (T) -> Void) {
        guard mine == ticket else { return }
        busy = nil; progress = nil
        switch r {
        case .success(let v): if !stopped { done(v); if !NSApp.isActive { NSApp.requestUserAttention(.informationalRequest) } }
        case .failure(let e): if !stopped && !(e is CancellationError) { error = e.localizedDescription }
        }
    }
    func cancel() { job?.cancel(); job = nil; ticket += 1; busy = nil; progress = nil }

    // MARK: Data

    static let dataTypes: [UTType] = [.commaSeparatedText, .tabSeparatedText, UTType(filenameExtension: "xlsx") ?? .spreadsheet, .plainText]
    static let modelType = UTType(filenameExtension: "eidomodel") ?? .data

    func chooseFile(_ types: [UTType]) -> URL? {
        let p = NSOpenPanel(); p.allowedContentTypes = types
        return p.runModal() == .OK ? p.url : nil
    }
    func openData() { if let u = chooseFile(Self.dataTypes) { load(u) } }
    func load(_ url: URL, then after: (@MainActor () -> Void)? = nil) {
        guard mayClear("Open \(url.lastPathComponent)?") else { return }
        run("Reading \(url.lastPathComponent)", { let t = try EidoCore.Table.load(url); return (t, DataProfile(t)) }) { [self] r in
            clearWork(); checks = []
            table = r.0; profile = r.1; fileName = url.lastPathComponent
            config = Store.defaults
            target = r.0.names.last ?? ""
            if let c = r.0[target] {
                task = Store.naturalTask(c)
            }
            matchFolds(); refreshChecks()
            section = .data
            after?()
        }
    }

    // MARK: Setup and training

    func prepare(then after: (@MainActor () -> Void)? = nil) {
        guard let table else { return }
        let c = config, t = target, kind = task
        run("Preparing data", { () -> (Experiment?, ClusterStudy?) in
            kind == .clustering ? (nil, try ClusterStudy(table: table, config: c)) : (try Experiment(table: table, target: t, classification: kind == .classification, config: c), nil)
        }) { [self] r in
            experiment?.releaseFolds()          // models trained with it stay, and large files need the room
            experiment = r.0; study = r.1; prepared = c; uneven = unevenShare
            leaderboard = []; baseline = nil; trials = []; clusters = nil; clusterTuning = []
            after?()
        }
    }
    /// Prepares the data first when that has not been done with the current settings.
    func whenPrepared(_ go: @escaping @MainActor () -> Void) { if isPrepared { go() } else { prepare(then: go) } }
    /// The way from the data to trained models in one step.
    func startTraining() {
        section = .train
        if task == .clustering { whenPrepared {}; return }
        options.mode = .compare
        if isPrepared && !leaderboard.isEmpty { return }
        runTraining()
    }
    /// The model with the best score, trained and selected, so that the next steps can start right away.
    private func trainBest() {
        let m = rankMetric
        let rows = leaderboard.filter { $0.result != nil }.sorted { m.isBetter($0.result!.mean[m.id] ?? .nan, than: $1.result!.mean[m.id] ?? .nan) }
        guard let best = rows.first else { return }
        options.tuneID = best.id
        if options.layer.isEmpty { options.layer = Set(rows.prefix(3).map(\.id)) }
        use(best)
    }
    /// Trains a compared model for use, or selects it when that has been done.
    func use(_ row: LeaderboardRow) {
        if let m = models.first(where: { $0.experiment === experiment && $0.model.recipe == row.recipe }) { currentID = m.id; return }
        train(row.recipe, cv: row.result?.folds.count ?? 0 > 1 ? row.result : nil)
    }
    func compare(_ ids: Set<String>, folds: Int?, crossValidation: Bool, metric: Metric, then after: (@MainActor () -> Void)? = nil) {
        guard let e = experiment else { return }
        leaderboard = []; baseline = nil
        let total = Double(ids.count)
        let add: (LeaderboardRow) -> Void = { [weak self, mine = ticket + 2] row in
            DispatchQueue.main.async { MainActor.assumeIsolated {
                guard let s = self, s.ticket == mine else { return }
                s.leaderboard.append(row); s.progress = Double(s.leaderboard.count) / total; s.busy = "Comparing models: \(row.name) done"
            } }
        }
        let base: (CVResult) -> Void = { [weak self, mine = ticket + 2] b in
            DispatchQueue.main.async { MainActor.assumeIsolated { if let s = self, s.ticket == mine { s.baseline = b } } }
        }
        run("Comparing \(ids.count) models", {
            if crossValidation, let b = try? e.baseline(folds: folds) { base(b) }
            try e.compare(Array(ids), folds: folds, crossValidation: crossValidation, onRow: add)
        }) { [self] _ in if let after { after() } else { trainBest() } }
    }
    func train(_ r: Recipe, cv known: CVResult? = nil, folds: Int? = nil, crossValidation: Bool = true, then after: (@MainActor () -> Void)? = nil) {
        guard let e = experiment else { return }
        run("Training \(r.title(e.objective))", { () -> ModelEntry in
            let cv = try known ?? (crossValidation ? e.crossValidate(r, folds: folds) : nil)
            return ModelEntry(model: try e.train(r, cv: cv), cv: cv, experiment: e)
        }) { [self] m in models.insert(m, at: 0); currentID = m.id; after?() }
    }
    func tune(_ id: String, options: TuneOptions) {
        guard let e = experiment else { return }
        trials = []; trialMetric = options.metric.id
        let total = Double(options.iterations + 1)
        let add: (TrialRecord) -> Void = { [weak self, mine = ticket + 2] t in
            DispatchQueue.main.async { MainActor.assumeIsolated {
                guard let s = self, s.ticket == mine else { return }
                s.trials.append(t); s.progress = min(1, Double(s.trials.count) / total)
            } }
        }
        run("Tuning \(Catalog.find(id, e.objective)?.name ?? id)", { () -> ModelEntry in
            let (r, cv) = try e.tune(id, options: options, onTrial: add)
            var m = try e.train(r, cv: cv)
            if case .single(_, let p) = r, p != Catalog.find(id, e.objective)?.defaults { m.name += " (tuned)" }
            return ModelEntry(model: m, cv: cv, experiment: e)
        }) { [self] m in models.insert(m, at: 0); currentID = m.id }
    }
    /// Compared models plus trained ones with their own settings, such as tuned models.
    private var blendable: [LeaderboardRow] {
        let known = leaderboard.filter { $0.result.map { $0.folds.count > 1 } ?? false }
        return known + models.compactMap { m in
            guard m.experiment === experiment, let cv = m.cv, !known.contains(where: { $0.recipe == m.model.recipe }) else { return nil }
            if case .blend = m.model.recipe { return nil }
            return LeaderboardRow(id: m.id.uuidString, name: m.model.name, recipe: m.model.recipe, result: cv, failure: nil)
        }
    }
    func remove(_ id: UUID) {
        models.removeAll { $0.id == id }
        if currentID == id { currentID = models.first?.id }
    }
    func rename(_ id: UUID, _ name: String) {
        let n = name.trimmingCharacters(in: .whitespaces)
        if !n.isEmpty, let i = models.firstIndex(where: { $0.id == id }) { models[i].model.name = n }
    }
    func autoBlend(_ metric: Metric) {
        guard let e = experiment else { return }
        let rows = blendable
        run("Building the best blend", { () -> ModelEntry in
            guard let r = e.bestBlend(rows, metric: metric) else { throw EidoError("Compare at least two models with cross validation first.") }
            let cv = try e.crossValidate(r, fresh: true)      // the weights were chosen on the usual folds
            return ModelEntry(model: try e.train(r, cv: cv), cv: cv, experiment: e)
        }) { [self] m in models.insert(m, at: 0); currentID = m.id }
    }
    func cluster(_ id: String, k: Int, then after: (@MainActor () -> Void)? = nil) {
        guard let s = study else { return }
        run("Clustering", { try s.fit(id, k: k) }) { [self] in clusters = $0; after?() }
    }
    func tuneClusters(_ id: String, range: ClosedRange<Int>, supervised: (target: String, classification: Bool, estimator: String, metric: Metric)?, folds: Int) {
        guard let s = study else { return }
        clusterTuning = []
        let add: (Int, Double) -> Void = { [weak self, mine = ticket + 2] k, v in
            DispatchQueue.main.async { MainActor.assumeIsolated { if let s = self, s.ticket == mine { s.clusterTuning.append((k, v)); s.progress = Double(s.clusterTuning.count) / Double(range.count) } } }
        }
        run("Trying cluster counts", { () -> (ClusterStudy, TrainedClusters) in
            let b = try supervised.map { try s.excluding($0.target) } ?? s
            return (b, try b.fit(id, k: try b.tune(id, range: range, supervised: supervised, folds: folds, onResult: add)))
        }) { [self] r in study = r.0; clusters = r.1 }
    }

    // MARK: Saving

    func export(_ t: EidoCore.Table, name: String) {
        let p = NSSavePanel()
        p.allowedContentTypes = [.commaSeparatedText, UTType(filenameExtension: "xlsx") ?? .spreadsheet]
        p.nameFieldStringValue = name + ".csv"; p.isExtensionHidden = false
        if #available(macOS 15.0, *) { p.showsContentTypes = true }
        guard p.runModal() == .OK, let u = p.url else { return }
        run("Saving \(u.lastPathComponent)", { try t.write(to: u) }) { _ in }
    }
    func saveModel(finalize: Bool) {
        let p = NSSavePanel(); p.allowedContentTypes = [Self.modelType]
        p.nameFieldStringValue = "\(target.isEmpty ? "clusters" : target) model"
        if let c = clusters, task == .clustering {
            if p.runModal() == .OK, let u = p.url { run("Saving model", { try c.save(to: u) }) { _ in } }
            return
        }
        guard let m = current?.model, p.runModal() == .OK, let u = p.url else { return }
        let e = current?.experiment
        run("Saving model", { try (finalize ? e.map { try $0.finalize(m) } ?? m : m).save(to: u) }) { _ in }
    }
    func openModel() {
        guard let u = chooseFile([Self.modelType]) else { return }
        openModel(at: u)
    }
    func openModel(at u: URL) {
        run("Opening model", { () -> (TrainedModel?, TrainedClusters?) in
            if let c = try? TrainedClusters.load(u) { return (nil, c) }
            return (try TrainedModel.load(u), nil)
        }) { [self] r in
            let kind = r.1 != nil ? TaskKind.clustering : (r.0!.objective.isClassification ? .classification : .regression)
            guard kind == task || mayClear("Open a \(kind.rawValue.lowercased()) model?") else { return }
            if let c = r.1 { task = .clustering; study = nil; clusters = c; section = .predict }   // no study: its rows are not the ones clustered
            guard let m = r.0 else { return }
            let entry = ModelEntry(model: m, cv: nil)
            task = kind
            models.insert(entry, at: 0); currentID = entry.id; section = .predict
        }
    }
}
