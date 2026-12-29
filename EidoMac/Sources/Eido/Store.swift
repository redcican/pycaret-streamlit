import SwiftUI
import UniformTypeIdentifiers
import EidoCore

struct ModelEntry: Identifiable {
    let id = UUID()
    let model: TrainedModel
    let cv: CVResult?
    var opened = false      // from a file, so it may expect other columns than the current data
}

@MainActor @Observable
final class Store {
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
    enum TaskKind: String, CaseIterable, Identifiable { case regression = "Regression", classification = "Classification", clustering = "Clustering"; var id: String { rawValue } }

    var section = Section.data
    var table: EidoCore.Table?
    var fileName: String?
    var task = TaskKind.regression { didSet { if task != oldValue { invalidate() } } }
    var target = "" { didSet { if target != oldValue { config.ignored.remove(target); invalidate() } } }
    var config = PrepConfig() { didSet { if config != oldValue { invalidate() } } }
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
    var generated: EidoCore.Table?
    var scored: EidoCore.Table?

    var demoTab = 0             // lets the self check switch tabs
    var busy: String?
    var progress: Double?
    var error: String?
    private var job: Task<Void, Never>?
    private var ticket = 0

    var current: ModelEntry? { models.first { $0.id == currentID } }
    var objective: Objective? { experiment?.objective }
    var defaultMetric: Metric { task == .classification ? Metric.classification[0] : Metric.regression[0] }
    func badge(_ s: Section) -> Int { s == .train ? (task == .clustering ? 0 : models.count) : 0 }

    /// Results describe one setup, so changing the setup clears them.
    private func invalidate() {
        cancel()
        experiment = nil; study = nil; leaderboard = []; trials = []; models = []; currentID = nil
        clusters = nil; clusterTuning = []; generated = nil; scored = nil
    }

    // MARK: Background work

    func run<T>(_ label: String, _ work: @escaping () throws -> T, then done: @escaping @MainActor (T) -> Void) {
        cancel()
        ticket += 1
        let mine = ticket
        busy = label; progress = nil
        job = Task.detached(priority: .userInitiated) { [weak self] in
            let r = Result { try work() }
            let stopped = Task.isCancelled
            await self?.finish(mine, r, stopped, done)
        }
    }
    private func finish<T>(_ mine: Int, _ r: Result<T, Error>, _ stopped: Bool, _ done: (T) -> Void) {
        guard mine == ticket else { return }
        busy = nil; progress = nil
        switch r {
        case .success(let v): if !stopped { done(v) }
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
        run("Reading \(url.lastPathComponent)", { let t = try EidoCore.Table.load(url); return (t, DataProfile(t)) }) { [self] r in
            invalidate()
            table = r.0; profile = r.1; fileName = url.lastPathComponent
            config = PrepConfig()
            target = r.0.names.last ?? ""
            if let c = r.0[target] {
                let distinct = Set(c.strings.compactMap { $0 }).count
                task = !c.isNumeric || distinct <= 10 ? .classification : .regression
            }
            section = .data
            after?()
        }
    }
    static func sample(_ name: String) -> URL? { Bundle.main.url(forResource: name, withExtension: "csv") }

    // MARK: Setup and training

    func prepare(then after: (@MainActor () -> Void)? = nil) {
        guard let table else { return }
        let c = config, t = target, kind = task
        run("Preparing data", { () -> (Experiment?, ClusterStudy?) in
            kind == .clustering ? (nil, try ClusterStudy(table: table, config: c)) : (try Experiment(table: table, target: t, classification: kind == .classification, config: c), nil)
        }) { [self] r in
            experiment = r.0; study = r.1
            leaderboard = []; trials = []; models = []; currentID = nil; clusters = nil
            after?()
        }
    }
    func compare(_ ids: Set<String>, folds: Int?, crossValidation: Bool, metric: Metric, then after: (@MainActor () -> Void)? = nil) {
        guard let e = experiment else { return }
        leaderboard = []
        let total = Double(ids.count)
        let add: (LeaderboardRow) -> Void = { [weak self, mine = ticket + 2] row in
            DispatchQueue.main.async { MainActor.assumeIsolated {
                guard let s = self, s.ticket == mine else { return }
                s.leaderboard.append(row); s.progress = Double(s.leaderboard.count) / total; s.busy = "Comparing models: \(row.name) done"
            } }
        }
        run("Comparing \(ids.count) models", { try e.compare(Array(ids), folds: folds, crossValidation: crossValidation, onRow: add) }) { _ in after?() }
    }
    func train(_ r: Recipe, cv known: CVResult? = nil, folds: Int? = nil, crossValidation: Bool = true, then after: (@MainActor () -> Void)? = nil) {
        guard let e = experiment else { return }
        run("Training \(r.title(e.objective))", { () -> ModelEntry in
            let cv = try known ?? (crossValidation ? e.crossValidate(r, folds: folds) : nil)
            return ModelEntry(model: try e.train(r, cv: cv), cv: cv)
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
            return ModelEntry(model: try e.train(r, cv: cv), cv: cv)
        }) { [self] m in models.insert(m, at: 0); currentID = m.id }
    }
    func autoBlend(_ metric: Metric) {
        guard let e = experiment else { return }
        let rows = leaderboard
        run("Building the best blend", { () -> ModelEntry in
            guard let r = e.bestBlend(rows, metric: metric) else { throw EidoError("Compare at least two models with cross validation first.") }
            let cv = try e.crossValidate(r)
            return ModelEntry(model: try e.train(r, cv: cv), cv: cv)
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
        let e = current?.opened == true ? nil : experiment
        run("Saving model", { try (finalize ? e.map { try $0.finalize(m) } ?? m : m).save(to: u) }) { _ in }
    }
    func openModel() {
        guard let u = chooseFile([Self.modelType]) else { return }
        openModel(at: u)
    }
    /// Models of another task need another setup, which clears the trained ones. Ask first.
    private func mayReplaceWork(_ kind: TaskKind) -> Bool {
        if !models.contains(where: { !$0.opened }) && clusters == nil { return true }
        let a = NSAlert()
        a.messageText = "Open a \(kind.rawValue.lowercased()) model?"
        a.informativeText = "This switches the task from \(task.rawValue.lowercased()) and clears the models you trained here. Save the ones you want to keep first."
        a.addButton(withTitle: "Cancel"); a.addButton(withTitle: "Open and Clear")
        return a.runModal() == .alertSecondButtonReturn
    }
    func openModel(at u: URL) {
        run("Opening model", { () -> (TrainedModel?, TrainedClusters?) in
            if let c = try? TrainedClusters.load(u) { return (nil, c) }
            return (try TrainedModel.load(u), nil)
        }) { [self] r in
            let kind = r.1 != nil ? TaskKind.clustering : (r.0!.objective.isClassification ? .classification : .regression)
            guard kind == task || mayReplaceWork(kind) else { return }
            if let c = r.1 { task = .clustering; study = nil; clusters = c; section = .predict }   // no study: its rows are not the ones clustered
            guard let m = r.0 else { return }
            let entry = ModelEntry(model: m, cv: nil, opened: true)
            task = kind
            models.insert(entry, at: 0); currentID = entry.id; section = .predict
        }
    }
}
