import XCTest
@testable import EidoCore

/// Runs the engine on real files. Skipped unless EIDO_STRESS names a folder that holds datasets.json.
/// EIDO_STRESS_IDS=9,31 picks datasets, EIDO_STRESS_LIMIT=60 sets the seconds one model may take and
/// EIDO_STRESS_METHODS=rf,lr picks methods, EIDO_STRESS_PART=read stops after loading.
/// EIDO_STRESS_PART=flow runs comparison, tuning, blend, explanation and saving instead of every method. Use a release build, and one process per file to read peak memory.
final class StressTests: XCTestCase {
    struct Item: Decodable { let id: Int, name: String, task: String, file: String, target: String, ignored: [String], rows: Int, columns: Int }
    // systemUptime stands still while the Mac sleeps, so a nap does not count as a slow model.
    private func timed<T>(_ f: () throws -> T) rethrows -> (T, Double) { let s = ProcessInfo.processInfo.systemUptime, r = try f(); return (r, ProcessInfo.processInfo.systemUptime - s) }
    private var peak: Double { var u = rusage(); getrusage(RUSAGE_SELF, &u); return Double(u.ru_maxrss) / 1e9 }
    private func f(_ v: Double, _ d: Int = 2) -> String { String(format: "%.\(d)f", v) }
    private func wanted(_ id: String) -> Bool { ProcessInfo.processInfo.environment["EIDO_STRESS_METHODS"].map { $0.split(separator: ",").contains(Substring(id)) } ?? true }
    private func say(_ s: String) { print("STRESS", s); fflush(stdout) }

    func testRealFiles() throws {
        let env = ProcessInfo.processInfo.environment
        guard let dir = env["EIDO_STRESS"] else { throw XCTSkip("Set EIDO_STRESS to a folder of datasets") }
        let root = URL(fileURLWithPath: dir), limit = Double(env["EIDO_STRESS_LIMIT"] ?? "") ?? 60
        let ids = env["EIDO_STRESS_IDS"].map { Set($0.split(separator: ",").compactMap { Int($0) }) }
        for d in try JSONDecoder().decode([Item].self, from: Data(contentsOf: root.appendingPathComponent("datasets.json"))) where ids?.contains(d.id) ?? true {
            let (t, load) = try timed { try Table.load(root.appendingPathComponent(d.file)) }
            let missing = t.columns.reduce(0) { $0 + $1.missing }, text = t.columns.filter { !$0.isNumeric }.count
            say("\(d.id) READ \(d.file) rows \(t.rowCount)/\(d.rows) columns \(t.columns.count)/\(d.columns) text \(text) missing \(missing) load \(f(load))s peak \(f(peak))GB")
            XCTAssertEqual(t.columns.count, d.columns, d.file)
            XCTAssertTrue(d.target.isEmpty || t[d.target] != nil, "\(d.file): no column \(d.target)")
            for c in d.ignored { XCTAssertNotNil(t[c], "\(d.file): no column \(c)") }
            if env["EIDO_STRESS_PART"] == "read" { continue }
            let (p, profile) = timed { DataProfile(t) }
            let cls = d.task == "classification", ignored = Set(d.ignored)
            let (checks, check) = timed { DataChecks.run(t, profile: p, target: d.target.isEmpty ? nil : d.target, classification: cls, ignored: ignored) }
            say("\(d.id) CHECK profile \(f(profile))s checks \(f(check))s found \(checks.map(\.title)) peak \(f(peak))GB")
            var c = PrepConfig(); c.ignored = ignored
            if env["EIDO_STRESS_PART"] == "flow" { try workflow(d, t, c, cls) }
            else if d.task == "clustering" { try clusters(d, t, c, limit) } else { try models(d, t, c, cls, limit) }
        }
    }

    private func models(_ d: Item, _ t: Table, _ c: PrepConfig, _ cls: Bool, _ limit: Double) throws {
        var c = c
        if cls { c.stratifySplit = true; c.foldStrategy = .stratified }
        let (e, prep) = try timed { try Experiment(table: t, target: d.target, classification: cls, config: c) }
        say("\(d.id) PREP \(f(prep))s train \(e.Xtrain.rows) x \(e.Xtrain.cols) holdout \(e.Xtest.rows) folds \(e.scheme) peak \(f(peak))GB")
        let main = e.metrics[0], base = e.baselineHoldout[main.id] ?? .nan
        say("\(d.id) GUESS \(main.id) \(f(base, 4))")
        var rng = SeededRandom(1)
        let order = Array(0..<e.Xtrain.rows).shuffled(using: &rng)
        for a in Catalog.algorithms(for: e.objective) where wanted(a.id) {
            // Growing slices show how the time scales, so a model that would run for hours is stopped before it starts.
            var last: (n: Int, s: Double)?, note = ""
            for n in [1000, 4000, 16_000, 64_000, 256_000].filter({ $0 < order.count / 2 }) + [order.count] {
                if let l = last {
                    let guess = l.s * pow(Double(min(n, a.rowLimit)) / Double(min(l.n, a.rowLimit)), 1.3)
                    if guess > limit { note = "STOPPED before \(n) rows, about \(Int(guess))s"; break }
                }
                do {
                    let rows = n == order.count ? nil : Array(order.prefix(n)).sorted()
                    let X = rows.map { e.Xtrain.selectRows($0) } ?? e.Xtrain, y = rows.map { $0.map { e.zTrain[$0] } } ?? e.zTrain
                    if cls && Set(y).count < e.objective.outputs { last = nil; continue }
                    let (m, fit) = try timed { try Recipe.single(a.id, [:]).fit(X, y, e.objective, seed: 42) }
                    last = (n, fit)
                    if n == order.count {
                        let (q, use) = timed { m.predict(e.Xtest) }
                        let bad = q.data.contains { !$0.isFinite }, s = Metrics.score(e.yTest, e.restore(q), e.objective)
                        note = "fit \(f(fit))s predict \(f(use))s \(e.metrics.prefix(2).map { "\($0.id) \(f(s[$0.id] ?? .nan, 4))" }.joined(separator: " "))\(bad ? " NOT FINITE" : "")"
                    }
                } catch { note = "FAILED at \(n) rows: \(error.localizedDescription)"; break }
            }
            say("\(d.id) MODEL \(a.id) \(note) peak \(f(peak))GB")
        }
    }

    private func clusters(_ d: Item, _ t: Table, _ c: PrepConfig, _ limit: Double) throws {
        let (s, prep) = try timed { try ClusterStudy(table: t, config: c) }
        say("\(d.id) PREP \(f(prep))s \(s.X.rows) x \(s.X.cols) peak \(f(peak))GB")
        var rng = SeededRandom(1)
        let order = Array(0..<s.X.rows).shuffled(using: &rng)
        for a in ClusterAlgorithm.all where wanted(a.id) {
            var last: (n: Int, s: Double)?, note = ""
            for n in [1000, 4000, 16_000, 64_000, 256_000].filter({ $0 < order.count / 2 }) + [order.count] {
                if let l = last { let guess = l.s * pow(Double(n) / Double(l.n), 1.1); if guess > limit { note = "STOPPED before \(n) rows, about \(Int(guess))s"; break } }
                do {
                    if n < order.count {
                        let X = s.X.selectRows(Array(order.prefix(n)))
                        last = (n, try timed { _ = try Clusterers.fit(a.id, X, k: 4) }.1); continue
                    }
                    let (m, fit) = try timed { try s.fit(a.id, k: 4) }
                    note = "fit \(f(fit))s clusters \(m.model.clusterCount) noise \(m.model.labels.filter { $0 < 0 }.count) silhouette \(f(m.scores["Silhouette"] ?? .nan, 3))"
                } catch { note = "FAILED at \(n) rows: \(error.localizedDescription)"; break }
            }
            say("\(d.id) CLUSTER \(a.id) \(note) peak \(f(peak))GB")
        }
    }

    /// What a person does with one file, with cross validation, as the app does it.
    private func workflow(_ d: Item, _ t: Table, _ c: PrepConfig, _ cls: Bool) throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("stress-\(d.id).eidomodel")
        defer { try? FileManager.default.removeItem(at: file) }
        let some = t.select(rows: Array(0..<min(1000, t.rowCount)))
        func step<T>(_ n: String, _ f: () throws -> T) rethrows -> T { let (r, s) = try timed(f); say("\(d.id) FLOW \(n) \(self.f(s))s peak \(self.f(peak))GB"); return r }
        if d.task == "clustering" {
            let s = try step("prepare") { try ClusterStudy(table: t, config: c) }
            var k = 0; k = try step("tune k-means 2 to 6") { try s.tune("kmeans", range: 2...6, supervised: nil, folds: 5) { _, _ in } }
            let m = try step("k-means with \(k)") { try s.fit("kmeans", k: k) }
            try step("save and open") { try m.save(to: file); let o = try TrainedClusters.load(file); XCTAssertEqual(try o.score(some).columns.last, try m.score(some).columns.last) }
            return
        }
        var c = c
        if cls { c.stratifySplit = true; c.foldStrategy = .stratified }
        let e = try step("prepare") { try Experiment(table: t, target: d.target, classification: cls, config: c) }, main = e.metrics[0]
        _ = try step("score a plain guess, 3 folds") { try e.baseline(folds: 3) }
        var rows = [LeaderboardRow]()
        try step("compare 5 models, 3 folds, \(e.lanes) at a time") { try e.compare(["lightgbm", "xgboost", "dt", "lr", "ridge"], folds: 3) { rows.append($0) } }
        for r in rows { say("\(d.id) FLOW   \(r.id) \(main.id) \(f(r.result?.mean[main.id] ?? .nan, 4)) \(r.failure ?? "")") }
        var o = TuneOptions(metric: main); o.iterations = 5; o.folds = 3
        let (r, cv) = try step("tune a decision tree, 5 trials") { try e.tune("dt", options: o) { _ in } }
        say("\(d.id) FLOW   tuned \(f(cv.mean[main.id] ?? .nan, 4))")
        _ = r
        if let b = step("best blend", { e.bestBlend(rows, metric: main) }) { say("\(d.id) FLOW   \(b.title(e.objective))") }
        let m = try step("train LightGBM-style") { try e.train(.single("lightgbm", [:])) }
        let X = e.Xtest.selectRows(Array(0..<min(200, e.Xtest.rows)))
        let x = step("explain 200 rows") { Explainer.shap(m, X, background: e.Xtrain.selectRows(Array(0..<100))) }
        XCTAssertFalse(x.values.data.contains { !$0.isFinite })
        try step("save, open and predict 1,000 rows") {
            try m.save(to: file)
            XCTAssertEqual(try TrainedModel.load(file).score(some), try m.score(some))
        }
    }
}
