import Foundation

/// How to build a model. Composable, so ensembles of ensembles work everywhere a single model does.
public indirect enum Recipe: Codable, Sendable, Equatable {
    case single(String, Params)
    case bagging(Recipe, count: Int)
    case boosting(Recipe, count: Int)
    case blend([Recipe], weights: [Double])
    case stack([Recipe], meta: Recipe, passthrough: Bool)

    public func title(_ o: Objective) -> String {
        switch self {
        case .single(let id, _): return Catalog.find(id, o)?.name ?? id
        case .bagging(let r, let n): return "Bagging \(n) × \(r.title(o))"
        case .boosting(let r, let n): return "Boosting \(n) × \(r.title(o))"
        case .blend(let r, _): return "Blend of \(r.count) models"
        case .stack(let r, let m, _): return "Stack of \(r.count) under \(m.title(o))"
        }
    }

    /// `groups` names the group of each row, so that stacking keeps groups whole in its inner folds too.
    public func fit(_ X: Matrix, _ y: [Double], _ o: Objective, groups: [String]? = nil, seed: Int) throws -> FittedModel {
        switch self {
        case .single(let id, let p):
            guard let a = Catalog.find(id, o) else { throw EidoError("\(id) is not available for this task.") }
            return try a.train(X, y, o, params: p, seed: seed)
        case .bagging(let base, let count):
            let fits = parallelMap(count) { k -> Result<FittedModel, Error> in
                var rng = SeededRandom(seed &+ k &* 997)
                var idx = (0..<X.rows).map { _ in rng.int(X.rows) }
                Recipe.coverClasses(&idx, y, o)
                return Result { try base.fit(X.selectRows(idx), idx.map { y[$0] }, o, groups: groups.map { g in idx.map { g[$0] } }, seed: seed &+ k) }
            }
            return .blend(try fits.map { try $0.get() }, weights: [Double](repeating: 1 / Double(count), count: count))
        case .boosting(let base, let count): return try Recipe.boost(base, count, X, y, o, groups, seed)
        case .blend(let rs, let w):
            guard !rs.isEmpty else { throw EidoError("Choose at least one model to blend.") }
            let s = w.reduce(0, +)
            return .blend(try rs.map { try $0.fit(X, y, o, groups: groups, seed: seed) }, weights: w.map { $0 / s })
        case .stack(let rs, let meta, let pass):
            guard !rs.isEmpty else { throw EidoError("Choose at least one first-layer model.") }
            let grouped = Set(groups ?? []).count > 1
            let folds = Folds.make(y, o, count: min(5, X.rows), strategy: grouped ? .group : (o.isClassification ? .stratified : .kfold), groups: groups, seed: seed)
            var preds = [Matrix]()
            for r in rs {
                let parts = parallelMap(folds.count) { f -> Result<Matrix, Error> in
                    let tr = Folds.others(folds, f)
                    return Result { try r.fit(X.selectRows(tr), tr.map { y[$0] }, o, groups: groups.map { g in tr.map { g[$0] } }, seed: seed).predict(X.selectRows(folds[f])) }
                }
                var m = Matrix(rows: X.rows, cols: o.outputs)
                for (f, p) in parts.enumerated() { let v = try p.get(); for (q, i) in folds[f].enumerated() { for k in 0..<v.cols { m[i, k] = v[q, k] } } }
                preds.append(m)
            }
            let metaModel = try meta.fit(FittedModel.stackFeatures(preds, X, pass), y, o, seed: seed)
            return .stack(try rs.map { try $0.fit(X, y, o, groups: groups, seed: seed) }, meta: metaModel, passthrough: pass)
        }
    }
    /// Resampling can lose a rare class entirely, which some learners cannot handle.
    static func coverClasses(_ idx: inout [Int], _ y: [Double], _ o: Objective) {
        guard case .classification(let K) = o else { return }
        var seen = Set(idx.map { Int(y[$0]) })
        if seen.count == K { return }
        for i in y.indices where !seen.contains(Int(y[i])) { idx.append(i); seen.insert(Int(y[i])) }
    }
    private static func boost(_ base: Recipe, _ count: Int, _ X: Matrix, _ y: [Double], _ o: Objective, _ groups: [String]?, _ seed: Int) throws -> FittedModel {
        let n = X.rows
        var w = [Double](repeating: 1 / Double(n), count: n), models = [FittedModel](), weights = [Double](), rng = SeededRandom(seed)
        for k in 0..<count {
            var cum = [Double](), s = 0.0
            for v in w { s += v; cum.append(s) }
            var idx = (0..<n).map { _ -> Int in
                let u = rng.uniform() * s
                var lo = 0, hi = n - 1
                while lo < hi { let m = (lo + hi) / 2; if cum[m] < u { lo = m + 1 } else { hi = m } }
                return lo
            }
            coverClasses(&idx, y, o)
            let m = try base.fit(X.selectRows(idx), idx.map { y[$0] }, o, groups: groups.map { g in idx.map { g[$0] } }, seed: seed &+ k), p = m.predict(X)
            if o.isClassification {
                let wrong = Metrics.labels(p).enumerated().map { $0.element != Int(y[$0.offset]) }
                let e = (0..<n).reduce(0) { $0 + (wrong[$1] ? w[$1] : 0) }
                let a = log((1 - max(e, 1e-6)) / max(e, 1e-6)) + log(Double(o.outputs - 1))
                if a <= 0 { if models.isEmpty { models.append(m); weights.append(1) }; break }
                models.append(m); weights.append(a)
                if e < 1e-6 { break }
                for i in 0..<n where wrong[i] { w[i] *= exp(a) }
            } else {
                let e = (0..<n).map { abs(p.data[$0] - y[$0]) }, top = max(e.max() ?? 0, 1e-12)
                let loss = (0..<n).reduce(0) { $0 + w[$1] * e[$1] / top }
                if loss >= 0.5 { if models.isEmpty { models.append(m); weights.append(1) }; break }
                let b = max(loss, 1e-6) / (1 - loss)
                models.append(m); weights.append(log(1 / b))
                for i in 0..<n { w[i] *= pow(b, 1 - e[i] / top) }
            }
            let t = w.reduce(0, +)
            for i in 0..<n { w[i] /= t }
        }
        let t = weights.reduce(0, +)
        return .blend(models, weights: weights.map { $0 / t })
    }
}

enum Folds {
    static func others(_ folds: [[Int]], _ f: Int) -> [Int] { folds.indices.filter { $0 != f }.flatMap { folds[$0] }.sorted() }
    static func make(_ y: [Double], _ o: Objective, count: Int, strategy: FoldStrategy, groups: [String]?, seed: Int) -> [[Int]] {
        let n = y.count, k = max(2, min(count, n))
        var rng = SeededRandom(seed), out = [[Int]](repeating: [], count: k)
        if strategy == .group, let groups {
            // Roughly the largest groups first, always into the emptiest fold. The jitter lets another seed give other folds.
            let members = Dictionary(grouping: 0..<n, by: { groups[$0] }).sorted { $0.key < $1.key }
            let sized = members.map { m -> (rows: [Int], rank: Double) in (m.value, Double(m.value.count) * (0.75 + 0.5 * rng.uniform())) }
            for g in sized.sorted(by: { $0.rank > $1.rank }) {
                out[out.indices.min { out[$0].count < out[$1].count }!] += g.rows
            }
            return out.filter { !$0.isEmpty }.map { $0.sorted() }
        }
        let shuffled = Array(0..<n).shuffled(using: &rng)
        let order: [Int]
        if strategy == .stratified {
            order = o.isClassification ? Dictionary(grouping: shuffled) { Int(y[$0]) }.sorted { $0.key < $1.key }.flatMap(\.value) : shuffled.sorted { y[$0] < y[$1] }
        } else { order = shuffled }
        for (i, r) in order.enumerated() { out[i % k].append(r) }
        return out.map { $0.sorted() }
    }
}

public struct CVResult: Sendable {
    public let folds: [Scores]
    public let mean: Scores
    public let std: Scores
    public let seconds: Double
    let outOfFold: Matrix       // in the model's own target space
    let evaluated: [Int]        // training rows with an out-of-fold prediction
    var sizes: [Int] = []       // validation rows per fold
    var testShare = 0.0         // validation rows per training row, for the corrected test
    public var repeats = 1
}

extension CVResult {
    /// Whether the difference to `other` could be chance: the corrected resampled t-test of Nadeau and Bengio at 5%.
    /// Folds share training rows, so an ordinary t-test would call too many differences real. Nil when the folds differ.
    public func tied(with other: CVResult, on m: Metric) -> Bool? {
        guard folds.count == other.folds.count, folds.count > 2, sizes == other.sizes else { return nil }
        let d = zip(folds, other.folds).map { ($0[m.id] ?? .nan) - ($1[m.id] ?? .nan) }
        if d.contains(where: { !$0.isFinite }) { return nil }
        let n = Double(d.count), mean = Stats.mean(d), v = pow(Stats.std(d), 2)
        if v < 1e-24 { return abs(mean) < 1e-12 }
        return abs(mean) / (v * (1 / n + testShare)).squareRoot() < Stats.tCritical(n - 1)
    }
}

public struct LeaderboardRow: Sendable, Identifiable {
    public init(id: String, name: String, recipe: Recipe, result: CVResult?, failure: String?) { self.id = id; self.name = name; self.recipe = recipe; self.result = result; self.failure = failure }
    public let id: String
    public let name: String
    public let recipe: Recipe
    public let result: CVResult?
    public let failure: String?
}

public struct TrialRecord: Sendable, Identifiable {
    public let id: Int
    public let params: Params
    public let score: Double
    public let std: Double
    public let pruned: Bool
}

public struct TuneOptions: Sendable {
    public enum Search: String, Sendable, CaseIterable { case tpe = "Bayesian (TPE)", random = "Random", grid = "Grid" }
    public var iterations = 30
    public var search = Search.tpe
    public var metric: Metric
    public var folds: Int? = nil
    public var prune = true
    public var chooseBetter = true
    public init(metric: Metric) { self.metric = metric }
}

public final class Experiment: @unchecked Sendable {
    /// `train` and `rows` are positions in trainRows. The target scaler is fitted on this fold's training rows only.
    struct Fold {
        let X: Matrix; let y: [Double]; let groups: [String]?; let V: Matrix; let train: [Int]; let rows: [Int]; let prep: Preprocessor; let scaler: TargetScaler
        /// The same fold with a random part of its rows. `train` keeps the full list, which only tells how large the fold is.
        func sample(train a: Int, validate b: Int, _ o: Objective) -> Fold {
            if X.rows <= a && rows.count <= b { return self }
            var rng = SeededRandom(17)
            func pick(_ n: Int, _ k: Int) -> [Int] { n <= k ? Array(0..<n) : Array(0..<n).shuffled(using: &rng).prefix(k).sorted() }
            var i = pick(X.rows, a); let v = pick(rows.count, b)
            Recipe.coverClasses(&i, y, o)
            return Fold(X: X.selectRows(i), y: i.map { y[$0] }, groups: groups.map { g in i.map { g[$0] } }, V: V.selectRows(v), train: train, rows: v.map { rows[$0] }, prep: prep, scaler: scaler)
        }
    }
    /// Folds for charts that train a model many times: fewer on larger files, and with a part of the rows on very large ones.
    func curveFolds() throws -> [Fold] {
        try folds(trainRows.count > 2000 ? min(3, scheme.folds) : min(5, scheme.folds)).map { $0.sample(train: Experiment.searchRows, validate: Experiment.searchRows / 2, objective) }
    }

    public let target: String
    public let objective: Objective
    public let classes: [String]
    public let config: PrepConfig
    public let features: Table          // rows with a known target
    public let y: [Double]
    public let trainRows: [Int], testRows: [Int]
    public let yTrain: [Double], yTest: [Double]    // stored, because scoring reads them row by row
    public let prep: Preprocessor
    public let scaler: TargetScaler
    public let Xtrain: Matrix           // what models are fitted on: outliers removed, classes balanced
    let zTrain: [Double]
    let trainGroups: [String]?          // one per row of Xtrain, when groups are kept whole
    public let XtrainRaw: Matrix        // every training row, in trainRows order
    public let Xtest: Matrix
    private struct FoldKey: Hashable { let count: Int, seed: Int }
    private var foldCache: [FoldKey: [Fold]] = [:]
    private let lock = NSLock()

    public init(table: Table, target: String, classification: Bool, config: PrepConfig) throws {
        guard let col = table[target] else { throw EidoError("Choose a target column.") }
        let ok = (0..<table.rowCount).filter { col.string($0) != nil }
        guard ok.count >= 10 else { throw EidoError("At least 10 rows with a known target are needed.") }
        self.target = target; self.config = config
        let inputs = table.dropping([target])
        features = ok.count == table.rowCount ? inputs : inputs.select(rows: ok)
        if classification {
            let s = ok.map { col.string($0)! }
            let levels = Array(Set(s)).sorted { a, b in if let x = Double(a), let y = Double(b) { return x < y }; return a < b }
            guard levels.count >= 2 else { throw EidoError("The target has only one class.") }
            guard levels.count <= 100 else { throw EidoError("The target has \(levels.count) different values. Choose Regression for a numeric target.") }
            let at = Dictionary(uniqueKeysWithValues: levels.enumerated().map { ($1, Double($0)) })
            classes = levels; objective = .classification(classes: levels.count); y = s.map { at[$0]! }
        } else {
            guard col.isNumeric else { throw EidoError("Regression needs a numeric target. Choose Classification for text.") }
            let v = ok.map { col.numbers[$0] }
            guard Set(v).count > 1 else { throw EidoError("The target never changes, so there is nothing to predict.") }
            classes = []; objective = .regression; y = v
        }
        let n = ok.count, o = objective, yy = y
        var rng = SeededRandom(config.seed)
        let want = min(n - 2, max(4, Int((Double(n) * min(0.95, max(0.1, config.trainShare))).rounded())))
        let shuffled = Array(0..<n).shuffled(using: &rng)
        var train = [Int]()
        if o.isClassification && config.stratifySplit {
            for g in Dictionary(grouping: shuffled, by: { Int(yy[$0]) }).sorted(by: { $0.key < $1.key }) {
                train += g.value.prefix(max(1, Int((Double(g.value.count) * Double(want) / Double(n)).rounded())))
            }
        } else { train = Array(shuffled.prefix(want)) }
        if let g = config.groupColumn, config.foldStrategy == .group, let gc = features[g] {
            // Keep groups whole across the holdout split as well.
            let names = gc.strings.map { $0 ?? "" }
            var seen = [String](), used = Set<String>()
            for i in shuffled where used.insert(names[i]).inserted { seen.append(names[i]) }
            let sizes = Dictionary(grouping: names) { $0 }.mapValues(\.count)
            var chosen = Set<String>(), count = 0
            for s in seen.dropLast() where count < want { chosen.insert(s); count += sizes[s]! }
            train = (0..<n).filter { chosen.contains(names[$0]) }
        }
        trainRows = train.sorted()
        let inTrain = Set(train)
        testRows = (0..<n).filter { !inTrain.contains($0) }
        guard trainRows.count >= 4, !testRows.isEmpty else { throw EidoError("The split left too few rows. Change the training share.") }
        if o.isClassification && Set(trainRows.map { yy[$0] }).count < o.outputs {
            throw EidoError("A class has no training rows. Turn on the stratified split or remove very rare classes.")
        }
        let tr = trainRows, yt = tr.map { yy[$0] }
        yTrain = yt; yTest = testRows.map { yy[$0] }
        scaler = try TargetScaler.fit(yt, o.isClassification ? .none : config.targetTransform)
        let fitted = try Experiment.prepare(features, tr, yy, o, config, scaler)
        prep = fitted.0; Xtrain = fitted.1; zTrain = fitted.2; trainGroups = fitted.3
        // Without dropped or invented rows these are the training rows as they are, so they need no second copy.
        XtrainRaw = config.removeOutliers || config.fixImbalance ? try prep.transform(features.select(rows: tr)) : Xtrain
        Xtest = try prep.transform(features.select(rows: testRows))
    }

    private static func prepare(_ t: Table, _ rows: [Int], _ y: [Double], _ o: Objective, _ c: PrepConfig, _ s: TargetScaler) throws -> (Preprocessor, Matrix, [Double], [String]?) {
        let yr = rows.map { y[$0] }
        var c = c, groups: [String]?
        if c.foldStrategy == .group, let g = c.groupColumn, let col = t[g] {
            // New rows come from new groups, so the group's name must not be an input.
            groups = rows.map { col.string($0) ?? "" }
            c.ignored.insert(g)
        }
        let (p, M, keep) = try Preprocessor.fit(t.select(rows: rows), y: yr, objective: o, config: c)
        var X = M, z = keep.map { s.forward(yr[$0]) }
        groups = groups.map { g in keep.map { g[$0] } }
        if c.fixImbalance, case .classification(let K) = o {
            let b = Smote.balance(X, z, classes: K, seed: c.seed)
            X = b.X; z = b.y; groups = groups.map { g in b.source.map { g[$0] } }
        }
        return (p, X, z, groups)
    }

    public var metrics: [Metric] { Metric.all(for: objective) }

    /// Preprocessing is refitted inside every fold, so validation rows never leak into it. Folds are cached and shared by all models.
    func folds(_ count: Int, shift: Int = 0) throws -> [Fold] {
        lock.lock(); defer { lock.unlock() }
        let key = FoldKey(count: count, seed: config.seed &+ shift)
        if let f = foldCache[key] { return f }
        var groups: [String]?
        if config.foldStrategy == .group {
            guard let g = config.groupColumn, let c = features[g] else { throw EidoError("Choose the column that defines the groups.") }
            groups = trainRows.map { c.string($0) ?? "" }
        }
        let split = Folds.make(yTrain, objective, count: count, strategy: config.foldStrategy, groups: groups, seed: key.seed)
        let made = parallelMap(split.count, lanes: lanes) { f -> Result<Fold, Error> in Result {
            try self.fold(train: Folds.others(split, f), validate: split[f])
        } }
        let out = try made.map { try $0.get() }
        // Steps such as binning leave early on Stop. Unfinished folds must not be kept for the next model.
        try Stop.check()
        foldCache[key] = out
        return out
    }

    /// Fits the whole preparation on `train` and applies it to `validate`. Both are positions in trainRows.
    func fold(train: [Int], validate: [Int], dropping: Set<String> = []) throws -> Fold {
        let tr = train.map { trainRows[$0] }
        var c = config
        c.ignored.formUnion(dropping)
        let s = try TargetScaler.fit(tr.map { y[$0] }, scaler.kind)
        let (p, X, z, g) = try Experiment.prepare(features, tr, y, objective, c, s)
        return Fold(X: X, y: z, groups: g, V: try p.transform(features.select(rows: validate.map { trainRows[$0] })), train: train, rows: validate, prep: p, scaler: s)
    }

    func restore(_ m: Matrix, _ s: TargetScaler? = nil) -> Matrix {
        let s = s ?? scaler
        if s.kind == .none { return m }
        return Matrix(rows: m.rows, cols: 1, data: m.data.map(s.inverse))
    }

    /// How many folds run side by side. One fold can need about 15 times the memory of its own rows, so large files take fewer at once.
    /// The learners use every core by themselves, so little time is lost.
    var lanes: Int {
        let fold = Double(max(1, Xtrain.data.count) * 8) * 15
        return max(1, min(16, Int(Double(ProcessInfo.processInfo.physicalMemory) * 0.4 / fold)))
    }

    private func run(_ r: Recipe, _ fs: [Fold]) throws -> [(Fold, Matrix, Scores)] {
        try evaluate(fs.map { (r, $0) }).map { try $0.get() }
    }
    /// Trains and scores every pair of a recipe and a fold, as many side by side as memory allows.
    private func evaluate(_ jobs: [(Recipe, Fold)]) -> [Result<(Fold, Matrix, Scores), Error>] {
        parallelMap(jobs.count, lanes: lanes) { i in Result {
            try Stop.check()
            let (r, f) = jobs[i]
            if case .classification(let K) = self.objective, Set(f.y).count < K {
                throw EidoError("A fold is missing a class. Use stratified folds or fewer folds.")
            }
            var p = try r.fit(f.X, f.y, self.objective, groups: f.groups, seed: self.config.seed).predict(f.V)
            try Stop.check()
            if p.data.contains(where: { !$0.isFinite }) { throw EidoError("The model did not converge.") }
            let real = self.restore(p, f.scaler), score = Metrics.score(f.rows.map { self.yTrain[$0] }, real, self.objective)
            // Folds have their own target scalers, so out-of-fold predictions move to the experiment's space before they are combined.
            if self.scaler.kind != .none { p = Matrix(rows: p.rows, cols: 1, data: real.data.map(self.scaler.forward)) }
            return (f, p, score)
        } }
    }

    /// Folds and repeats used when no fold count is asked for.
    /// Group folds are not repeated: with few groups every repeat would hold the same folds.
    public var scheme: (folds: Int, repeats: Int) { config.foldStrategy != .group && trainRows.count <= config.repeatBelow ? (5, 5) : (foldCount, 1) }
    /// Many rows make a score steady by themselves, so the automatic choice spends fewer folds on large files.
    var foldCount: Int { config.folds > 0 ? config.folds : (trainRows.count > 100_000 ? 3 : (trainRows.count > 5000 ? 5 : 10)) }
    /// Frees the prepared folds. They are made again when needed.
    public func releaseFolds() { lock.lock(); foldCache = [:]; lock.unlock() }

    /// `fresh` scores on splits that no earlier choice has seen, which takes most of the luck out of a tuned model or a blend.
    public func crossValidate(_ r: Recipe, folds count: Int? = nil, fresh: Bool = false) throws -> CVResult {
        let (k, repeats) = count.map { ($0, 1) } ?? scheme, shift = fresh ? 7001 : 0
        let sets = try (0..<repeats).map { try folds(k, shift: shift + $0 * 101) }
        let start = Date()
        var all = [(Fold, Matrix, Scores)]()
        for s in sets { if Task.isCancelled { throw CancellationError() }; all += try run(r, s) }
        return collect(all, Date().timeIntervalSince(start), oofFrom: sets[0].count)
    }
    /// What guessing scores: the average of the training rows, or how common each class is.
    public func baseline(folds count: Int? = nil) throws -> CVResult {
        let (k, repeats) = count.map { ($0, 1) } ?? scheme
        let parts = try (0..<repeats).flatMap { try folds(k, shift: $0 * 101) }.map { f -> (Fold, Matrix, Scores) in
            let p = guess(f.train.map { trainRows[$0] }, rows: f.rows.count)
            return (f, p, Metrics.score(f.rows.map { yTrain[$0] }, p, objective))
        }
        return collect(parts, 0, oofFrom: k)
    }
    public var baselineHoldout: Scores { Metrics.score(yTest, guess(trainRows, rows: testRows.count), objective) }
    private func guess(_ from: [Int], rows: Int) -> Matrix {
        var p = [Double](repeating: 0, count: objective.outputs)
        if objective.isClassification { for i in from { p[Int(y[i])] += 1 / Double(from.count) } } else { p[0] = Stats.mean(from.map { y[$0] }) }
        return Matrix(rows: rows, cols: p.count, data: (0..<rows).flatMap { _ in p })
    }
    /// Out-of-fold predictions come from the first `oofFrom` parts only. Averaging repeats would make single models look steadier than they are.
    private func collect(_ parts: [(Fold, Matrix, Scores)], _ seconds: Double, oofFrom: Int = .max) -> CVResult {
        var oof = Matrix(rows: trainRows.count, cols: objective.outputs), rows = [Int]()
        for (f, p, _) in parts.prefix(oofFrom) { rows += f.rows; for (q, i) in f.rows.enumerated() { for k in 0..<p.cols { oof[i, k] = p[q, k] } } }
        var mean = Scores(), std = Scores()
        for m in metrics { let v = parts.map { $0.2[m.id] ?? .nan }.filter { !$0.isNaN }; mean[m.id] = Stats.mean(v); std[m.id] = Stats.std(v) }
        return CVResult(folds: parts.map(\.2), mean: mean, std: std, seconds: seconds, outOfFold: oof, evaluated: rows.sorted(), sizes: parts.map(\.0.rows.count),
                        testShare: Stats.mean(parts.map { Double($0.0.rows.count) / Double(max(1, $0.0.train.count)) }), repeats: max(1, oofFrom == .max ? 1 : parts.count / max(1, oofFrom)))
    }

    /// Trains without cross validation and scores on the holdout rows instead.
    public func holdoutOnly(_ r: Recipe) throws -> CVResult {
        let start = Date(), m = try r.fit(Xtrain, zTrain, objective, groups: trainGroups, seed: config.seed)
        let s = Metrics.score(yTest, restore(m.predict(Xtest)), objective)
        return CVResult(folds: [s], mean: s, std: s.mapValues { _ in 0 }, seconds: Date().timeIntervalSince(start), outOfFold: Matrix(rows: 0, cols: objective.outputs), evaluated: [])
    }

    public func compare(_ ids: [String]? = nil, folds: Int? = nil, crossValidation: Bool = true, onRow: (LeaderboardRow) -> Void) throws {
        if crossValidation { _ = try self.folds(folds ?? scheme.folds) }
        // Quick models first, so that the first results are there at once.
        let slow = ["dt", "ada", "gbr", "xgboost", "lightgbm", "svm", "kr", "rbfsvm", "catboost", "rf", "et", "gpc", "mlp"]
        let all = Catalog.algorithms(for: objective).filter { ids?.contains($0.id) ?? true }
        let order = all.filter { !slow.contains($0.id) } + slow.compactMap { id in all.first { $0.id == id } }
        for a in order {
            if Task.isCancelled { return }
            let r = Recipe.single(a.id, [:])
            do {
                let result = crossValidation ? try crossValidate(r, folds: folds) : try holdoutOnly(r)
                onRow(LeaderboardRow(id: a.id, name: a.name, recipe: r, result: result, failure: nil))
            } catch {
                if Stop.requested || error is CancellationError { return }
                onRow(LeaderboardRow(id: a.id, name: a.name, recipe: r, result: nil, failure: error.localizedDescription))
            }
        }
    }

    // MARK: Tuning

    public func tune(_ id: String, base: Params = [:], options t: TuneOptions, onTrial: (TrialRecord) -> Void) throws -> (Recipe, CVResult) {
        guard let a = Catalog.find(id, objective) else { throw EidoError("Unknown model.") }
        let start = a.defaults.merging(base) { $1 }
        // Large files are searched on a part of the rows. The winner is judged on all of them.
        let fs = try folds(t.folds ?? foldCount).map { $0.sample(train: Experiment.searchRows, validate: Experiment.searchRows / 2, objective) }
        let began = Date(), baseline = collect(try run(.single(id, start), fs), Date().timeIntervalSince(began))
        var best: (Recipe, CVResult)?
        let first = max(1, fs.count / 3), key = t.metric.id
        let sign = t.metric.higherIsBetter ? 1.0 : -1.0
        var history: [(u: [Double], s: Double)] = [(a.space.map { $0.toUnit(start[$0.id] ?? $0.range.lowerBound) }, sign * (baseline.mean[key] ?? .nan))]
        var partial = [Double](), rng = SeededRandom(config.seed)
        onTrial(TrialRecord(id: 0, params: start, score: baseline.mean[key] ?? .nan, std: baseline.std[key] ?? 0, pruned: false))
        if a.space.isEmpty { return (.single(id, start), baseline) }
        let grid = t.search == .grid ? Experiment.grid(a.space, limit: t.iterations, &rng) : []
        // A few trials run side by side, because the first folds of one alone would leave most cores idle.
        let total = t.search == .grid ? grid.count : t.iterations, wide = lanes >= 8 ? 4 : (lanes >= 4 ? 2 : 1)
        for begin in stride(from: 0, to: total, by: wide) {
            if Stop.requested { break }
            let ids = Array(begin..<min(total, begin + wide))
            let points = ids.map { i -> [Double] in
                switch t.search {
                case .grid: return grid[i]
                case .random: return a.space.map { _ in rng.uniform() }
                case .tpe: return i < min(8, t.iterations / 3) ? a.space.map { _ in rng.uniform() } : Experiment.propose(history, a.space.count, &rng)
                }
            }
            let params = points.map { u -> Params in var p = start; for (s, v) in zip(a.space, u) { p[s.id] = s.fromUnit(v) }; return p }
            func scores(_ trials: [Int], _ part: [Fold]) -> [[(Fold, Matrix, Scores)]?] {
                let all = evaluate(trials.flatMap { q in part.map { (Recipe.single(id, params[q]), $0) } })
                return trials.indices.map { q in try? all[(q * part.count)..<((q + 1) * part.count)].map { try $0.get() } }
            }
            let clock = Date()
            // Poor settings stop after a third of the folds.
            var parts = scores(Array(ids.indices), t.prune ? Array(fs.prefix(first)) : fs), alive = [Int]()
            if Stop.requested { break }
            for q in ids.indices {
                guard let p = parts[q] else { onTrial(TrialRecord(id: ids[q] + 1, params: params[q], score: .nan, std: 0, pruned: true)); continue }
                if !t.prune { alive.append(q); continue }
                let early = sign * Stats.mean(p.map { $0.2[key] ?? .nan }), bar = partial.count >= 5 ? Stats.median(partial) : -Double.infinity
                partial.append(early)
                if early < bar || early.isNaN {
                    history.append((points[q], early))
                    onTrial(TrialRecord(id: ids[q] + 1, params: params[q], score: sign * early, std: 0, pruned: true))
                } else { alive.append(q) }
            }
            if t.prune && !alive.isEmpty {
                let rest = scores(alive, Array(fs.dropFirst(first)))
                for (k, q) in alive.enumerated() { parts[q] = rest[k].map { parts[q]! + $0 } }
            }
            if Stop.requested { break }
            for q in alive {
                guard let p = parts[q] else { onTrial(TrialRecord(id: ids[q] + 1, params: params[q], score: .nan, std: 0, pruned: true)); continue }
                let c = collect(p, Date().timeIntervalSince(clock) / Double(ids.count)), v = c.mean[key] ?? .nan
                history.append((points[q], sign * v))
                if best == nil || t.metric.isBetter(v, than: best!.1.mean[key] ?? .nan) { best = (.single(id, params[q]), c) }
                onTrial(TrialRecord(id: ids[q] + 1, params: params[q], score: v, std: c.std[key] ?? 0, pruned: false))
            }
        }
        // The best of many trials is partly the luckiest, so the score that is kept comes from new folds.
        let plain = Recipe.single(id, start)
        guard let b = best else { return (plain, try crossValidate(plain, fresh: true)) }
        let tuned = try crossValidate(b.0, fresh: true)
        if t.chooseBetter {
            let kept = try crossValidate(plain, fresh: true)
            if !t.metric.isBetter(tuned.mean[key] ?? .nan, than: kept.mean[key] ?? .nan) { return (plain, kept) }
        }
        return (b.0, tuned)
    }
    /// Training rows a fold of a search or of a curve has at most.
    public static let searchRows = 40_000
    static func grid(_ s: [ParamSpec], limit: Int, _ rng: inout SeededRandom) -> [[Double]] {
        let k = max(2, min(5, Int(pow(Double(limit), 1 / Double(s.count)).rounded(.up))))
        var out = [[Double]()]
        for _ in s { out = out.flatMap { a in (0..<k).map { a + [Double($0) / Double(k - 1)] } }; if out.count > 200_000 { break } }
        out = out.filter { $0.count == s.count }
        return Array(out.shuffled(using: &rng).prefix(limit))
    }
    /// Tree-structured Parzen estimator: sample near good trials, keep the draw least like the bad ones.
    static func propose(_ h: [(u: [Double], s: Double)], _ d: Int, _ rng: inout SeededRandom) -> [Double] {
        let o = h.filter { $0.s.isFinite }.sorted { $0.s > $1.s }
        if o.count < 4 { return (0..<d).map { _ in rng.uniform() } }
        let cut = max(2, Int((0.25 * Double(o.count)).rounded(.up)))
        let good = o.prefix(cut).map(\.u), bad = o.dropFirst(cut).map(\.u)
        func width(_ n: Int) -> Double { max(0.05, 0.4 * pow(Double(n), -0.2)) }
        let wg = width(good.count), wb = width(bad.count)
        func density(_ x: Double, _ j: Int, _ set: [[Double]], _ w: Double) -> Double {
            (1 + set.reduce(0) { let z = (x - $1[j]) / w; return $0 + exp(-0.5 * z * z) / (w * 2.5066) }) / Double(set.count + 1)
        }
        var best = [Double](), top = -Double.infinity
        for _ in 0..<48 {
            let c = good[rng.int(good.count)]
            var u = [Double](), s = 0.0
            for j in 0..<d {
                var x = rng.uniform()
                if rng.uniform() > 0.1 { x = min(1, max(0, c[j] + wg * rng.normal())) }
                u.append(x)
                s += log(density(x, j, good, wg)) - log(density(x, j, bad, wb))
            }
            if s > top { top = s; best = u }
        }
        return best
    }

    /// Greedy ensemble selection over out-of-fold predictions (Caruana et al., 2004).
    public func bestBlend(_ rows: [LeaderboardRow], metric: Metric, rounds: Int = 40) -> Recipe? {
        let c = rows.compactMap { r in r.result.flatMap { $0.evaluated.count == trainRows.count ? (r.recipe, $0.outOfFold) : nil } }
        guard c.count > 1 else { return nil }
        let y = yTrain
        var sum = Matrix(rows: y.count, cols: objective.outputs), counts = [Double](repeating: 0, count: c.count), n = 0.0
        var top = Double.nan, bestCounts = counts
        for _ in 0..<rounds {
            if Stop.requested { return nil }
            let s = sum, m = n
            let trial = parallelMap(c.count) { i -> Double in
                var p = s
                for q in p.data.indices { p.data[q] = (p.data[q] + c[i].1.data[q]) / (m + 1) }
                return Metrics.score(y, self.restore(p), self.objective)[metric.id] ?? .nan
            }
            var b = 0
            for i in trial.indices where metric.isBetter(trial[i], than: trial[b]) { b = i }
            for q in sum.data.indices { sum.data[q] += c[b].1.data[q] }
            counts[b] += 1; n += 1
            if metric.isBetter(trial[b], than: top) { top = trial[b]; bestCounts = counts }
        }
        let used = counts.indices.filter { bestCounts[$0] > 0 }
        if used.count == 1 { return c[used[0]].0 }
        return .blend(used.map { c[$0].0 }, weights: used.map { bestCounts[$0] })
    }

    // MARK: Final models

    /// Fits on the training rows. Out-of-fold errors calibrate the prediction intervals.
    public func train(_ r: Recipe, cv: CVResult? = nil) throws -> TrainedModel {
        let m = try r.fit(Xtrain, zTrain, objective, groups: trainGroups, seed: config.seed)
        let test = Metrics.score(yTest, restore(m.predict(Xtest)), objective)
        return package(r, m, prep, scaler, cv, test, finalized: false)
    }
    /// Refits preprocessing and model on every row, holdout included.
    public func finalize(_ t: TrainedModel) throws -> TrainedModel {
        let all = Array(0..<y.count), s = try TargetScaler.fit(y, scaler.kind)
        let (p, X, z, g) = try Experiment.prepare(features, all, y, objective, config, s)
        return package(t.recipe, try t.recipe.fit(X, z, objective, groups: g, seed: config.seed), p, s, nil, t.testScores, finalized: true, from: t)
    }
    private func package(_ r: Recipe, _ m: FittedModel, _ p: Preprocessor, _ s: TargetScaler, _ cv: CVResult?, _ test: Scores, finalized: Bool, from: TrainedModel? = nil) -> TrainedModel {
        var conf = from?.nonconformity ?? []
        if let cv, !cv.evaluated.isEmpty {
            let o = restore(cv.outOfFold), y = yTrain
            conf = cv.evaluated.map { objective.isClassification ? 1 - o[$0, Int(y[$0])] : abs(y[$0] - o[$0, 0]) }.sorted()
        }
        let used = p.inputNames
        return TrainedModel(name: r.title(objective), recipe: r, objective: objective, target: target, classes: classes, prep: p, model: m, scaler: s,
                            cvScores: cv?.mean ?? from?.cvScores ?? [:], testScores: test, nonconformity: conf,
                            fields: features.columns.filter { used.contains($0.name) }.map(InputField.init), finalized: finalized, created: Date())
    }
}

/// What the prediction form needs to know about one raw input column.
public struct InputField: Codable, Sendable, Identifiable {
    public let name: String
    public let isNumeric: Bool
    public let typical: Double
    public let low: Double, high: Double
    public let wholeNumbers: Bool
    public let options: [String]
    public var isDate: Bool? = nil      // optional, so that older models still open
    public var id: String { name }
    init(_ c: Column) {
        name = c.name; isNumeric = c.isNumeric
        let v = c.isNumeric ? c.numbers.filter { !$0.isNaN }.sorted() : []
        typical = v.isEmpty ? 0 : Stats.quantile(sorted: v, 0.5); low = v.first ?? 0; high = v.last ?? 0
        wholeNumbers = !v.isEmpty && v.allSatisfy { $0 == $0.rounded() }
        if Dates.style(c) != nil { isDate = true; 
            // A spread of real dates, so that inverse design has something to choose from.
            let all = c.strings.compactMap { $0 }, step = max(1, all.count / 500)
            var seen = Set<String>()
            options = stride(from: 0, to: all.count, by: step).map { all[$0] }.filter { seen.insert($0).inserted }
            return
        }
        options = c.isNumeric ? [] : Array(Dictionary(grouping: c.strings.compactMap { $0 }) { $0 }.sorted { $0.value.count > $1.value.count }.prefix(500).map(\.key))
    }
}

public struct Prediction: Sendable {
    public let value: Double            // regression value, or class index
    public let label: String
    public let probabilities: [Double]
    public let interval: ClosedRange<Double>?
    public let plausible: [String]      // conformal set of classes
}

/// A complete pipeline, saved as one file.
public struct TrainedModel: Codable, Sendable {
    public var name: String
    public let recipe: Recipe
    public let objective: Objective
    public let target: String
    public let classes: [String]
    public let prep: Preprocessor
    public let model: FittedModel
    let scaler: TargetScaler
    public let cvScores: Scores
    public let testScores: Scores
    let nonconformity: [Double]
    public let fields: [InputField]
    public let finalized: Bool
    public let created: Date

    public func output(_ X: Matrix) -> Matrix {
        let m = model.predict(X)
        return scaler.kind == .none ? m : Matrix(rows: m.rows, cols: 1, data: m.data.map(scaler.inverse))
    }
    /// Size of the out-of-fold errors that covers `coverage` of rows. The errors come from the fold models and the range is used
    /// around the refitted model, so coverage is usually close to the target but, unlike split conformal, it is not guaranteed.
    func threshold(_ coverage: Double) -> Double? {
        let n = nonconformity.count
        if n < 10 { return nil }
        let k = Int((Double(n + 1) * coverage).rounded(.up))
        return k > n ? nil : nonconformity[k - 1]
    }
    public func predict(_ t: Table, coverage: Double = 0.9) throws -> [Prediction] {
        guard coverage > 0, coverage < 1 else { throw EidoError("Confidence must be between 0% and 100%.") }
        let P = output(try prep.transform(t)), q = threshold(coverage)
        if let i = (0..<P.rows).first(where: { P.row($0).contains { !$0.isFinite } }) { throw EidoError("The model has no valid prediction for row \(i + 1). Check that row for extreme values.") }
        return (0..<P.rows).map { i in
            if !objective.isClassification {
                let v = P[i, 0]
                return Prediction(value: v, label: String(format: "%.6g", v), probabilities: [], interval: q.map { (v - $0)...(v + $0) }, plausible: [])
            }
            let p = P.row(i), b = argmax(p)
            return Prediction(value: Double(b), label: classes[b], probabilities: p, interval: nil,
                              plausible: q.map { q in classes.indices.filter { 1 - p[$0] <= q || $0 == b }.map { classes[$0] } } ?? [])
        }
    }
    /// The input table with prediction columns added.
    public func score(_ t: Table, coverage: Double = 0.9) throws -> Table {
        let p = try predict(t, coverage: coverage)
        var out = t.columns
        func add(_ n: String, _ v: Column.Values) { var m = n; while out.contains(where: { $0.name == m }) { m += "_" }; out.append(Column(name: m, values: v)) }
        if objective.isClassification {
            add("Prediction", .text(p.map(\.label)))
            for (k, c) in classes.enumerated() { add("P(\(c))", .numeric(p.map { $0.probabilities[k] })) }
        } else {
            add("Prediction", .numeric(p.map(\.value)))
            if p.first?.interval != nil { add("Lower", .numeric(p.map { $0.interval!.lowerBound })); add("Upper", .numeric(p.map { $0.interval!.upperBound })) }
        }
        return Table(columns: out)
    }
    public func save(to url: URL) throws {
        let e = PropertyListEncoder(); e.outputFormat = .binary
        try e.encode(self).write(to: url, options: .atomic)
    }
    public static func load(_ url: URL) throws -> TrainedModel {
        do { return try PropertyListDecoder().decode(TrainedModel.self, from: Data(contentsOf: url)) }
        catch { throw EidoError("This file is not an Eido model, or it was saved by an incompatible version.") }
    }
}

// MARK: - Clustering

public final class ClusterStudy: @unchecked Sendable {
    public let table: Table
    public let config: PrepConfig
    public let prep: Preprocessor
    public let X: Matrix
    public init(table: Table, config: PrepConfig) throws {
        var c = config
        c.removeOutliers = false; c.selectFeatures = false; c.clusterFeature = false
        self.table = table; self.config = c
        prep = try Preprocessor.fit(table, y: nil, objective: .regression, config: c).0
        X = try prep.transform(table)
    }
    /// The same rows without one column as an input. The column stays in the table, so it can still judge the clusters.
    public func excluding(_ column: String) throws -> ClusterStudy {
        if config.ignored.contains(column) { return self }
        var c = config; c.ignored.insert(column)
        return try ClusterStudy(table: table, config: c)
    }
    public func fit(_ id: String, k: Int) throws -> TrainedClusters {
        let m = try Clusterers.fit(id, X, k: k, seed: config.seed)
        let used = prep.inputNames
        return TrainedClusters(name: ClusterAlgorithm.all.first { $0.id == id }?.name ?? id, model: m, prep: prep, scores: scores(m),
                               fields: table.columns.filter { used.contains($0.name) }.map(InputField.init), created: Date())
    }
    public func scores(_ m: ClusterModel) -> Scores { let mean = X.columnMeans; return Clusterers.scores(X.standardized(mean, X.columnScales(means: mean)), m.labels) }

    /// Scores each cluster count. With a supervised target, by how well a model does with clusters as added features.
    public func tune(_ id: String, range: ClosedRange<Int>, supervised: (target: String, classification: Bool, estimator: String, metric: Metric)?, folds: Int,
                     onResult: (Int, Double) -> Void) throws -> Int {
        // The judging column must not help to form the clusters or be an input of the model that predicts it.
        if let s = supervised, !config.ignored.contains(s.target) {
            return try excluding(s.target).tune(id, range: range, supervised: supervised, folds: folds, onResult: onResult)
        }
        var best = (range.lowerBound, Double.nan)
        let metric = supervised?.metric ?? Metric(id: "Silhouette", higherIsBetter: true)
        for k in range {
            if Task.isCancelled { break }
            let m = try Clusterers.fit(id, X, k: k, seed: config.seed)
            let v: Double
            if let s = supervised, let y = table[s.target] {
                var cols = zip(prep.featureNames.indices, prep.featureNames).map { Column(name: "f\($0.0)", values: .numeric(X.column($0.0))) }
                cols.append(Column(name: "cluster", values: .text(m.labels.map { "c\($0)" })))
                cols.append(Column(name: "target", values: y.values))
                var c = PrepConfig(); c.trainShare = 0.9; c.folds = folds; c.seed = config.seed
                if s.classification { c.stratifySplit = true; c.foldStrategy = .stratified }
                let e = try Experiment(table: Table(columns: cols), target: "target", classification: s.classification, config: c)
                v = try e.crossValidate(.single(s.estimator, [:])).mean[s.metric.id] ?? .nan
            } else { v = scores(m)["Silhouette"] ?? .nan }
            onResult(k, v)
            if metric.isBetter(v, than: best.1) { best = (k, v) }
        }
        return best.0
    }
}

public struct TrainedClusters: Codable, Sendable {
    public let name: String
    public let model: ClusterModel
    public let prep: Preprocessor
    public let scores: Scores
    public let fields: [InputField]
    public let created: Date
    public func score(_ t: Table) throws -> Table {
        let l = model.assign(try prep.transform(t))
        var name = "Cluster"
        while t[name] != nil { name += "_" }        // a file that was scored before keeps its old column
        return Table(columns: t.columns + [Column(name: name, values: .text(l.map { $0 < 0 ? "Noise" : "Cluster \($0 + 1)" }))])
    }
    public static func load(_ url: URL) throws -> TrainedClusters { try PropertyListDecoder().decode(TrainedClusters.self, from: Data(contentsOf: url)) }
    public func save(to url: URL) throws {
        let e = PropertyListEncoder(); e.outputFormat = .binary
        try e.encode(self).write(to: url, options: .atomic)
    }
}
