import Foundation

public struct CurvePoint: Sendable, Identifiable {
    public let id: Int
    public let x: Double, y: Double
    public let band: Double
    public let series: String
    public init(id: Int, x: Double, y: Double, band: Double, series: String) { self.id = id; self.x = x; self.y = y; self.band = band; self.series = series }
}
private struct PointBuilder {
    var out = [CurvePoint]()
    mutating func add(_ x: Double, _ y: Double, _ s: String, band: Double = 0) { if x.isFinite && y.isFinite { out.append(CurvePoint(id: out.count, x: x, y: y, band: band, series: s)) } }
}
public struct BoundaryGrid: Sendable { public let size: Int; public let x: ClosedRange<Double>, y: ClosedRange<Double>; public let cells: [Int]; public let points: [CurvePoint] }

public enum Diagnostics {
    // MARK: Classification

    private static func heads(_ classes: [String]) -> [Int] { classes.count == 2 ? [1] : Array(classes.indices) }

    /// Leaves out points that would move a line by less than a pixel. A large holdout otherwise has a point for almost every row,
    /// which freezes the chart. The points that stay are exact.
    static func thin(_ c: [CurvePoint], step: Double = 0.004) -> [CurvePoint] {
        var out = PointBuilder(), last: CurvePoint?
        for (i, p) in c.enumerated() {
            let end = i + 1 == c.count || c[i + 1].series != p.series
            if let l = last, l.series == p.series, !end, abs(p.x - l.x) < step, abs(p.y - l.y) < step { continue }
            out.add(p.x, p.y, p.series, band: p.band); last = p
        }
        return out.out
    }
    /// With many classes the lines cover each other, so each needs fewer points.
    private static func step(_ classes: Int) -> Double { min(0.0125, 0.004 * max(1, Double(classes) / 8)) }
    public static let shownRows = 3000      // scatter charts draw at most this many rows of each kind
    /// Actual and predicted values, or residuals, of random training and holdout rows.
    public static func fitted(_ e: Experiment, _ m: TrainedModel, residuals: Bool) -> [CurvePoint] {
        var b = PointBuilder()
        for (X, y, name) in [(e.XtrainRaw, e.yTrain, "Training"), (e.Xtest, e.yTest, "Test")] {
            let idx = sample(X.rows, shownRows), p = m.output(X.selectRows(idx)).data
            for (q, i) in idx.enumerated() { b.add(residuals ? p[q] : y[i], residuals ? y[i] - p[q] : p[q], name) }
        }
        return b.out
    }
    public static func roc(_ y: [Double], _ P: Matrix, _ classes: [String]) -> [CurvePoint] {
        var b = PointBuilder()
        for k in heads(classes) {
            let s = P.column(k), o = s.indices.sorted { s[$0] > s[$1] }, pos = y.filter { Int($0) == k }.count, neg = y.count - pos
            if pos == 0 || neg == 0 { continue }
            let name = classes.count == 2 ? "Model" : classes[k]
            var tp = 0, fp = 0
            b.add(0, 0, name)
            for (q, i) in o.enumerated() {
                if Int(y[i]) == k { tp += 1 } else { fp += 1 }
                if q + 1 == o.count || s[o[q + 1]] != s[i] { b.add(Double(fp) / Double(neg), Double(tp) / Double(pos), name) }
            }
        }
        return thin(b.out, step: step(classes.count))
    }
    public static func precisionRecall(_ y: [Double], _ P: Matrix, _ classes: [String]) -> [CurvePoint] {
        var b = PointBuilder()
        for k in heads(classes) {
            let s = P.column(k), o = s.indices.sorted { s[$0] > s[$1] }, pos = y.filter { Int($0) == k }.count
            if pos == 0 { continue }
            var tp = 0
            for (q, i) in o.enumerated() {
                if Int(y[i]) == k { tp += 1 }
                if q + 1 == o.count || s[o[q + 1]] != s[i] { b.add(Double(tp) / Double(pos), Double(tp) / Double(q + 1), classes.count == 2 ? "Model" : classes[k]) }
            }
        }
        return thin(b.out, step: step(classes.count))
    }
    /// Precision, recall, F1 and queue rate of one class against the decision threshold.
    public static func threshold(_ y: [Double], _ P: Matrix, positive k: Int) -> [CurvePoint] {
        var b = PointBuilder()
        let pos = Double(y.filter { Int($0) == k }.count)
        for t in stride(from: 0.02, through: 0.98, by: 0.02) {
            var tp = 0.0, n = 0.0
            for i in y.indices where P[i, k] >= t { n += 1; if Int(y[i]) == k { tp += 1 } }
            let r = pos > 0 ? tp / pos : 0
            if n > 0 { let p = tp / n; b.add(t, p, "Precision"); b.add(t, p + r > 0 ? 2 * p * r / (p + r) : 0, "F1") }
            b.add(t, r, "Recall"); b.add(t, n / Double(y.count), "Share flagged")
        }
        return b.out
    }
    public static func calibration(_ y: [Double], _ P: Matrix, positive k: Int, bins: Int = 10) -> [CurvePoint] {
        var b = PointBuilder()
        for q in 0..<bins {
            let lo = Double(q) / Double(bins), hi = q == bins - 1 ? 1.01 : Double(q + 1) / Double(bins)
            let idx = y.indices.filter { P[$0, k] >= lo && P[$0, k] < hi }
            if idx.count > 0 { b.add(Stats.mean(idx.map { P[$0, k] }), Double(idx.filter { Int(y[$0]) == k }.count) / Double(idx.count), "Model", band: Double(idx.count)) }
        }
        return b.out
    }

    // MARK: Regression

    /// Leverage-based Cook's distance of every training row, from the linear hat matrix.
    public static func cooks(_ e: Experiment) -> [CurvePoint] {
        let X = e.Xtrain, y = e.zTrain, mean = X.columnMeans, Z = X.standardized(mean, X.columnScales(means: mean))
        let n = X.rows, p = min(X.cols + 1, n - 1)
        var G = Z.transposed.times(Z)
        for j in 0..<G.rows { G[j, j] += 1e-8 * Double(n) }
        let H = Z.times(LinAlg.solveSPD(G, LinAlg.identity(X.cols)))
        let (c, b) = Learners.ridgeSolve(Z, Learners.column(y), alpha: 0), f = Z.times(c).data
        let r = (0..<n).map { y[$0] - f[$0] - b[0] }, s2 = max(r.reduce(0) { $0 + $1 * $1 } / Double(n - p), 1e-12)
        let all = (0..<n).map { i -> Double in
            let h = min(0.999, 1 / Double(n) + (0..<X.cols).reduce(0) { $0 + H[i, $1] * Z[i, $1] })
            return r[i] * r[i] / (Double(p) * s2) * h / ((1 - h) * (1 - h))
        }
        // The rows that matter most are always drawn, the others at random.
        let top = Set(all.indices.sorted { all[$0] > all[$1] }.prefix(shownRows / 6))
        var out = PointBuilder()
        for i in top.union(sample(n, shownRows)).sorted() { out.add(Double(i), all[i], "Cook's distance") }
        return out.out
    }

    // MARK: Curves that retrain the model

    public static func learningCurve(_ e: Experiment, _ r: Recipe, _ m: Metric) throws -> [CurvePoint] {
        var b = PointBuilder()
        let fs = try e.curveFolds(), y = e.yTrain
        let shares = [1.0, 0.8, 0.65, 0.5, 0.35, 0.2, 0.1], k = fs.count
        // Every size runs side by side, the longest first, so that no core waits for the last one.
        let all = parallelMap(shares.count * k, lanes: e.lanes) { job -> (Double, Double, Int)? in
                if Stop.requested { return nil }
                let share = shares[job / k], q = job % k
                // Preparation is refitted on the smaller sample too, so each point shows the whole pipeline at that size.
                let t = fs[q].train
                var rng = SeededRandom(q)
                var idx = Array(Array(0..<t.count).shuffled(using: &rng).prefix(max(5, Int(share * Double(min(t.count, Experiment.searchRows))))))
                Recipe.coverClasses(&idx, t.map { y[$0] }, e.objective)
                guard let f = try? e.fold(train: idx.map { t[$0] }, validate: fs[q].rows),
                      let model = try? r.fit(f.X, f.y, e.objective, groups: f.groups, seed: 1) else { return nil }
                let a = Metrics.score(f.y.map(f.scaler.inverse), e.restore(model.predict(f.X), f.scaler), e.objective)[m.id] ?? .nan
                return (a, Metrics.score(f.rows.map { y[$0] }, e.restore(model.predict(f.V), f.scaler), e.objective)[m.id] ?? .nan, idx.count)
        }
        for s in shares.indices.reversed() {
            let parts = all[(s * k)..<((s + 1) * k)].compactMap { $0 }
            if parts.isEmpty { continue }
            let n = Double(parts[0].2)
            b.add(n, Stats.mean(parts.map(\.0)), "Training", band: Stats.std(parts.map(\.0)))
            b.add(n, Stats.mean(parts.map(\.1)), "Validation", band: Stats.std(parts.map(\.1)))
        }
        return b.out
    }
    public static func validationCurve(_ e: Experiment, _ id: String, _ base: Params, _ spec: ParamSpec, _ m: Metric) throws -> [CurvePoint] {
        var b = PointBuilder()
        let fs = try e.curveFolds(), y = e.yTrain
        var seen = Set<Double>()
        let steps = (0..<8).map { spec.fromUnit(Double($0) / 7) }.filter { seen.insert($0).inserted }, k = fs.count
        let all = parallelMap(steps.count * k, lanes: e.lanes) { job -> (Double, Double)? in
            if Stop.requested { return nil }
            var p = base; p[spec.id] = steps[job / k]
            let f = fs[job % k]
            guard let model = try? Recipe.single(id, p).fit(f.X, f.y, e.objective, groups: f.groups, seed: 1) else { return nil }
            return (Metrics.score(f.y.map(f.scaler.inverse), e.restore(model.predict(f.X), f.scaler), e.objective)[m.id] ?? .nan,
                    Metrics.score(f.rows.map { y[$0] }, e.restore(model.predict(f.V), f.scaler), e.objective)[m.id] ?? .nan)
        }
        for (s, v) in steps.enumerated() {
            let at = spec.endsOpen && v == 0 ? spec.range.upperBound : v       // "no limit" is drawn at the top
            let parts = all[(s * k)..<((s + 1) * k)].compactMap { $0 }
            if parts.isEmpty { continue }
            b.add(at, Stats.mean(parts.map(\.0)), "Training", band: Stats.std(parts.map(\.0)))
            b.add(at, Stats.mean(parts.map(\.1)), "Validation", band: Stats.std(parts.map(\.1)))
        }
        return b.out
    }
    /// Drops the weakest input columns step by step and cross-validates each subset. Preparation is refitted for every
    /// subset inside every fold, and folds follow the experiment's own strategy.
    public static func featureElimination(_ e: Experiment, _ r: Recipe, _ m: Metric) throws -> (curve: [CurvePoint], order: [String]) {
        var b = PointBuilder()
        let o = e.objective, y = e.yTrain, fs = try e.curveFolds(), key = o.isClassification ? "LogLoss" : "MSE"
        let used = e.prep.inputNames, all = e.features.names.filter { used.contains($0) }
        var active = all, dropped = [String]()
        while !active.isEmpty {
            if Task.isCancelled { break }
            let set = active, out = Set(all).subtracting(active)
            let parts = parallelMap(fs.count) { q -> (Double, [Double])? in
                var f = fs[q]
                if !out.isEmpty { guard let g = try? e.fold(train: sample(f.train.count, Experiment.searchRows).map { f.train[$0] }, validate: f.rows, dropping: out) else { return nil }; f = g }
                guard let model = try? r.fit(f.X, f.y, o, groups: f.groups, seed: 1) else { return nil }
                let s = Metrics.score(f.rows.map { y[$0] }, e.restore(model.predict(f.V), f.scaler), o)[m.id] ?? .nan
                // Shuffling a raw column measures it together with everything preparation derives from it.
                let rows = sample(f.rows.count, 500).map { f.rows[$0] }, yv = rows.map { y[$0] }
                let raw = e.features.select(rows: rows.map { e.trainRows[$0] })
                func loss(_ t: Table) -> Double? { (try? f.prep.transform(t)).flatMap { Metrics.score(yv, e.restore(model.predict($0), f.scaler), o)[key] } }
                guard let base = loss(raw) else { return nil }
                var rng = SeededRandom(5)
                let imp = set.map { name -> Double in
                    let order = Array(0..<rows.count).shuffled(using: &rng)
                    return (loss(Table(columns: raw.columns.map { $0.name == name ? $0.select(order) : $0 })) ?? base) - base
                }
                return (s, imp)
            }.compactMap { $0 }
            if parts.isEmpty { break }
            b.add(Double(active.count), Stats.mean(parts.map(\.0)), m.id, band: Stats.std(parts.map(\.0)))
            let imp = active.indices.map { j in Stats.mean(parts.map { $0.1[j] }) }
            let n = max(1, active.count / 6), weakest = Set(imp.indices.sorted { imp[$0] < imp[$1] }.prefix(n))
            dropped += weakest.sorted { imp[$0] < imp[$1] }.map { active[$0] }
            active = active.indices.filter { !weakest.contains($0) }.map { active[$0] }
        }
        return (b.out, dropped.reversed())
    }
    static func permutationImportance(_ f: (Matrix) -> Matrix, _ X: Matrix, _ y: [Double], _ o: Objective, seed: Int = 5) -> [Double] {
        let key = o.isClassification ? "LogLoss" : "MSE", base = Metrics.score(y, f(X), o)[key] ?? 0
        var rng = SeededRandom(seed)
        return (0..<X.cols).map { j in
            var P = X
            let idx = Array(0..<X.rows).shuffled(using: &rng)
            for i in 0..<X.rows { P[i, j] = X[idx[i], j] }
            return (Metrics.score(y, f(P), o)[key] ?? 0) - base
        }
    }

    // MARK: Projections

    static func sample(_ n: Int, _ limit: Int) -> [Int] {
        if n <= limit { return Array(0..<n) }
        var rng = SeededRandom(11)
        return Array(0..<n).shuffled(using: &rng).prefix(limit).sorted()
    }
    static func principal(_ X: Matrix, _ k: Int = 2) -> (Matrix, Matrix, [Double], [Double]) {
        let mean = X.columnMeans, scale = X.columnScales(means: mean), Z = X.standardized(mean, scale)
        let V = LinAlg.topEigen(Z.transposed.times(Z), min(k, X.cols)).vectors
        var P = Z.times(V)
        if P.cols == 1 { P = P.appendingColumns(Matrix(rows: P.rows, cols: 1)) }
        return (P, V, mean, scale)
    }
    public static func pcaMap(_ X: Matrix, _ groups: [String]) -> [CurvePoint] {
        let idx = sample(X.rows, 3000), P = principal(X).0
        var b = PointBuilder()
        for i in idx { b.add(P[i, 0], P[i, 1], groups[i]) }
        return b.out
    }
    public static func tsneMap(_ X: Matrix, _ groups: [String], perplexity: Double = 30) -> [CurvePoint] {
        let idx = sample(X.rows, 1000), Y = tsne(X.selectRows(idx), perplexity: perplexity)
        var b = PointBuilder()
        for (q, i) in idx.enumerated() { b.add(Y[q, 0], Y[q, 1], groups[i]) }
        return b.out
    }
    static func tsne(_ X: Matrix, perplexity: Double, iterations: Int = 500) -> Matrix {
        let n = X.rows
        if n < 5 { return principal(X).0 }
        let mean = X.columnMeans, D = pairwiseSquared(X.standardized(mean, X.columnScales(means: mean)), X.standardized(mean, X.columnScales(means: mean)))
        let goal = log(min(perplexity, Double(n - 1) / 3))
        var P = Matrix(rows: n, cols: n, data: Array(parallelMap(n) { i -> [Double] in
            var lo = 0.0, hi = Double.infinity, beta = 1.0, p = [Double]()
            let d = D.row(i), near = d.enumerated().filter { $0.offset != i }.map(\.element).min() ?? 0
            for _ in 0..<50 {
                p = d.enumerated().map { $0.offset == i ? 0 : exp(-beta * ($0.element - near)) }
                let s = p.reduce(0, +)
                let h = log(s) + beta * zip(p, d).reduce(0) { $0 + $1.0 * ($1.1 - near) } / s
                p = p.map { $0 / s }
                if abs(h - goal) < 1e-5 { break }
                if h > goal { lo = beta; beta = hi.isFinite ? (lo + hi) / 2 : beta * 2 } else { hi = beta; beta = (lo + hi) / 2 }
            }
            return p
        }.joined()))
        let Pt = P.transposed
        for i in P.data.indices { P.data[i] = max((P.data[i] + Pt.data[i]) / Double(2 * n), 1e-12) }
        var Y = principal(X).0
        let s = max(Stats.std(Y.column(0)), 1e-9)
        for i in Y.data.indices { Y.data[i] *= 1e-4 / s }
        var rng = SeededRandom(1)
        for i in Y.data.indices { Y.data[i] += 1e-5 * rng.normal() }
        var velocity = [Double](repeating: 0, count: 2 * n), gains = [Double](repeating: 1, count: 2 * n)
        let rate = max(50, Double(n) / 12)
        for it in 0..<iterations {
            let boost = it < 120 ? 12.0 : 1.0, y = Y.data
            let rows = parallelMap(n) { i -> (Double, [Double]) in
                var z = 0.0, q = [Double](repeating: 0, count: n)
                for j in 0..<n where j != i { let a = y[2 * i] - y[2 * j], b = y[2 * i + 1] - y[2 * j + 1]; q[j] = 1 / (1 + a * a + b * b); z += q[j] }
                return (z, q)
            }
            let Z = rows.reduce(0) { $0 + $1.0 }, pd = P.data
            let grad = parallelMap(n) { i -> (Double, Double) in
                var gx = 0.0, gy = 0.0
                let q = rows[i].1
                for j in 0..<n { let m = (boost * pd[i * n + j] - q[j] / Z) * q[j]; gx += m * (y[2 * i] - y[2 * j]); gy += m * (y[2 * i + 1] - y[2 * j + 1]) }
                return (4 * gx, 4 * gy)
            }
            let momentum = it < 120 ? 0.5 : 0.8
            for i in 0..<n { for (c, g) in [grad[i].0, grad[i].1].enumerated() {
                let k = 2 * i + c
                gains[k] = max(0.01, (g > 0) == (velocity[k] > 0) ? gains[k] * 0.8 : gains[k] + 0.2)
                velocity[k] = momentum * velocity[k] - rate * gains[k] * g
                Y.data[k] += velocity[k]
            } }
        }
        return Y
    }
    /// Features sit on a circle and pull each row toward them.
    public static func radViz(_ X: Matrix, _ groups: [String], _ names: [String]) -> (points: [CurvePoint], anchors: [CurvePoint]) {
        let use = Array(0..<min(16, X.cols)), idx = sample(X.rows, 2000)
        let range = use.map { j -> (Double, Double) in let c = X.column(j); let a = c.min()!, b = c.max()!; return (a, max(b - a, 1e-12)) }
        let at = use.map { 2 * Double.pi * Double($0) / Double(use.count) }
        var b = PointBuilder(), a = PointBuilder()
        for i in idx {
            var x = 0.0, y = 0.0, s = 1e-12
            for (q, j) in use.enumerated() { let v = (X[i, j] - range[q].0) / range[q].1; x += v * cos(at[q]); y += v * sin(at[q]); s += v }
            b.add(x / s, y / s, groups[i])
        }
        for (q, j) in use.enumerated() { a.add(cos(at[q]), sin(at[q]), names[j]) }
        return (b.out, a.out)
    }
    /// Decision regions of the same recipe refitted on the first two principal components.
    public static func boundary(_ e: Experiment, _ r: Recipe, size: Int = 60) throws -> BoundaryGrid {
        let (P, _, _, _) = principal(e.Xtrain)
        let m = try r.fit(P, e.zTrain, e.objective, seed: 1)
        func range(_ j: Int) -> ClosedRange<Double> { let s = P.column(j).sorted(); let a = Stats.quantile(sorted: s, 0.005), b = Stats.quantile(sorted: s, 0.995), pad = max((b - a) * 0.1, 1e-6); return (a - pad)...(b + pad) }
        let xr = range(0), yr = range(1)
        var G = Matrix(rows: size * size, cols: 2)
        for i in 0..<size { for j in 0..<size {
            G[i * size + j, 0] = xr.lowerBound + (Double(j) + 0.5) / Double(size) * (xr.upperBound - xr.lowerBound)
            G[i * size + j, 1] = yr.lowerBound + (Double(i) + 0.5) / Double(size) * (yr.upperBound - yr.lowerBound)
        } }
        var b = PointBuilder()
        for i in sample(P.rows, 1500) where xr.contains(P[i, 0]) && yr.contains(P[i, 1]) { b.add(P[i, 0], P[i, 1], e.classes[Int(e.zTrain[i])]) }
        return BoundaryGrid(size: size, x: xr, y: yr, cells: Metrics.labels(m.predict(G)), points: b.out)
    }

    // MARK: Clustering

    public static func elbow(_ X: Matrix, upTo k: Int = 10) -> [CurvePoint] {
        let mean = X.columnMeans, Z = X.standardized(mean, X.columnScales(means: mean))
        var b = PointBuilder()
        for c in 1...max(2, min(k, X.rows - 1)) { b.add(Double(c), Clusterers.kMeans(Z, k: c, seed: 42).inertia, "Within-cluster distance") }
        return b.out
    }
    /// Cluster centers in two dimensions; `band` carries the cluster size.
    public static func distances(_ X: Matrix, _ labels: [Int]) -> [CurvePoint] {
        let P = principal(X).0
        var b = PointBuilder()
        for (c, idx) in Dictionary(grouping: labels.indices.filter { labels[$0] >= 0 }, by: { labels[$0] }).sorted(by: { $0.key < $1.key }) {
            b.add(Stats.mean(idx.map { P[$0, 0] }), Stats.mean(idx.map { P[$0, 1] }), "Cluster \(c + 1)", band: Double(idx.count))
        }
        return b.out
    }
}

// MARK: - Data profile

public struct ColumnProfile: Sendable, Identifiable {
    public struct Bin: Sendable, Identifiable { public let id: Int; public let label: String; public let low: Double, high: Double; public let count: Int }
    public let name: String
    public let isNumeric: Bool
    public let count: Int, missing: Int, distinct: Int
    public let mean: Double, std: Double, min: Double, q1: Double, median: Double, q3: Double, max: Double, skewness: Double
    public let zeros: Int, outliers: Int
    public let bins: [Bin]
    public let notes: [String]
    /// The value rises or falls by the same step on every row, so it carries file order and not a measurement.
    public var isRowNumber = false
    public var id: String { name }
}
public struct DataProfile: Sendable {
    public let rows: Int, duplicates: Int, missingCells: Int
    public let columns: [ColumnProfile]

    public init(_ t: Table) {
        rows = t.rowCount
        let n = t.rowCount
        columns = parallelMap(t.columns.count) { DataProfile.profile(t.columns[$0]) }
        missingCells = columns.reduce(0) { $0 + $1.missing }
        duplicates = n - Set(DataProfile.fingerprints(t)).count
    }
    struct Fingerprint: Hashable { let a: Int, b: Int }
    /// 128 bits per row. Equal rows share them, and two different rows of any real file practically never do.
    /// Comparing the rows as text took gigabytes on large files.
    static func fingerprints(_ t: Table) -> [Fingerprint] {
        let n = t.rowCount, block = 4096
        return parallelMap((n + block - 1) / block) { q -> [Fingerprint] in
            let lo = q * block, hi = Swift.min(n, lo + block)
            var a = [Hasher](repeating: Hasher(), count: hi - lo), b = a
            for i in b.indices { b[i].combine(1) }
            for c in t.columns {
                switch c.values {
                case .numeric(let v): for i in lo..<hi { let x = v[i].isNaN ? Double.nan : v[i]; let k = x == 0 ? 0 : x.bitPattern; a[i - lo].combine(k); b[i - lo].combine(k) }
                case .text(let v): for i in lo..<hi { a[i - lo].combine(v[i]); b[i - lo].combine(v[i]) }
                }
            }
            return a.indices.map { Fingerprint(a: a[$0].finalize(), b: b[$0].finalize()) }
        }.flatMap { $0 }
    }
    static func profile(_ c: Column) -> ColumnProfile {
        let n = c.count, miss = c.missing
        var notes = [String](), bins = [ColumnProfile.Bin]()
        if Double(miss) > 0.2 * Double(n) { notes.append("\(Int(100 * Double(miss) / Double(max(1, n))))% missing") }
        guard c.isNumeric else {
            let counts = Dictionary(grouping: c.strings.compactMap { $0 }) { $0 }.mapValues(\.count).sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }
            if counts.count == 1 { notes.append("Only one value") }
            if Dates.style(c) != nil { notes.append("Dates") } else if counts.count > 50 { notes.append(counts.count == n - miss ? "Every value is different, probably an ID" : "Many categories") }
            for (i, e) in counts.prefix(10).enumerated() { bins.append(.init(id: i, label: e.key, low: 0, high: 0, count: e.value)) }
            return ColumnProfile(name: c.name, isNumeric: false, count: n, missing: miss, distinct: counts.count, mean: .nan, std: .nan, min: .nan, q1: .nan, median: .nan, q3: .nan, max: .nan, skewness: .nan, zeros: 0, outliers: 0, bins: bins, notes: notes)
        }
        let v = c.numbers.filter { !$0.isNaN }.sorted(), distinct = Set(v).count
        if v.isEmpty { return ColumnProfile(name: c.name, isNumeric: true, count: n, missing: miss, distinct: 0, mean: .nan, std: .nan, min: .nan, q1: .nan, median: .nan, q3: .nan, max: .nan, skewness: .nan, zeros: 0, outliers: 0, bins: [], notes: ["Empty column"]) }
        let m = Stats.mean(v), s = Stats.std(v), q1 = Stats.quantile(sorted: v, 0.25), q3 = Stats.quantile(sorted: v, 0.75), iqr = q3 - q1
        let skew = s > 0 ? v.reduce(0) { $0 + pow(($1 - m) / s, 3) } / Double(v.count) : 0
        let out = iqr > 0 ? v.filter { $0 < q1 - 1.5 * iqr || $0 > q3 + 1.5 * iqr }.count : 0
        if distinct == 1 { notes.append("Only one value") }
        if abs(skew) > 2 { notes.append("Strongly skewed") }
        if Double(out) > 0.05 * Double(v.count) { notes.append("\(out) outliers") }
        let raw = c.numbers, step = n > 10 && miss == 0 ? (raw[n - 1] - raw[0]) / Double(n - 1) : 0
        let counter = step != 0 && raw.indices.allSatisfy { abs(raw[$0] - raw[0] - step * Double($0)) < 1e-6 * abs(step) * Double(n) }
        if counter { notes.insert("Looks like a row number", at: 0) }
        let lo = v[0], hi = v[v.count - 1], k = Swift.max(1, Swift.min(30, distinct, Int(Double(v.count).squareRoot().rounded(.up)))), w = (hi - lo) / Double(k)
        var counts = [Int](repeating: 0, count: k)
        for x in v { counts[w > 0 ? Swift.min(k - 1, Int((x - lo) / w)) : 0] += 1 }
        for i in 0..<k { bins.append(.init(id: i, label: String(format: "%.4g", lo + w * (Double(i) + 0.5)), low: lo + w * Double(i), high: w > 0 ? lo + w * Double(i + 1) : lo + 1, count: counts[i])) }
        return ColumnProfile(name: c.name, isNumeric: true, count: n, missing: miss, distinct: distinct, mean: m, std: s, min: lo, q1: q1, median: Stats.quantile(sorted: v, 0.5), q3: q3, max: hi, skewness: skew, zeros: v.filter { $0 == 0 }.count, outliers: out, bins: bins, notes: notes, isRowNumber: counter)
    }
}
