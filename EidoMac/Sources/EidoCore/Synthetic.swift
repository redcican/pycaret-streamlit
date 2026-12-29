import Foundation

public enum Generator: String, CaseIterable, Sendable {
    case copula = "Gaussian Copula", ctgan = "Conditional GAN", copulaGAN = "Copula GAN", tvae = "Variational Autoencoder"
}
public struct GeneratorOptions: Sendable {
    public var epochs = 300
    public var batch = 200
    public var latent = 32
    public var hidden = [128, 128]
    public var rate = 1e-3
    public var decay = 1e-5
    public var criticSteps = 3
    public var seed = 42
    public init() {}
}

public enum Synthesizer {
    private struct Field { let name: String; let sorted: [Double]; let whole: Bool; let levels: [(String, Double)] }     // level, cumulative share

    private static func fields(_ t: Table) -> [Field] {
        t.columns.compactMap { c in
            if c.isNumeric {
                let v = c.numbers.filter { !$0.isNaN }.sorted()
                return v.isEmpty ? nil : Field(name: c.name, sorted: v, whole: v.allSatisfy { $0 == $0.rounded() }, levels: [])
            }
            let g = Dictionary(grouping: c.strings.map { $0 ?? "" }) { $0 }.mapValues(\.count).sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }
            var a = 0.0
            return Field(name: c.name, sorted: [], whole: false, levels: g.map { a += Double($0.value) / Double(c.count); return ($0.key, a) })
        }
    }
    private static func value(_ f: Field, _ u: Double) -> Double {
        let v = Stats.quantile(sorted: f.sorted, u)
        return f.whole ? v.rounded() : v
    }

    public static func generate(_ t: Table, _ kind: Generator, count: Int, options o: GeneratorOptions = .init()) throws -> Table {
        guard t.rowCount >= 10 else { throw EidoError("Generating data needs at least 10 rows.") }
        let f = fields(t)
        guard !f.isEmpty else { throw EidoError("There are no usable columns.") }
        let made = kind == .copula ? copula(t, f, count, o.seed) : try neural(t, f, kind, count, o)
        // Columns without any value cannot be learned, but the new table keeps them so that its columns match.
        return Table(columns: t.columns.map { made[$0.name] ?? Column(name: $0.name, values: .numeric([Double](repeating: .nan, count: count))) })
    }

    private static func copula(_ t: Table, _ f: [Field], _ count: Int, _ seed: Int) -> Table {
        var rng = SeededRandom(seed)
        let n = t.rowCount
        let scores = f.map { q -> [Double] in
            let c = t[q.name]!
            if q.levels.isEmpty { return c.numbers.map { $0.isNaN ? 0 : Stats.normalQuantile(Preprocessor.rank($0, q.sorted)) } }
            var lo = [String: (Double, Double)](), a = 0.0
            for l in q.levels { lo[l.0] = (a, l.1); a = l.1 }
            return c.strings.map { let r = lo[$0 ?? ""]!; return Stats.normalQuantile(r.0 + (r.1 - r.0) * min(0.999, max(0.001, rng.uniform()))) }
        }
        let p = f.count
        var R = LinAlg.identity(p)
        for i in 0..<p { for j in 0..<i { let r = 0.999 * Stats.correlation(scores[i], scores[j]); R[i, j] = r; R[j, i] = r } }
        var jitter = 1e-9, L = LinAlg.cholesky(R)
        while L == nil { for i in 0..<p { R[i, i] += jitter }; jitter *= 10; L = LinAlg.cholesky(R) }
        _ = n
        let Z = Matrix(rows: count, cols: p, data: (0..<(count * p)).map { _ in rng.normal() }).times(L!.transposed)
        return Table(columns: f.enumerated().map { j, q in
            let u = (0..<count).map { Stats.normalCDF(Z[$0, j] / R[j, j].squareRoot()) }
            return q.levels.isEmpty ? Column(name: q.name, values: .numeric(u.map { value(q, $0) }))
                : Column(name: q.name, values: .text(u.map { x in let l = (q.levels.first { x <= $0.1 } ?? q.levels.last!).0; return l.isEmpty ? nil : l }))
        })
    }

    /// Numbers become normal scores (or z-scores for the plain GAN) and categories one-hot blocks.
    private static func neural(_ t: Table, _ f: [Field], _ kind: Generator, _ count: Int, _ o: GeneratorOptions) throws -> Table {
        var rng = SeededRandom(o.seed)
        let n = t.rowCount, ranks = kind != .ctgan
        var cols = [[Double]](), blocks = [(start: Int, size: Int)](), moments = [(Double, Double)]()
        for q in f {
            let c = t[q.name]!
            blocks.append((cols.count, max(1, q.levels.count)))
            if q.levels.isEmpty {
                let m = Stats.mean(q.sorted), s = max(Stats.std(q.sorted), 1e-12)
                moments.append((m, s))
                cols.append(c.numbers.map { $0.isNaN ? 0 : (ranks ? Stats.normalQuantile(Preprocessor.rank($0, q.sorted)) : ($0 - m) / s) })
            } else {
                moments.append((0, 1))
                let v = c.strings.map { $0 ?? "" }
                for l in q.levels { cols.append(v.map { $0 == l.0 ? 1 : 0 }) }
            }
        }
        let X = Matrix(columns: cols, rows: n), d = X.cols, batch = min(n, max(10, o.batch)), z = max(2, o.latent)
        func activate(_ m: Matrix) -> Matrix {
            var a = m
            a.data.withUnsafeMutableBufferPointer { p in for i in 0..<m.rows { for (b, q) in zip(blocks, f) where !q.levels.isEmpty { softmaxInPlace(p.baseAddress! + i * d + b.start, b.size) } } }
            return a
        }
        func noise(_ r: Int, _ c: Int) -> Matrix { Matrix(rows: r, cols: c, data: (0..<(r * c)).map { _ in rng.normal() }) }
        var G = DenseNetwork(sizes: [z] + o.hidden + [d], rng: &rng)
        var residual = [Double](repeating: 0, count: d)

        if kind == .tvae {
            var E = DenseNetwork(sizes: [d] + o.hidden + [2 * z], rng: &rng)
            let sharp = 4.0     // weight of reconstruction against the prior
            for epoch in 0..<o.epochs {
                if Task.isCancelled { throw CancellationError() }
                let order = Array(0..<n).shuffled(using: &rng)
                for s in stride(from: 0, to: n - batch + 1, by: batch) {
                    let B = X.selectRows(Array(order[s..<(s + batch)])), ea = E.forward(B), h = ea.last!, eps = noise(batch, z), m = Double(batch)
                    var Z = Matrix(rows: batch, cols: z)
                    for i in 0..<batch { for j in 0..<z { Z[i, j] = h[i, j] + exp(0.5 * min(8, max(-8, h[i, z + j]))) * eps[i, j] } }
                    let ga = G.forward(Z)
                    var g = activate(ga.last!)      // squared error and cross entropy share this gradient
                    for i in g.data.indices { g.data[i] = sharp * (g.data[i] - B.data[i]) / m }
                    let gg = G.backward(ga, g)
                    var eg = Matrix(rows: batch, cols: 2 * z)
                    for i in 0..<batch { for j in 0..<z {
                        let lv = min(8, max(-8, h[i, z + j]))
                        eg[i, j] = gg.input[i, j] + h[i, j] / m
                        eg[i, z + j] = gg.input[i, j] * 0.5 * exp(0.5 * lv) * eps[i, j] + 0.5 * (exp(lv) - 1) / m
                    } }
                    G.adam(gg, rate: o.rate, decay: o.decay); E.adam(E.backward(ea, eg), rate: o.rate, decay: o.decay)
                }
                if epoch == o.epochs - 1 {
                    let h = E.predict(X), R = activate(G.predict(h.selectCols(Array(0..<z))))
                    for j in 0..<d { residual[j] = Stats.std((0..<n).map { X[$0, j] - R[$0, j] }) }
                }
            }
        } else {
            // Wasserstein critic kept Lipschitz by weight clipping.
            var D = DenseNetwork(sizes: [d] + o.hidden + [1], leak: 0.2, rng: &rng)
            D.clip(0.1)
            let steps = max(1, n / batch)
            for _ in 0..<o.epochs {
                if Task.isCancelled { throw CancellationError() }
                for _ in 0..<steps {
                    for _ in 0..<max(1, o.criticSteps) {
                        let real = X.selectRows((0..<batch).map { _ in rng.int(n) }), fake = activate(G.predict(noise(batch, z)))
                        let a = D.forward(real.appendingRows(fake))
                        let g = Matrix(rows: 2 * batch, cols: 1, data: (0..<(2 * batch)).map { ($0 < batch ? -1 : 1) / Double(batch) })
                        D.adam(D.backward(a, g), rate: o.rate, beta1: 0, beta2: 0.9)
                        D.clip(0.1)
                    }
                    let ga = G.forward(noise(batch, z)), fake = activate(ga.last!), da = D.forward(fake)
                    var g = D.backward(da, Matrix(rows: batch, cols: 1, repeating: -1 / Double(batch))).input
                    // Chain through each softmax block.
                    for i in 0..<batch { for (b, q) in zip(blocks, f) where !q.levels.isEmpty {
                        let s = (0..<b.size).reduce(0) { $0 + fake[i, b.start + $1] * g[i, b.start + $1] }
                        for k in 0..<b.size { g[i, b.start + k] = fake[i, b.start + k] * (g[i, b.start + k] - s) }
                    } }
                    G.adam(G.backward(ga, g), rate: o.rate, decay: o.decay, beta1: 0, beta2: 0.9)
                }
            }
        }
        let S = activate(G.predict(noise(count, z)))
        return Table(columns: f.enumerated().map { j, q in
            let b = blocks[j]
            if q.levels.isEmpty {
                return Column(name: q.name, values: .numeric((0..<count).map { i in
                    let v = S[i, b.start] + residual[b.start] * rng.normal()
                    if ranks { return value(q, Stats.normalCDF(v)) }
                    let x = min(q.sorted.last!, max(q.sorted[0], v * moments[j].1 + moments[j].0))
                    return q.whole ? x.rounded() : x
                }))
            }
            return Column(name: q.name, values: .text((0..<count).map { i in
                var u = rng.uniform()
                for k in 0..<b.size { u -= S[i, b.start + k]; if u <= 0 { return q.levels[k].0.isEmpty ? nil : q.levels[k].0 } }
                return q.levels[0].0
            }))
        })
    }
}

// MARK: - Inverse design

public enum DesignGoal: Sendable, Equatable { case reach(Double), maximize, minimize }

public struct DesignRequest: Sendable {
    public var goal: DesignGoal
    public var bounds: [String: ClosedRange<Double>] = [:]      // defaults to the observed range
    public var fixed: [String: String] = [:]                    // columns the user cannot change
    public var plausibility = 0.3                               // weight on staying near real rows
    public var generations = 80
    public var seed = 42
    public init(goal: DesignGoal) { self.goal = goal }
}
public struct DesignResult: Sendable { public let suggestions: Table; public let predictions: [Double]; public let distance: [Double] }

public enum InverseDesigner {
    /// The rows whose prediction is closest to a wanted value, as in the original backward analysis.
    public static func nearest(_ predictions: [Double], to v: Double, count: Int = 5) -> [Int] {
        Array(predictions.indices.sorted { abs(predictions[$0] - v) < abs(predictions[$1] - v) }.prefix(count))
    }

    /// Differential evolution over raw inputs, scored by the full pipeline.
    public static func optimize(_ m: TrainedModel, reference t: Table, _ q: DesignRequest, count: Int = 5) throws -> DesignResult {
        guard !m.objective.isClassification else { throw EidoError("Inverse design needs a regression model.") }
        let fs = m.fields, d = fs.count, size = min(200, max(40, 8 * d))
        var rng = SeededRandom(q.seed)
        let ref = t.select(rows: Diagnostics.sample(t.rowCount, 1500))
        let bounds = try fs.map { f -> ClosedRange<Double> in
            let b = q.bounds[f.name] ?? (f.low...max(f.low, f.high))
            if !f.isNumeric || !f.wholeNumbers || q.fixed[f.name] != nil { return b }
            let lo = b.lowerBound.rounded(.up), hi = b.upperBound.rounded(.down)
            guard lo <= hi else { throw EidoError("\(f.name) takes whole numbers, and there is none between \(b.lowerBound) and \(b.upperBound). Widen its limits.") }
            return lo...hi
        }
        // Genes: numbers in raw units, categories as an index into the options.
        func gene(_ f: InputField, _ s: String?) -> Double { f.isNumeric ? (s.flatMap(Double.init) ?? f.typical) : Double(s.flatMap { f.options.firstIndex(of: $0) } ?? 0) }
        // A kept value may be missing in the starting row. It then stays missing: NaN for numbers, -1 for categories.
        func kept(_ f: InputField, _ s: String) -> Double { f.isNumeric ? (Double(s) ?? .nan) : Double(f.options.firstIndex(of: s) ?? -1) }
        let known = Matrix(columns: fs.map { f in let c = ref[f.name]; return (0..<ref.rowCount).map { gene(f, c?.string($0)) } }, rows: ref.rowCount)
        let span = fs.indices.map { max(fs[$0].high - fs[$0].low, 1e-9) }
        func repair(_ x: inout [Double]) {
            for j in 0..<d {
                if let v = q.fixed[fs[j].name] { x[j] = kept(fs[j], v); continue }
                if fs[j].isNumeric { x[j] = min(bounds[j].upperBound, max(bounds[j].lowerBound, x[j])); if fs[j].wholeNumbers { x[j] = x[j].rounded() } }
                else { x[j] = min(Double(max(0, fs[j].options.count - 1)), max(0, x[j].rounded())) }
            }
        }
        func table(_ P: [[Double]]) -> Table {
            Table(columns: fs.indices.map { j in Column(name: fs[j].name, values: fs[j].isNumeric ? .numeric(P.map { $0[j] }) : .text(P.map { fs[j].options.indices.contains(Int($0[j])) ? fs[j].options[Int($0[j])] : nil })) })
        }
        let yr = ref[m.target].map { $0.numbers.filter { !$0.isNaN } } ?? []
        let scale = max(Stats.std(yr), 1e-9)
        func evaluate(_ P: [[Double]]) throws -> [(cost: Double, y: Double, far: Double)] {
            let y = m.output(try m.prep.transform(table(P))).data
            let far = parallelMap(P.count) { i -> Double in
                (0..<known.rows).map { r in
                    var s = 0.0
                    for j in 0..<d where !P[i][j].isNaN { let e = fs[j].isNumeric ? (P[i][j] - known[r, j]) / span[j] : (P[i][j] == known[r, j] ? 0 : 1); s += e * e }
                    return s
                }.min().map { ($0 / Double(d)).squareRoot() } ?? 0
            }
            return P.indices.map { i in
                let miss: Double
                switch q.goal { case .reach(let v): miss = abs(y[i] - v) / scale; case .maximize: miss = -y[i] / scale; case .minimize: miss = y[i] / scale }
                return (miss + q.plausibility * 10 * far[i], y[i], far[i])
            }
        }
        var P = (0..<size).map { i -> [Double] in
            var x = i % 2 == 0 && known.rows > 0 ? known.row(rng.int(known.rows)) : bounds.indices.map { bounds[$0].lowerBound + rng.uniform() * (bounds[$0].upperBound - bounds[$0].lowerBound) }
            if i % 2 == 1 { for j in 0..<d where !fs[j].isNumeric { x[j] = Double(rng.int(max(1, fs[j].options.count))) } }
            repair(&x); return x
        }
        var S = try evaluate(P)
        for _ in 0..<q.generations {
            if Task.isCancelled { throw CancellationError() }
            let elite = S.indices.sorted { S[$0].cost < S[$1].cost }.prefix(max(2, size / 8))
            let trial = (0..<size).map { i -> [Double] in
                let b = P[elite[rng.int(elite.count)]], r1 = P[rng.int(size)], r2 = P[rng.int(size)], F = 0.4 + 0.5 * rng.uniform(), must = rng.int(d)
                var x = P[i]
                for j in 0..<d where j == must || rng.uniform() < 0.7 {
                    x[j] = fs[j].isNumeric ? x[j] + F * (b[j] - x[j]) + F * (r1[j] - r2[j]) : (rng.uniform() < 0.5 ? b[j] : r1[j])
                }
                repair(&x); return x
            }
            let T = try evaluate(trial)
            for i in 0..<size where T[i].cost <= S[i].cost { P[i] = trial[i]; S[i] = T[i] }
        }
        // Prefer suggestions that differ from each other.
        var pick = [Int]()
        for gap in [0.05, 0.02, 0.005, 0] {
            for i in S.indices.sorted(by: { S[$0].cost < S[$1].cost }) where pick.count < count && !pick.contains(i) {
                let near = pick.contains { k in ((0..<d).reduce(0) { $0 + (P[i][$1].isNaN ? 0 : pow((P[i][$1] - P[k][$1]) / span[$1], 2)) } / Double(d)).squareRoot() < gap }
                if !near { pick.append(i) }
            }
        }
        return DesignResult(suggestions: table(pick.map { P[$0] }), predictions: pick.map { S[$0].y }, distance: pick.map { S[$0].far })
    }
}
