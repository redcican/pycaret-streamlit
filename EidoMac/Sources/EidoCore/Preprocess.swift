import Foundation

public enum NumericImputation: String, Codable, Sendable, CaseIterable { case mean = "Mean", median = "Median", zero = "Zero" }
public enum CategoricalImputation: String, Codable, Sendable, CaseIterable { case constant = "Own category", mode = "Most frequent" }
public enum UnknownLevels: String, Codable, Sendable, CaseIterable { case leastFrequent = "Least frequent", mostFrequent = "Most frequent" }
public enum Normalization: String, Codable, Sendable, CaseIterable { case none = "None", zscore = "Z-score", minmax = "Min-max", maxabs = "Max-abs", robust = "Robust" }
public enum PowerTransform: String, Codable, Sendable, CaseIterable { case none = "None", yeoJohnson = "Yeo-Johnson", quantile = "Quantile" }
public enum TargetTransform: String, Codable, Sendable, CaseIterable { case none = "None", boxCox = "Box-Cox", yeoJohnson = "Yeo-Johnson" }
public enum PCAMethod: String, Codable, Sendable, CaseIterable { case none = "None", linear = "Linear", kernel = "Kernel", incremental = "Incremental" }
public enum FoldStrategy: String, Codable, Sendable, CaseIterable { case kfold = "K-fold", stratified = "Stratified", group = "Group" }

public struct PrepConfig: Codable, Sendable, Equatable {
    public var ignored: Set<String> = []
    public var trainShare = 0.7
    public var stratifySplit = false
    public var foldStrategy = FoldStrategy.kfold
    public var groupColumn: String? = nil
    /// 0 chooses by the number of rows.
    public var folds = 10
    /// Files with at most this many training rows are scored with 5 folds repeated 5 times. 0 turns it off.
    public var repeatBelow = 0
    public var seed = 42

    public var numericImputation = NumericImputation.mean
    public var categoricalImputation = CategoricalImputation.constant
    public var missingIndicators = false
    public var unknownLevels = UnknownLevels.leastFrequent
    public var combineRare = false
    public var rareThreshold = 0.1
    public var maxOneHotLevels = 50
    public var normalization = Normalization.none
    public var transformation = PowerTransform.none
    public var targetTransform = TargetTransform.none
    public var fixImbalance = false

    public var interactions = false
    public var ratios = false
    public var interactionKeep = 0.1
    public var polynomial = false
    public var polynomialDegree = 2
    public var polynomialKeep = 0.1
    public var trigonometry = false
    public var groupFeatures: [String] = []
    public var binFeatures: [String] = []

    public var selectFeatures = false
    public var selectShare = 0.8
    public var removeMulticollinear = false
    public var multicollinearThreshold = 0.9
    public var removePerfectCollinear = false
    public var pca = PCAMethod.none
    public var pcaComponents = 0.99
    public var ignoreLowVariance = false

    public var clusterFeature = false
    public var clusterIterations = 20
    public var removeOutliers = false
    public var outlierShare = 0.05
    public init() {}
}

/// Monotone power transforms with maximum-likelihood lambda.
enum Power {
    static func yeoJohnson(_ x: Double, _ l: Double) -> Double {
        if x >= 0 { return abs(l) < 1e-9 ? log1p(x) : (pow(x + 1, l) - 1) / l }
        return abs(l - 2) < 1e-9 ? -log1p(-x) : -(pow(1 - x, 2 - l) - 1) / (2 - l)
    }
    static func inverseYeoJohnson(_ z: Double, _ l: Double) -> Double {
        if z >= 0 { return abs(l) < 1e-9 ? expm1(z) : pow(max(z * l + 1, 1e-12), 1 / l) - 1 }
        return abs(l - 2) < 1e-9 ? -expm1(-z) : 1 - pow(max(1 - (2 - l) * z, 1e-12), 1 / (2 - l))
    }
    static func boxCox(_ x: Double, _ l: Double) -> Double { abs(l) < 1e-9 ? log(x) : (pow(x, l) - 1) / l }
    static func inverseBoxCox(_ z: Double, _ l: Double) -> Double { abs(l) < 1e-9 ? exp(z) : pow(max(z * l + 1, 1e-12), 1 / l) }
    static func lambda(_ x: [Double], box: Bool) -> Double {
        let logs = x.reduce(0) { $0 + (box ? log($1) : ($1 >= 0 ? 1 : -1) * log1p(abs($1))) }
        func nll(_ l: Double) -> Double {
            let z = x.map { box ? boxCox($0, l) : yeoJohnson($0, l) }, m = Stats.mean(z)
            let v = z.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Double(z.count)
            return v.isFinite && v > 0 ? 0.5 * Double(z.count) * log(v) - (l - 1) * logs : .infinity
        }
        var a = -3.0, b = 5.0
        let g = 0.6180339887498949
        var c = b - g * (b - a), d = a + g * (b - a), fc = nll(c), fd = nll(d)
        for _ in 0..<50 {
            if fc < fd { b = d; d = c; fd = fc; c = b - g * (b - a); fc = nll(c) } else { a = c; c = d; fc = fd; d = a + g * (b - a); fd = nll(d) }
        }
        return (a + b) / 2
    }
}

/// Reversible transform of a regression target.
public struct TargetScaler: Codable, Sendable {
    var kind: TargetTransform = .none
    var lambda = 1.0, lowest = 0.0, highest = 0.0
    static func fit(_ y: [Double], _ kind: TargetTransform) throws -> TargetScaler {
        var s = TargetScaler(); s.kind = kind
        if kind == .none { return s }
        if kind == .boxCox && y.contains(where: { $0 <= 0 }) { throw EidoError("Box-Cox needs a target that is always above zero. Choose Yeo-Johnson instead.") }
        s.lambda = Power.lambda(y, box: kind == .boxCox)
        let z = y.map(s.forward), span = (z.max()! - z.min()!) * 0.5
        s.lowest = z.min()! - span; s.highest = z.max()! + span
        return s
    }
    func forward(_ v: Double) -> Double { switch kind { case .none: return v; case .boxCox: return Power.boxCox(v, lambda); case .yeoJohnson: return Power.yeoJohnson(v, lambda) } }
    func inverse(_ v: Double) -> Double {
        if kind == .none { return v }
        let c = min(highest, max(lowest, v))
        return kind == .boxCox ? Power.inverseBoxCox(c, lambda) : Power.inverseYeoJohnson(c, lambda)
    }
}

/// A fitted chain from raw table to model matrix. Learns everything from training rows only.
public struct Preprocessor: Codable, Sendable {
    struct NumericInput: Codable, Sendable { var name: String; var fill: Double; var indicator: Bool }
    struct TextInput: Codable, Sendable {
        var name: String; var levels: [String]; var fill: String; var unknown: String
        var rare: Set<String>
        var frequency: [String: Double]     // non-empty when encoded by frequency instead of one-hot
    }
    struct DateInput: Codable, Sendable { var name: String; var style: Dates.Style; var parts: [Dates.Part]; var fills: [Double] }
    enum Derived: Codable, Sendable { case product([Int]); case ratio(Int, Int); case power(Int, Int); case sine(Int), cosine(Int), tangent(Int) }
    enum Step: Codable, Sendable {
        case groupStats([Int])
        case bins(Int, centers: [Double])
        case derive([Derived])
        case yeoJohnson([Double])
        case quantile([[Double]])
        case scale(shift: [Double], scale: [Double])
        case appendText
        case clusters(mean: [Double], scale: [Double], centers: Matrix)
        case select([Int])
        case project(mean: [Double], scale: [Double], components: Matrix)
        case kernelProject(mean: [Double], scale: [Double], landmarks: Matrix, gamma: Double, vectors: Matrix, columnMeans: [Double], grandMean: Double)
    }
    var numeric: [NumericInput] = []
    var text: [TextInput] = []
    var dates: [DateInput]?         // optional, so that models saved before dates were read still open
    var steps: [Step] = []
    public private(set) var featureNames: [String] = []
    /// Raw column behind each feature, or nil when several columns feed it.
    public private(set) var inputs: [String] = []

    /// Raw columns that the chain reads.
    var inputNames: Set<String> { Set(numeric.map(\.name) + text.map(\.name) + (dates ?? []).map(\.name)) }

    public func transform(_ t: Table) throws -> Matrix {
        var M = try numericMatrix(t)
        let T = try textMatrix(t)
        for s in steps { M = Preprocessor.apply(s, M, T) }
        return M
    }

    private func numericMatrix(_ t: Table) throws -> Matrix {
        var cols = [[Double]](), flags = [[Double]]()
        for c in numeric {
            guard let col = t[c.name] else { throw EidoError("The column \"\(c.name)\" is missing.") }
            let v = col.numbers
            cols.append(v.map { $0.isNaN ? c.fill : $0 })
            if c.indicator { flags.append(v.map { $0.isNaN ? 1 : 0 }) }
        }
        var parts = [[Double]]()
        for d in dates ?? [] {
            guard let col = t[d.name] else { throw EidoError("The column \"\(d.name)\" is missing.") }
            parts += Preprocessor.split(col, d.style, d.parts).enumerated().map { q, v in v.map { $0.isNaN ? d.fills[q] : $0 } }
        }
        return Matrix(columns: cols + flags + parts, rows: t.rowCount)
    }
    /// One column of numbers for each part of a date, with NaN where the date is missing or unreadable.
    static func split(_ c: Column, _ style: Dates.Style, _ parts: [Dates.Part]) -> [[Double]] {
        let v = c.strings, block = 8192
        let chunks = parallelMap((v.count + block - 1) / block) { q -> [[Double]] in
            var out = [[Double]](repeating: [], count: parts.count)
            for i in (q * block)..<min(v.count, (q + 1) * block) {
                let s = v[i].flatMap { Dates.parse($0, style) }
                for k in parts.indices { out[k].append(s?.value(parts[k]) ?? .nan) }
            }
            return out
        }
        return parts.indices.map { k in chunks.flatMap { $0[k] } }
    }
    private func textMatrix(_ t: Table) throws -> Matrix {
        var cols = [[Double]]()
        for c in text {
            guard let col = t[c.name] else { throw EidoError("The column \"\(c.name)\" is missing.") }
            let v = col.strings.map { s -> String in
                let s = s ?? c.fill
                return c.rare.contains(s) ? "Rare levels" : s
            }
            if !c.frequency.isEmpty { cols.append(v.map { c.frequency[$0] ?? 0 }); continue }
            let known = Set(c.levels), w = v.map { known.contains($0) ? $0 : c.unknown }
            for l in Preprocessor.dummies(c.levels) { cols.append(w.map { $0 == l ? 1 : 0 }) }
        }
        return Matrix(columns: cols, rows: t.rowCount)
    }
    /// Two-level columns need only one indicator.
    static func dummies(_ levels: [String]) -> [String] { levels.count == 2 ? [levels[1]] : levels }

    static func apply(_ s: Step, _ M: Matrix, _ T: Matrix) -> Matrix {
        switch s {
        case .appendText: return M.appendingColumns(T)
        case .select(let idx): return M.selectCols(idx)
        case .scale(let shift, let scale): return M.standardized(shift, scale)
        case .yeoJohnson(let l):
            var m = M
            for i in 0..<M.rows { for j in l.indices { m[i, j] = Power.yeoJohnson(M[i, j], l[j]) } }
            return m
        case .quantile(let q):
            var m = M
            for i in 0..<M.rows { for j in q.indices { m[i, j] = Stats.normalQuantile(rank(M[i, j], q[j])) } }
            return m
        case .groupStats(let g):
            var add = Matrix(rows: M.rows, cols: 6)
            for i in 0..<M.rows {
                let v = g.map { M[i, $0] }, s = v.sorted()
                var mode = s[0], bestRun = 0, run = 0
                for k in s.indices { run = k > 0 && s[k] == s[k - 1] ? run + 1 : 1; if run > bestRun { bestRun = run; mode = s[k] } }
                for (k, x) in [s[0], s[s.count - 1], Stats.mean(v), Stats.std(v), Stats.quantile(sorted: s, 0.5), mode].enumerated() { add[i, k] = x }
            }
            return M.appendingColumns(add)
        case .bins(let j, let centers):
            var add = Matrix(rows: M.rows, cols: centers.count)
            for i in 0..<M.rows { add[i, centers.indices.min { abs(centers[$0] - M[i, j]) < abs(centers[$1] - M[i, j]) }!] = 1 }
            return M.appendingColumns(add)
        case .derive(let d): return M.appendingColumns(derived(d, M))
        case .clusters(let mean, let scale, let c):
            let D = pairwiseSquared(M.standardized(mean, scale), c)
            var add = Matrix(rows: M.rows, cols: c.rows)
            for i in 0..<M.rows { add[i, argmax(D.row(i).map { -$0 })] = 1 }
            return M.appendingColumns(add)
        case .project(let mean, let scale, let c): return M.standardized(mean, scale).times(c)
        case .kernelProject(let mean, let scale, let L, let gamma, let V, let cm, let gm):
            var K = pairwiseSquared(M.standardized(mean, scale), L)
            for i in 0..<K.rows {
                for j in 0..<K.cols { K[i, j] = exp(-gamma * K[i, j]) }
                let m = Stats.mean(K.row(i))
                for j in 0..<K.cols { K[i, j] += gm - m - cm[j] }
            }
            return K.times(V)
        }
    }
    static func derived(_ d: [Derived], _ M: Matrix) -> Matrix {
        var out = Matrix(rows: M.rows, cols: d.count)
        for i in 0..<M.rows { for (k, f) in d.enumerated() {
            let v: Double
            switch f {
            case .product(let c): v = c.reduce(1) { $0 * M[i, $1] }
            case .ratio(let a, let b): let q = M[i, b]; v = abs(q) < 1e-12 ? 0 : M[i, a] / q
            case .power(let a, let p): v = pow(M[i, a], Double(p))
            case .sine(let a): v = sin(M[i, a])
            case .cosine(let a): v = cos(M[i, a])
            case .tangent(let a): v = max(-1e6, min(1e6, tan(M[i, a])))
            }
            out[i, k] = v.isFinite ? v : 0
        } }
        return out
    }
    /// Position of a value among reference quantiles, in (0, 1).
    static func rank(_ v: Double, _ q: [Double]) -> Double {
        if q.count < 2 { return 0.5 }
        var lo = 0, hi = q.count
        while lo < hi { let m = (lo + hi) / 2; if q[m] < v { lo = m + 1 } else { hi = m } }
        var up = lo
        while up < q.count && q[up] == v { up += 1 }
        let n = Double(q.count - 1)
        let r = up > lo ? Double(lo + up - 1) / 2 / n : (lo == 0 ? 0 : (lo == q.count ? 1 : (Double(lo - 1) + (v - q[lo - 1]) / (q[lo] - q[lo - 1])) / n))
        return min(1 - 1e-3, max(1e-3, r))
    }

    // MARK: Fitting

    /// Strength of the link between each column and the target, on a 0...1 scale.
    static func relevance(_ M: Matrix, _ y: [Double]?, _ o: Objective) -> [Double] {
        guard let y else { return [Double](repeating: 0, count: M.cols) }
        return parallelMap(M.cols) { j in
            let c = M.column(j)
            guard case .classification(let K) = o else { return abs(Stats.correlation(c, y)) }
            return (0..<K).map { k in abs(Stats.correlation(c, y.map { Int($0) == k ? 1 : 0 })) }.max() ?? 0
        }
    }

    /// Returns the fitted chain, the transformed training rows, and which training rows were kept.
    public static func fit(_ t: Table, y: [Double]?, objective o: Objective, config c: PrepConfig) throws -> (Preprocessor, Matrix, [Int]) {
        var p = Preprocessor()
        let table = t.dropping(c.ignored)
        var names = [String](), origin = [String]()
        for col in table.columns {
            if case .numeric(let v) = col.values {
                let ok = v.filter { !$0.isNaN }
                if ok.isEmpty { continue }
                let fill = c.numericImputation == .mean ? Stats.mean(ok) : (c.numericImputation == .median ? Stats.median(ok) : 0)
                p.numeric.append(NumericInput(name: col.name, fill: fill, indicator: c.missingIndicators && ok.count < v.count))
            } else if let style = Dates.style(col) {
                // Only the parts that change can teach a model something.
                var d = DateInput(name: col.name, style: style, parts: [], fills: [])
                for (part, v) in zip(Dates.Part.allCases, Preprocessor.split(col, style, Dates.Part.allCases)) {
                    let ok = v.filter { !$0.isNaN }
                    guard let first = ok.first, ok.contains(where: { $0 != first }) else { continue }
                    d.parts.append(part); d.fills.append(Stats.median(ok))
                }
                if !d.parts.isEmpty { p.dates = (p.dates ?? []) + [d] }
            } else {
                let raw = col.strings
                var counts = [String: Int]()
                for s in raw { if let s { counts[s, default: 0] += 1 } }
                if counts.isEmpty { continue }
                let order = counts.sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }
                if c.ignoreLowVariance, order.count > 1, Double(order.count) / Double(raw.count) < 0.1, Double(order[0].value) / Double(order[1].value) > 20 { continue }
                let fill = c.categoricalImputation == .mode ? order[0].key : "Not available"
                let missing = raw.count - counts.values.reduce(0, +)
                if missing > 0 { counts[fill, default: 0] += missing }
                var rare = Set<String>()
                if c.combineRare {
                    rare = Set(counts.filter { Double($0.value) / Double(raw.count) < c.rareThreshold }.keys)
                    if rare.count > 1 { counts["Rare levels"] = rare.reduce(0) { $0 + counts[$1]! }; for r in rare { counts[r] = nil } } else { rare = [] }
                }
                let ranked = counts.sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }
                let unknown = c.unknownLevels == .leastFrequent ? ranked.last!.key : ranked[0].key
                let freq = counts.count > c.maxOneHotLevels ? counts.mapValues { Double($0) / Double(raw.count) } : [:]
                p.text.append(TextInput(name: col.name, levels: counts.keys.sorted(), fill: fill, unknown: unknown, rare: rare, frequency: freq))
            }
        }
        names = p.numeric.map(\.name); origin = names
        for n in p.numeric where n.indicator { names.append("\(n.name) is missing"); origin.append(n.name) }
        for d in p.dates ?? [] { for q in d.parts { names.append("\(d.name) \(q.rawValue)"); origin.append(d.name) } }
        let numericCount = p.numeric.count
        var M = try p.numericMatrix(table)
        let T = try p.textMatrix(table)
        func add(_ s: Step, _ newNames: [String], _ from: [String]) { M = apply(s, M, T); p.steps.append(s); names += newNames; origin += from }

        let base = Array(0..<numericCount)
        let group = c.groupFeatures.compactMap { g in p.numeric.firstIndex { $0.name == g } }
        if group.count > 1 { add(.groupStats(group), ["min", "max", "mean", "std", "median", "mode"].map { "group \($0)" }, [String](repeating: "Feature group", count: 6)) }
        for f in c.binFeatures {
            guard let j = p.numeric.firstIndex(where: { $0.name == f }) else { continue }
            let v = M.column(j), k = min(Set(v).count, max(2, min(20, Int((log2(Double(v.count)) + 1).rounded(.up)))))
            if k < 2 { continue }
            let centers = Clusterers.kMeans(Matrix(rows: v.count, cols: 1, data: v), k: k, seed: c.seed).centers.data.sorted()
            add(.bins(j, centers: centers), centers.indices.map { "\(f) bin \($0 + 1)" }, [String](repeating: f, count: k))
        }
        // Generated features are ranked by relevance and only the best share is kept.
        func derive(_ all: [Derived], keep: Double) {
            var pool = all
            if pool.count > 5000 { var rng = SeededRandom(c.seed); pool = Array(pool.shuffled(using: &rng).prefix(5000)) }
            if pool.isEmpty { return }
            let score = relevance(derived(pool, M), y, o)
            let n = max(1, Int((Double(pool.count) * min(1, max(0, keep))).rounded(.up)))
            let chosen = pool.indices.sorted { score[$0] > score[$1] }.prefix(n).map { pool[$0] }
            func label(_ d: Derived) -> (String, String) {
                switch d {
                case .product(let v): return (v.map { names[$0] }.joined(separator: " × "), Set(v).count == 1 ? names[v[0]] : "Interactions")
                case .ratio(let a, let b): return ("\(names[a]) / \(names[b])", "Interactions")
                case .power(let a, let q): return ("\(names[a])^\(q)", names[a])
                case .sine(let a): return ("sin(\(names[a]))", names[a])
                case .cosine(let a): return ("cos(\(names[a]))", names[a])
                case .tangent(let a): return ("tan(\(names[a]))", names[a])
                }
            }
            let l = chosen.map(label)
            add(.derive(chosen), l.map { $0.0 }, l.map { $0.1 })
        }
        var pairs = [Derived]()
        if c.interactions { for a in base { for b in base where b > a { pairs.append(.product([a, b])) } } }
        if c.ratios { for a in base { for b in base where b != a { pairs.append(.ratio(a, b)) } } }
        derive(pairs, keep: c.interactionKeep)
        if c.polynomial && c.polynomialDegree >= 2 {
            var terms = [Derived](), layer = base.map { [$0] }
            for d in 2...min(4, c.polynomialDegree) {
                layer = layer.flatMap { t in base.filter { $0 >= t.last! }.map { t + [$0] } }
                terms += layer.map { t in Set(t).count == 1 ? .power(t[0], d) : .product(t) }
                if terms.count > 20_000 { break }
            }
            derive(terms, keep: c.polynomialKeep)
        }
        if c.trigonometry { derive(base.flatMap { [Derived.sine($0), .cosine($0), .tangent($0)] }, keep: c.polynomialKeep) }

        if M.cols > 0 {
            switch c.transformation {
            case .none: break
            case .yeoJohnson:
                let m = M
                add(.yeoJohnson(parallelMap(M.cols) { Power.lambda(m.column($0), box: false) }), [], [])
            case .quantile:
                let m = M
                add(.quantile(parallelMap(M.cols) { j in let s = m.column(j).sorted(); return (0..<min(1000, s.count)).map { Stats.quantile(sorted: s, Double($0) / Double(max(1, min(1000, s.count) - 1))) } }), [], [])
            }
            func nonZero(_ v: Double) -> Double { abs(v) > 1e-12 ? v : 1 }
            switch c.normalization {
            case .none: break
            case .zscore: let m = M.columnMeans; add(.scale(shift: m, scale: M.columnScales(means: m)), [], [])
            case .minmax, .maxabs, .robust:
                var shift = [Double](), scale = [Double]()
                for j in 0..<M.cols {
                    let s = M.column(j).sorted()
                    switch c.normalization {
                    case .minmax: shift.append(s[0]); scale.append(nonZero(s.last! - s[0]))
                    case .maxabs: shift.append(0); scale.append(nonZero(max(abs(s[0]), abs(s.last!))))
                    default: shift.append(Stats.quantile(sorted: s, 0.5)); scale.append(nonZero(Stats.quantile(sorted: s, 0.75) - Stats.quantile(sorted: s, 0.25)))
                    }
                }
                add(.scale(shift: shift, scale: scale), [], [])
            }
        }
        if T.cols > 0 {
            var n = [String](), f = [String]()
            for x in p.text { let d = x.frequency.isEmpty ? dummies(x.levels).map { "\(x.name) = \($0)" } : ["\(x.name) frequency"]; n += d; f += [String](repeating: x.name, count: d.count) }
            add(.appendText, n, f)
        }
        guard M.cols > 0, M.rows > 1 else { throw EidoError("No usable feature columns are left.") }

        var keep = Array(0..<M.rows)
        if c.removeOutliers && c.outlierShare > 0 && M.rows > 10 {
            // Distance in whitened principal component space.
            let mean = M.columnMeans, scale = M.columnScales(means: mean), Z = M.standardized(mean, scale)
            var C = Z.transposed.times(Z)
            for i in C.data.indices { C.data[i] /= Double(M.rows) }
            let e = LinAlg.topEigen(C, min(10, M.cols)), S = Z.times(e.vectors)
            let d = (0..<M.rows).map { i in (0..<S.cols).reduce(0) { $0 + S[i, $1] * S[i, $1] / max(e.values[$1], 1e-6) } }
            let drop = Set(d.indices.sorted { d[$0] > d[$1] }.prefix(Int(Double(M.rows) * min(0.5, c.outlierShare))))
            keep = keep.filter { !drop.contains($0) }
            M = M.selectRows(keep)
        }
        let yk = y.map { y in keep.map { y[$0] } }
        // Text is already appended, so later steps never look at T.
        if c.clusterFeature && M.rows >= 10 {
            let mean = M.columnMeans, scale = M.columnScales(means: mean), Z = M.standardized(mean, scale)
            let runs = (2...min(8, M.rows / 2)).map { k -> (Double, Matrix) in
                let r = Clusterers.kMeans(Z, k: k, seed: c.seed, iterations: max(1, c.clusterIterations))
                return (Clusterers.scores(Z, r.labels)["Calinski-Harabasz"] ?? 0, r.centers)
            }
            let best = runs.max { $0.0 < $1.0 }!.1
            add(.clusters(mean: mean, scale: scale, centers: best), (0..<best.rows).map { "Data cluster \($0 + 1)" }, [String](repeating: "Data cluster", count: best.rows))
        }
        func select(_ idx: [Int]) {
            if idx.count == M.cols || idx.isEmpty { return }
            M = M.selectCols(idx); p.steps.append(.select(idx)); names = idx.map { names[$0] }; origin = idx.map { origin[$0] }
        }
        if c.removeMulticollinear || c.removePerfectCollinear {
            let limit = c.removeMulticollinear ? min(c.multicollinearThreshold, 0.999999) : 0.999999
            let mean = M.columnMeans, Z = M.standardized(mean, M.columnScales(means: mean)), R = Z.transposed.times(Z)
            let r = relevance(M, yk, o), order = (0..<M.cols).sorted { r[$0] != r[$1] ? r[$0] > r[$1] : $0 < $1 }
            var kept = [Int]()
            for j in order where !kept.contains(where: { abs(R[j, $0]) / Double(M.rows) >= limit }) { kept.append(j) }
            select(kept.sorted())
        }
        if c.selectFeatures, let yk {
            var opt = GrowOptions(); opt.featureFraction = max(0.3, 1 / Double(M.cols).squareRoot()); opt.minSamplesLeaf = 3
            let imp = TreeLearners.forest(M, yk, o, w: nil, count: 100, bootstrap: true, options: opt, seed: c.seed).gainImportance
            let r = relevance(M, yk, o), rs = max(r.reduce(0, +), 1e-12)
            let score = imp.indices.map { imp[$0] + r[$0] / rs }, total = score.reduce(0, +)
            var kept = [Int](), acc = 0.0
            for j in score.indices.sorted(by: { score[$0] > score[$1] }) { if acc >= c.selectShare * total && !kept.isEmpty { break }; kept.append(j); acc += score[j] }
            select(kept.sorted())
        }
        if c.pca != .none {
            let mean = M.columnMeans, scale = M.columnScales(means: mean), Z = M.standardized(mean, scale)
            func count(_ values: [Double]) -> Int {
                if c.pcaComponents >= 1 { return min(values.count, Int(c.pcaComponents)) }
                let t = values.reduce(0) { $0 + max(0, $1) }
                var a = 0.0
                for (i, v) in values.enumerated() { a += max(0, v); if a >= c.pcaComponents * t { return i + 1 } }
                return values.count
            }
            let step: Step
            if c.pca == .kernel {
                var rng = SeededRandom(c.seed)
                let L = Z.rows > 500 ? Z.selectRows(Array(Array(0..<Z.rows).shuffled(using: &rng).prefix(500))) : Z
                let gamma = 1 / Double(max(1, Z.cols))
                var K = Learners.rbf(L, gamma)
                let cm = K.columnMeans, gm = Stats.mean(cm)
                for i in 0..<K.rows { for j in 0..<K.cols { K[i, j] += gm - cm[i] - cm[j] } }
                let e = LinAlg.topEigen(K, min(50, L.rows))
                let n = max(1, min(count(e.values), e.values.filter { $0 > 1e-8 }.count))
                var V = e.vectors.selectCols(Array(0..<n))
                for i in 0..<V.rows { for j in 0..<n { V[i, j] /= max(e.values[j], 1e-12).squareRoot() } }
                step = .kernelProject(mean: mean, scale: scale, landmarks: L, gamma: gamma, vectors: V, columnMeans: cm, grandMean: gm)
            } else {
                // Accumulating the covariance needs memory for one matrix only, so linear and incremental agree.
                var C = Z.transposed.times(Z)
                for i in C.data.indices { C.data[i] /= Double(Z.rows) }
                let e = LinAlg.eigenSymmetric(C)
                step = .project(mean: mean, scale: scale, components: e.vectors.selectCols(Array(0..<max(1, count(e.values)))))
            }
            M = apply(step, M, T); p.steps.append(step)
            names = (0..<M.cols).map { "Component \($0 + 1)" }; origin = names
        }
        p.featureNames = names; p.inputs = origin
        return (p, M, keep)
    }
}

/// Synthetic minority oversampling.
enum Smote {
    /// `source` is the row each output row came from.
    static func balance(_ X: Matrix, _ y: [Double], classes: Int, seed: Int) -> (X: Matrix, y: [Double], source: [Int]) {
        var rows = [[Int]](repeating: [], count: classes)
        for i in y.indices { rows[Int(y[i])].append(i) }
        let most = rows.map(\.count).max() ?? 0
        let mean = X.columnMeans, Z = X.standardized(mean, X.columnScales(means: mean))
        var data = X.data, labels = y, source = Array(y.indices), rng = SeededRandom(seed)
        for c in 0..<classes where rows[c].count > 1 && rows[c].count < most {
            let r = rows[c], S = Z.selectRows(r), k = min(5, r.count - 1)
            let near = nearest(S, k)
            for _ in 0..<(most - r.count) {
                let i = rng.int(r.count), j = near[i][rng.int(k)], u = rng.uniform()
                for q in 0..<X.cols { data.append(X[r[i], q] + u * (X[r[j], q] - X[r[i], q])) }
                labels.append(Double(c)); source.append(r[i])
            }
        }
        return (Matrix(rows: labels.count, cols: X.cols, data: data), labels, source)
    }
    /// The k closest other rows of each row, without holding every distance in memory.
    static func nearest(_ S: Matrix, _ k: Int) -> [[Int]] {
        parallelMap(S.rows) { i in
            S.data.withUnsafeBufferPointer { sp in
                guard let s = sp.baseAddress else { return Array((0..<S.rows).filter { $0 != i }.prefix(k)) }
                var best = [(Double, Int)]()
                for j in 0..<S.rows where j != i {
                    let d = squaredDistance(s + i * S.cols, s + j * S.cols, S.cols)
                    if best.count == k && d >= best[k - 1].0 { continue }
                    var p = best.count
                    while p > 0 && best[p - 1].0 > d { p -= 1 }
                    best.insert((d, j), at: p)
                    if best.count > k { best.removeLast() }
                }
                return best.map(\.1)
            }
        }
    }
}
