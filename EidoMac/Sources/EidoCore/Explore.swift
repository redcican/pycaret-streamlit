import Foundation

// MARK: - Tests

/// Tail probabilities and entropy helpers, checked against SciPy and scikit-learn.
enum Significance {
    static func logGamma(_ x: Double) -> Double {
        // Lanczos approximation, g = 7.
        let c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]
        if x < 0.5 { return log(Double.pi / abs(sin(Double.pi * x))) - logGamma(1 - x) }
        let z = x - 1, t = z + 7.5
        var s = c[0]
        for i in 1..<9 { s += c[i] / (z + Double(i)) }
        return 0.5 * log(2 * Double.pi) + (z + 0.5) * log(t) - t + log(s)
    }
    static func digamma(_ value: Double) -> Double {
        var x = value, r = 0.0
        while x < 10 { r -= 1 / x; x += 1 }
        let f = 1 / (x * x)
        var tail = 0.0
        for c in [1.0 / 132, 1.0 / 240, 1.0 / 252, 1.0 / 120, 1.0 / 12] { tail = f * (c - tail) }
        return r + log(x) - 0.5 / x - tail
    }
    /// Regularized incomplete beta function, by its continued fraction.
    static func beta(_ x: Double, _ a: Double, _ b: Double) -> Double {
        if x <= 0 { return 0 }
        if x >= 1 { return 1 }
        if x > (a + 1) / (a + b + 2) { return 1 - beta(1 - x, b, a) }
        let gammas: Double = logGamma(a + b) - logGamma(a) - logGamma(b), front: Double = exp(gammas + a * log(x) + b * log1p(-x)) / a
        var c = 1.0, d = 1 - (a + b) * x / (a + 1)
        d = 1 / (abs(d) < 1e-300 ? 1e-300 : d)
        var f = d
        for i in 1..<10_000 {
            let m = Double(i), e: Double = a + 2 * m
            let even: Double = m * (b - m) * x / ((e - 1) * e), odd: Double = -(a + m) * (a + b + m) * x / (e * (e + 1))
            for u in [even, odd] {
                d = 1 + u * d; d = 1 / (abs(d) < 1e-300 ? 1e-300 : d)
                c = 1 + u / c; if abs(c) < 1e-300 { c = 1e-300 }
                f *= c * d
            }
            if abs(c * d - 1) < 1e-14 { break }
        }
        return front * f
    }
    /// Chance of an F value at least this large when there is no relation.
    static func fTail(_ f: Double, _ d1: Double, _ d2: Double) -> Double {
        if f.isNaN || d1 <= 0 || d2 <= 0 { return .nan }
        if f.isInfinite { return 0 }
        return beta(d2 / (d2 + d1 * f), d2 / 2, d1 / 2)
    }
    /// Chance of a chi-squared value at least this large when there is no relation.
    static func chiTail(_ x: Double, _ k: Double) -> Double {
        if x.isNaN || k <= 0 { return .nan }
        if x <= 0 { return 1 }
        let a = k / 2, z = x / 2, front = exp(a * log(z) - z - logGamma(a))
        if z < a + 1 {
            var t = 1 / a, s = t, n = a
            for _ in 0..<10_000 { n += 1; t *= z / n; s += t; if t < s * 1e-15 { break } }
            return max(0, 1 - front * s)
        }
        var b = z + 1 - a, c = 1e300, d = 1 / b, h = d
        for i in 1..<10_000 {
            let q = -Double(i) * (Double(i) - a)
            b += 2
            d = q * d + b; d = 1 / (abs(d) < 1e-300 ? 1e-300 : d)
            c = b + q / c; if abs(c) < 1e-300 { c = 1e-300 }
            h *= c * d
            if abs(c * d - 1) < 1e-15 { break }
        }
        return front * h
    }
    /// One-way analysis of variance of `v` between the groups `g`.
    static func anova(_ v: [Double], by g: [Double]) -> (f: Double, p: Double) {
        var sum = [Double: (n: Double, s: Double)](), n = 0.0, s = 0.0
        for i in v.indices where !v[i].isNaN && !g[i].isNaN { let q = sum[g[i]] ?? (0, 0); sum[g[i]] = (q.n + 1, q.s + v[i]); n += 1; s += v[i] }
        let k = Double(sum.count), mean = s / n
        guard k > 1, n > k else { return (.nan, .nan) }
        var within = 0.0, total = 0.0
        for i in v.indices where !v[i].isNaN && !g[i].isNaN { let q = sum[g[i]]!, e = v[i] - q.s / q.n, t = v[i] - mean; within += e * e; total += t * t }
        guard total > 1e-20 * n * mean * mean, total > 0 else { return (.nan, .nan) }
        let between = sum.values.reduce(0) { $0 + $1.n * ($1.s / $1.n - mean) * ($1.s / $1.n - mean) }
        let f = within > 1e-14 * total ? (between / (k - 1)) / (within / (n - k)) : .infinity
        return (f, fTail(f, k - 1, n - k))
    }
    /// Chi-squared test of independence between two category columns.
    static func chi(_ a: [Double], _ b: [Double]) -> (x: Double, p: Double) {
        let (cell, ra, rb, n) = crossTable(a, b), k = Double((ra.count - 1) * (rb.count - 1))
        guard k > 0 else { return (.nan, .nan) }
        var s = 0.0             // chi² / n + 1, from the filled cells alone
        for (c, o) in cell { s += o * o / (ra[c.a]! * rb[c.b]!) }
        let x = max(0, n * (s - 1))
        return (x, chiTail(x, k))
    }
    struct Cell: Hashable { let a: Int, b: Int }
    static func crossTable(_ a: [Double], _ b: [Double]) -> (cell: [Cell: Double], a: [Int: Double], b: [Int: Double], n: Double) {
        var cell = [Cell: Double](), ra = [Int: Double](), rb = [Int: Double](), n = 0.0
        for i in a.indices where !a[i].isNaN && !b[i].isNaN { let u = Int(a[i]), v = Int(b[i]); cell[Cell(a: u, b: v), default: 0] += 1; ra[u, default: 0] += 1; rb[v, default: 0] += 1; n += 1 }
        return (cell, ra, rb, n)
    }
}

/// How much knowing one column tells about another, in nats, by the nearest-neighbor estimates that scikit-learn uses.
enum MutualInformation {
    /// Unit spread and a trace of noise, which separates equal values.
    private static func ready(_ v: [Double], _ seed: Int) -> [Double] {
        let m = Stats.mean(v), sd = (v.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Double(max(1, v.count))).squareRoot(), s = sd > 0 ? sd : 1
        let scale = 1e-10 * max(1, v.reduce(0) { $0 + abs($1 / s) } / Double(max(1, v.count)))
        var rng = SeededRandom(seed)
        return v.map { $0 / s + scale * rng.normal() }
    }
    /// How many values of an ascending list lie within `r` of the value at position `i`, itself included.
    private static func within(_ s: UnsafeBufferPointer<Double>, _ v: Double, _ r: Double) -> Int {
        func first(_ test: (Double) -> Bool) -> Int { var lo = 0, hi = s.count; while lo < hi { let m = (lo + hi) / 2; if test(s[m]) { hi = m } else { lo = m + 1 } }; return lo }
        return first { $0 > v && $0 - v > r } - first { $0 >= v || v - $0 <= r }
    }
    /// Kraskov's estimate for two number columns.
    static func numbers(_ a: [Double], _ b: [Double], k: Int = 3) -> Double {
        let n = a.count
        guard n > k + 1 else { return .nan }
        let x = ready(a, 1), y = ready(b, 2), o = x.indices.sorted { x[$0] < x[$1] }, xs = o.map { x[$0] }, ys = o.map { y[$0] }, sy = ys.sorted()
        var total = 0.0, near = [Double](repeating: 0, count: k)
        xs.withUnsafeBufferPointer { xp in ys.withUnsafeBufferPointer { yp in sy.withUnsafeBufferPointer { sp in
            for i in 0..<n {
                for q in 0..<k { near[q] = .infinity }
                var lo = i - 1, hi = i + 1
                while true {
                    // Walk outward along x until no closer point is possible.
                    let dl = lo >= 0 ? xp[i] - xp[lo] : .infinity, dh = hi < n ? xp[hi] - xp[i] : .infinity
                    if min(dl, dh) >= near[k - 1] { break }
                    let j: Int, dx: Double
                    if dl <= dh { j = lo; dx = dl; lo -= 1 } else { j = hi; dx = dh; hi += 1 }
                    let d = max(dx, abs(yp[i] - yp[j]))
                    if d < near[k - 1] { var q = k - 1; while q > 0 && near[q - 1] > d { near[q] = near[q - 1]; q -= 1 }; near[q] = d }
                }
                let r = max(0, near[k - 1].nextDown)
                total += Significance.digamma(Double(within(xp, xp[i], r))) + Significance.digamma(Double(within(sp, yp[i], r)))
            }
        } } }
        return max(0, Significance.digamma(Double(n)) + Significance.digamma(Double(k)) - total / Double(n))
    }
    /// Ross's estimate for a number column and a category column.
    static func mixed(_ a: [Double], groups g: [Double], k: Int = 3) -> Double {
        let x = ready(a, 1), parts = Dictionary(grouping: x.indices) { g[$0] }.values.filter { $0.count > 1 }
        let all = parts.flatMap { $0.map { x[$0] } }.sorted()
        guard all.count > 1 else { return .nan }
        var total = 0.0
        all.withUnsafeBufferPointer { ap in
            for p in parts {
                let s = p.map { x[$0] }.sorted(), m = s.count, kk = min(k, m - 1)
                total += Double(m) * (Significance.digamma(Double(kk)) - Significance.digamma(Double(m)))
                for i in 0..<m {
                    var lo = i - 1, hi = i + 1, r = 0.0
                    for _ in 0..<kk {
                        let dl = lo >= 0 ? s[i] - s[lo] : .infinity, dh = hi < m ? s[hi] - s[i] : .infinity
                        if dl <= dh { r = dl; lo -= 1 } else { r = dh; hi += 1 }
                    }
                    total -= Significance.digamma(Double(within(ap, s[i], max(0, r.nextDown))))
                }
            }
        }
        return max(0, Significance.digamma(Double(all.count)) + total / Double(all.count))
    }
    static func groups(_ a: [Double], _ b: [Double]) -> Double {
        let (cell, ra, rb, n) = Significance.crossTable(a, b)
        guard n > 0 else { return .nan }
        return max(0, cell.reduce(0) { $0 + $1.value / n * log($1.value * n / (ra[$1.key.a]! * rb[$1.key.b]!)) })
    }
}

// MARK: - One column against another

/// How strongly one input column is related to the column to predict.
public struct Relation: Sendable, Identifiable {
    public let name: String
    public let isNumeric: Bool
    public let rows: Int            // rows where both values are known
    /// Pearson's r where a direction exists, otherwise the strength from 0 to 1.
    public let correlation: Double
    public let hasDirection: Bool
    public let spearman: Double
    public let test: String         // F or Chi²
    public let statistic: Double, p: Double
    public let mutual: Double
    public var alone = Double.nan
    public var inflation = Double.nan
    public var id: String { name }
}

public enum RelationMeasure: String, CaseIterable, Sendable {
    case correlation = "Correlation", rank = "Rank", mutual = "Mutual Info", significance = "Significance", alone = "On Its Own", overlap = "Overlap"
    public func value(_ r: Relation) -> Double {
        switch self {
        case .correlation: return r.correlation
        case .rank: return r.spearman
        case .mutual: return r.mutual
        case .significance: return r.p
        case .alone: return r.alone
        case .overlap: return r.inflation
        }
    }
    /// Strongest first. Columns without an answer come last.
    public func sorted(_ all: [Relation]) -> [Relation] {
        func key(_ r: Relation) -> (Double, Double) {
            let v = value(r)
            if v.isNaN { return (-.infinity, 0) }
            return self == .significance ? (-v, r.statistic) : (abs(v), 0)
        }
        return all.enumerated().map { ($0.offset, key($0.element), $0.element) }.sorted { $0.1 != $1.1 ? $0.1 > $1.1 : $0.0 < $1.0 }.map(\.2)
    }
}

/// Every input column measured against the column to predict, one at a time.
public struct TargetStudy: Sendable {
    public static let levelLimit = 50, neighborRows = 4000, rankRows = 100_000
    public let target: String
    public let relations: [Relation]
    public let classes: [String]        // empty for a number
    public let sampled: Bool            // some measures looked at a random part of the rows

    public init(_ t: Table, target: String, classification: Bool, ignored: Set<String> = []) throws {
        guard let y = t[target] else { throw EidoError("Choose the column to predict first.") }
        self.target = target
        let goal = Coded(y, grouped: classification || !y.isNumeric)
        guard goal.levels.count <= TargetStudy.levelLimit else { throw EidoError("\(target) has \(goal.levels.count) different values, which is too many classes to compare.") }
        classes = goal.levels
        sampled = t.rowCount > 2000
        let inputs = t.columns.filter { $0.name != target && !ignored.contains($0.name) }
        var out = parallelMap(inputs.count) { Relation(inputs[$0], goal) }
        try Stop.check()
        if classification || y.isNumeric {
            let alone = Dictionary(DataChecks.alone(t, target: target, classification: classification, ignored: ignored).compactMap { q in q.name.map { ($0, q.score) } }) { a, _ in a }
            for i in out.indices { out[i].alone = alone[out[i].name] ?? .nan }
        }
        try Stop.check()
        let numeric = inputs.filter(\.isNumeric), v = TargetStudy.inflation(numeric)
        let at = Dictionary(zip(numeric.map(\.name), v)) { a, _ in a }
        for i in out.indices { out[i].inflation = at[out[i].name] ?? .nan }
        relations = out
    }
    /// Variance inflation factors: 1 when the other number columns say nothing about a column, infinite when they give it exactly.
    static func inflation(_ all: [Column]) -> [Double] {
        guard let n = all.first?.count, n > 2 else { return all.map { _ in .nan } }
        let idx = Diagnostics.sample(n, 50_000)
        // Gaps are filled with the mean, as the models do.
        let z = parallelMap(all.count) { j -> [Double] in
            let raw = all[j].numbers, v = idx.map { raw[$0] }, ok = v.filter { !$0.isNaN }, m = Stats.mean(ok)
            let c = v.map { $0.isNaN ? 0 : $0 - m }, s = c.reduce(0) { $0 + $1 * $1 }
            return s > 1e-20 * Double(ok.count) * m * m && s > 0 ? c.map { $0 / s.squareRoot() } : []
        }
        let use = z.indices.filter { !z[$0].isEmpty }, p = use.count
        var out = [Double](repeating: .nan, count: all.count)
        if p == 0 { return out }
        let Z = Matrix(rows: p, cols: idx.count, data: use.flatMap { z[$0] })
        var R = Z.times(Z.transposed)
        for i in 0..<p { R[i, i] = 1 + 1e-9 }
        let V = LinAlg.solveSPD(R, LinAlg.identity(p))
        for (q, j) in use.enumerated() { out[j] = V[q, q] > 1e6 || V[q, q] <= 0 ? .infinity : max(1, V[q, q]) }
        return out
    }
}

/// A column as numbers. Categories become their position among the sorted levels.
struct Coded: Sendable {
    let values: [Double]
    let levels: [String]
    init(_ c: Column, grouped: Bool) {
        if !grouped { values = c.numbers; levels = []; return }
        let s = c.strings, l = Set(s.compactMap { $0 }).sorted { Double($0) != nil && Double($1) != nil ? Double($0)! < Double($1)! : $0 < $1 }
        let at = Dictionary(uniqueKeysWithValues: l.enumerated().map { ($1, Double($0)) })
        values = s.map { $0.map { at[$0]! } ?? .nan }; levels = l
    }
    var grouped: Bool { !levels.isEmpty }
}

extension Relation {
    init(_ c: Column, _ y: Coded) {
        let x = Coded(c, grouped: !c.isNumeric), tooMany = x.levels.count > TargetStudy.levelLimit || y.levels.count > TargetStudy.levelLimit
        let known = x.values.indices.filter { !x.values[$0].isNaN && !y.values[$0].isNaN }
        name = c.name; isNumeric = c.isNumeric; rows = known.count
        let empty = !c.isNumeric && !x.grouped
        guard !tooMany, !empty, known.count > 3, !Stop.requested else {
            correlation = .nan; hasDirection = false; spearman = .nan; test = "F"; statistic = .nan; p = .nan; mutual = .nan
            return
        }
        // Two classes are 0 and 1, so a correlation has a direction there as well.
        let line = !x.grouped && (!y.grouped || y.levels.count == 2)
        hasDirection = line
        let some = Diagnostics.sample(known.count, TargetStudy.neighborRows).map { known[$0] }, a = some.map { x.values[$0] }, b = some.map { y.values[$0] }
        switch (x.grouped, y.grouped) {
        case (false, false):
            let r = CorrelationMap.pearson(x.values, y.values), d = Double(known.count - 2)
            correlation = r; test = "F"
            statistic = r.isNaN ? .nan : (abs(r) < 1 ? r * r / (1 - r * r) * d : .infinity)
            p = Significance.fTail(statistic, 1, d)
            mutual = r.isNaN ? 0 : MutualInformation.numbers(a, b)
        case (false, true):
            let f = Significance.anova(x.values, by: y.values)
            correlation = line ? CorrelationMap.pearson(x.values, y.values) : CorrelationMap.ratio(x.values, by: y.values)
            test = "F"; statistic = f.f; p = f.p
            mutual = f.f.isNaN ? 0 : MutualInformation.mixed(a, groups: b)
        case (true, false):
            let f = Significance.anova(y.values, by: x.values)
            correlation = CorrelationMap.ratio(y.values, by: x.values); test = "F"; statistic = f.f; p = f.p
            mutual = f.f.isNaN ? 0 : MutualInformation.mixed(b, groups: a)
        case (true, true):
            let f = Significance.chi(x.values, y.values)
            correlation = CorrelationMap.cramer(x.values, y.values); test = "Chi²"; statistic = f.x; p = f.p
            mutual = MutualInformation.groups(x.values, y.values)
        }
        if line {
            let i = Diagnostics.sample(known.count, TargetStudy.rankRows).map { known[$0] }
            spearman = CorrelationMap.pearson(CorrelationMap.ranks(i.map { x.values[$0] }), CorrelationMap.ranks(i.map { y.values[$0] }))
        } else { spearman = .nan }
    }
}

/// Two columns side by side, in the form that suits them.
public struct PairStudy: Sendable {
    public struct Box: Sendable, Identifiable { public let id: Int; public let name: String; public let rows: Int; public let low: Double, q1: Double, median: Double, q3: Double, high: Double, mean: Double }
    public struct Share: Sendable, Identifiable { public let id: Int; public let group: String, part: String; public let share: Double; public let rows: Int }
    public enum Picture: Sendable {
        case scatter([CurvePoint], trend: [CurvePoint])
        case boxes([Box], shares: [CurvePoint])     // shares: how common each class is along the number column
        case shares([Share])
    }
    public static let groupLimit = 12, shownRows = 2000
    public let relation: Relation
    public let picture: Picture
    public let slope: Double, intercept: Double         // NaN unless both columns are numbers
    public let hidden: Int                              // groups left out of the picture

    public init(_ xc: Column, _ yc: Column, groupX: Bool = false, groupY: Bool = false) {
        let x = Coded(xc, grouped: groupX || !xc.isNumeric), y = Coded(yc, grouped: groupY || !yc.isNumeric)
        relation = Relation(groupX && xc.isNumeric ? Column(name: xc.name, values: .text(xc.strings)) : xc, y)
        let known = x.values.indices.filter { !x.values[$0].isNaN && !y.values[$0].isNaN }
        var m = Double.nan, b = Double.nan
        switch (x.grouped, y.grouped) {
        case (false, false):
            let mx = Stats.mean(known.map { x.values[$0] }), my = Stats.mean(known.map { y.values[$0] })
            var xx = 0.0, xy = 0.0
            for i in known { let u = x.values[i] - mx; xx += u * u; xy += u * (y.values[i] - my) }
            if xx > 0 { m = xy / xx; b = my - m * mx }
            let some = Diagnostics.sample(known.count, PairStudy.shownRows).map { known[$0] }
            let dots = some.enumerated().map { CurvePoint(id: $0.offset, x: x.values[$0.element], y: y.values[$0.element], band: 0, series: "Rows") }
            let trend = PairStudy.bins(known, x.values, 20).enumerated().map { q, idx in
                CurvePoint(id: q, x: Stats.mean(idx.map { x.values[$0] }), y: Stats.mean(idx.map { y.values[$0] }), band: 0, series: "Average")
            }
            picture = .scatter(dots, trend: trend); hidden = 0
        case (true, true):
            let (cell, ra, rb, _) = Significance.crossTable(x.values, y.values)
            let g = ra.keys.sorted { ra[$0]! != ra[$1]! ? ra[$0]! > ra[$1]! : $0 < $1 }, shown = Array(g.prefix(PairStudy.groupLimit)).sorted()
            let parts = rb.keys.sorted { rb[$0]! != rb[$1]! ? rb[$0]! > rb[$1]! : $0 < $1 }, kept = parts.prefix(parts.count > 8 ? 7 : 8).sorted(), rest = parts.count > 8 ? Array(parts.dropFirst(7)) : []
            var out = [Share]()
            for u in shown {
                for v in kept { let n = cell[Significance.Cell(a: u, b: v)] ?? 0; out.append(Share(id: out.count, group: x.levels[u], part: y.levels[v], share: n / ra[u]!, rows: Int(n))) }
                if !rest.isEmpty { let n = rest.reduce(0) { $0 + (cell[Significance.Cell(a: u, b: $1)] ?? 0) }; out.append(Share(id: out.count, group: x.levels[u], part: "Other", share: n / ra[u]!, rows: Int(n))) }
            }
            picture = .shares(out); hidden = g.count - shown.count
        default:
            let v = x.grouped ? y : x, g = x.grouped ? x : y
            let by = Dictionary(grouping: known) { Int(g.values[$0]) }
            let order = by.keys.sorted { by[$0]!.count != by[$1]!.count ? by[$0]!.count > by[$1]!.count : $0 < $1 }, shown = Array(order.prefix(PairStudy.groupLimit)).sorted()
            let boxes = shown.enumerated().map { q, k -> Box in
                let s = by[k]!.map { v.values[$0] }.sorted(), q1 = Stats.quantile(sorted: s, 0.25), q3 = Stats.quantile(sorted: s, 0.75), reach = 1.5 * (q3 - q1)
                return Box(id: q, name: g.levels[k], rows: s.count, low: s.first { $0 >= q1 - reach } ?? q1, q1: q1, median: Stats.quantile(sorted: s, 0.5), q3: q3, high: s.last { $0 <= q3 + reach } ?? q3, mean: Stats.mean(s))
            }
            var shares = [CurvePoint]()
            if !x.grouped {
                let cuts = PairStudy.bins(known, x.values, 12)
                if cuts.count > 1 { for k in order.prefix(8).sorted() { for idx in cuts {
                    let n = idx.reduce(0) { $0 + (Int(y.values[$1]) == k ? 1 : 0) }
                    shares.append(CurvePoint(id: shares.count, x: Stats.mean(idx.map { x.values[$0] }), y: Double(n) / Double(idx.count), band: 0, series: y.levels[k]))
                } } }
            }
            picture = .boxes(boxes, shares: shares); hidden = order.count - shown.count
        }
        slope = m; intercept = b
    }
    /// Groups of about equal size along `x`. Equal values always share a group.
    static func bins(_ rows: [Int], _ x: [Double], _ count: Int) -> [[Int]] {
        let o = rows.sorted { x[$0] < x[$1] }, size = max(1, min(max(5, o.count / count), max(1, o.count)))
        var out = [[Int]](), i = 0
        while i < o.count {
            var j = min(o.count, i + size)
            while j < o.count && x[o[j]] == x[o[j - 1]] { j += 1 }
            // A small remainder joins the last group.
            if o.count - j < size / 2 { j = o.count }
            out.append(Array(o[i..<j])); i = j
        }
        return out
    }
}

// MARK: - All columns at once

/// The number columns on equal scales, without the column to predict and without ignored ones. Gaps are filled with the mean.
struct NumberBlock: Sendable {
    let names: [String], rows: [Int], Z: Matrix
    init(_ t: Table, without: Set<String>, limit: Int) throws {
        let all = t.columns.filter { $0.isNumeric && !without.contains($0.name) }
        rows = Diagnostics.sample(t.rowCount, limit)
        let idx = rows
        let z = parallelMap(all.count) { j -> [Double] in
            let raw = all[j].numbers, v = idx.map { raw[$0] }, ok = v.filter { !$0.isNaN }, m = Stats.mean(ok)
            let s = (ok.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Double(max(1, idx.count))).squareRoot()
            return s > 1e-10 * abs(m) && s > 0 ? v.map { $0.isNaN ? 0 : ($0 - m) / s } : []
        }
        let use = z.indices.filter { !z[$0].isEmpty }
        guard !use.isEmpty, rows.count > 3 else { throw EidoError("This needs number columns with different values.") }
        names = use.map { all[$0].name }
        Z = Matrix(rows: use.count, cols: rows.count, data: use.flatMap { z[$0] }).transposed
    }
}

/// Every row as a point on a flat map, before any model is trained.
public struct DataMap: Sendable {
    public enum Kind: String, CaseIterable, Sendable { case pca = "Principal Components", tsne = "Neighborhoods" }
    public struct Spot: Sendable { public let row: Int; public let x: Double, y: Double }
    public let spots: [Spot]
    public let names: [String]
    public let explained: [Double]          // share of all spread that each component carries
    public let loadings: [[Double]]         // of the first two components, one value per column
    public init(_ t: Table, _ kind: Kind, without: Set<String>) throws {
        let b = try NumberBlock(t, without: without, limit: 20_000), p = b.names.count
        guard p > 1 else { throw EidoError("A map needs at least two number columns.") }
        names = b.names
        if kind == .tsne {
            let idx = Diagnostics.sample(b.rows.count, 1000), Y = Diagnostics.tsne(b.Z.selectRows(idx), perplexity: 30)
            spots = idx.enumerated().map { Spot(row: b.rows[$0.element], x: Y[$0.offset, 0], y: Y[$0.offset, 1]) }
            explained = []; loadings = []
            return
        }
        var C = b.Z.transposed.times(b.Z)
        for i in C.data.indices { C.data[i] /= Double(b.rows.count) }
        let total = (0..<p).reduce(0) { $0 + C[$1, $1] }, e = LinAlg.topEigen(C, min(10, p))
        var V = e.vectors
        // The sign of a component is arbitrary. The heaviest column points up, so the map does not flip between runs.
        for k in 0..<V.cols { let c = V.column(k); if c[argmax(c.map(abs))] < 0 { for i in 0..<p { V[i, k] = -V[i, k] } } }
        let P = b.Z.times(V.selectCols([0, 1]))
        spots = Diagnostics.sample(b.rows.count, 3000).map { Spot(row: b.rows[$0], x: P[$0, 0], y: P[$0, 1]) }
        explained = e.values.map { max(0, $0) / total }
        loadings = [V.column(0), V.column(1)]
    }
    /// The spots with the color group of their row. Numbers become five groups from low to high.
    public func points(_ c: Column?, grouped: Bool = false) -> [CurvePoint] {
        guard let c else { return spots.enumerated().map { CurvePoint(id: $0.offset, x: $0.element.x, y: $0.element.y, band: 0, series: "Rows") } }
        var group = [(Int, String)]()
        if c.isNumeric && !grouped {
            let raw = c.numbers, v = spots.map { raw[$0.row] }, s = v.filter { !$0.isNaN }.sorted()
            var cuts = [Double]()
            for q in 1..<5 { let k = Stats.quantile(sorted: s, Double(q) / 5); if !k.isNaN && k < s[s.count - 1] && k != cuts.last { cuts.append(k) } }
            func f(_ x: Double) -> String { String(format: "%.4g", x) }
            group = v.map { x in
                if x.isNaN { return (99, "Missing") }
                let q = cuts.reduce(0) { $0 + (x > $1 ? 1 : 0) }
                if cuts.isEmpty { return (0, "All rows") }
                return (q, q == 0 ? "Up to \(f(cuts[0]))" : (q == cuts.count ? "Above \(f(cuts[q - 1]))" : "\(f(cuts[q - 1])) to \(f(cuts[q]))"))
            }
        } else {
            let v = spots.map { c.string($0.row) }, n = v.reduce(into: [String: Int]()) { if let s = $1 { $0[s, default: 0] += 1 } }
            let at = Dictionary(uniqueKeysWithValues: n.keys.sorted { n[$0]! != n[$1]! ? n[$0]! > n[$1]! : $0 < $1 }.enumerated().map { ($1, $0) })
            group = v.map { $0.map { (at[$0]!, $0) } ?? (Int.max, "Missing") }
        }
        return spots.indices.sorted { group[$0].0 != group[$1].0 ? group[$0].0 < group[$1].0 : $0 < $1 }.enumerated().map { CurvePoint(id: $0.offset, x: spots[$0.element].x, y: spots[$0.element].y, band: 0, series: group[$0.element].1) }
    }
}

/// Rows that differ from the rest, most unusual first.
public struct UnusualRows: Sendable {
    public enum Method: String, CaseIterable, Sendable { case forest = "Isolation Forest", local = "Local Outlier Factor" }
    public struct Entry: Sendable, Identifiable { public let row: Int; public let score: Double; public let reason: String; public var id: Int { row } }
    public let entries: [Entry]
    public let looked: Int          // rows that were scored
    public let columns: Int
    public init(_ t: Table, _ method: Method, without: Set<String>, limit: Int = 200) throws {
        let b = try NumberBlock(t, without: without, limit: method == .local ? 3000 : 200_000)
        let s = method == .local ? UnusualRows.local(b.Z) : UnusualRows.forest(b.Z)
        try Stop.check()
        looked = b.rows.count; columns = b.names.count
        entries = s.indices.sorted { s[$0] != s[$1] ? s[$0] > s[$1] : $0 < $1 }.prefix(limit).map { i in
            let z = b.Z.row(i), j = argmax(z.map(abs))
            return Entry(row: b.rows[i], score: s[i], reason: abs(z[j]) < 2 ? "Unusual combination" : "\(b.names[j]) is \(z[j] > 0 ? "high" : "low")")
        }
    }
    /// The found rows with all their values, for the screen and for export.
    public func table(_ t: Table) -> Table {
        var names = Set(t.names)
        func fresh(_ n: String) -> String { var s = n; while names.contains(s) { s += " " }; names.insert(s); return s }
        let head = [Column(name: fresh("Row"), values: .numeric(entries.map { Double($0.row + 1) })), Column(name: fresh("Score"), values: .numeric(entries.map(\.score))), Column(name: fresh("Why"), values: .text(entries.map(\.reason)))]
        return Table(columns: head + t.select(rows: entries.map(\.row)).columns)
    }

    /// Average number of random cuts that isolate a row among `n`.
    private static func depth(_ n: Int) -> Double { n > 2 ? 2 * (log(Double(n - 1)) + 0.5772156649015329) - 2 * Double(n - 1) / Double(n) : (n == 2 ? 1 : 0) }
    /// Isolation forest (Liu et al., 2008): 100 trees on 256 rows each. Scores near 1 are unusual, and ordinary rows are below 0.5.
    static func forest(_ X: Matrix, trees: Int = 100, seed: Int = 42) -> [Double] {
        struct Node { var feature = -1, cut = 0.0, left = 0, right = 0, depth = 0.0 }
        let n = X.rows, p = X.cols, size = min(256, n), deepest = Int(log2(Double(max(2, size))).rounded(.up))
        let forest = parallelMap(trees) { k -> [Node] in
            var rng = SeededRandom(seed &+ k &* 7919), picked = Set<Int>(), rows = [Int]()
            if size == n { rows = Array(0..<n) } else { while rows.count < size { let i = rng.int(n); if picked.insert(i).inserted { rows.append(i) } } }
            var nodes = [Node()], open = [(0, rows, 0)]
            while let (at, idx, d) = open.popLast() {
                var split: (Int, Double)?
                if d < deepest && idx.count > 1 {
                    var order = Array(0..<p)
                    for q in 0..<p {
                        order.swapAt(q, q + rng.int(p - q))
                        let j = order[q]
                        var lo = Double.infinity, hi = -lo
                        for i in idx { lo = min(lo, X[i, j]); hi = max(hi, X[i, j]) }
                        if hi > lo { split = (j, lo + rng.uniform() * (hi - lo)); break }
                    }
                }
                guard let (j, cut) = split else { nodes[at].depth = Double(d) + depth(idx.count); continue }
                nodes[at].feature = j; nodes[at].cut = cut; nodes[at].left = nodes.count; nodes[at].right = nodes.count + 1
                nodes.append(Node()); nodes.append(Node())
                open.append((nodes.count - 2, idx.filter { X[$0, j] <= cut }, d + 1)); open.append((nodes.count - 1, idx.filter { X[$0, j] > cut }, d + 1))
            }
            return nodes
        }
        let block = 2048, scale = Double(trees) * max(depth(size), 1e-12)
        return parallelMap((n + block - 1) / block) { b -> [Double] in
            let rows = (b * block)..<min(n, (b + 1) * block)
            if Stop.requested { return rows.map { _ in 0 } }
            return X.data.withUnsafeBufferPointer { x in rows.map { i in
                var s = 0.0
                for t in forest { t.withUnsafeBufferPointer { t in
                    var k = 0
                    while t[k].feature >= 0 { k = x[i * p + t[k].feature] <= t[k].cut ? t[k].left : t[k].right }
                    s += t[k].depth
                } }
                return pow(2, -s / scale)
            } }
        }.flatMap { $0 }
    }
    /// Local outlier factor (Breunig et al., 2000) with 20 neighbors. Ordinary rows are near 1.
    static func local(_ X: Matrix, neighbors: Int = 20) -> [Double] {
        let n = X.rows, k = min(neighbors, n - 1), D = pairwiseSquared(X, X)
        let near = parallelMap(n) { i -> [(Double, Int)] in
            let d = D.row(i)
            return (0..<n).filter { $0 != i }.sorted { d[$0] != d[$1] ? d[$0] < d[$1] : $0 < $1 }.prefix(k).map { (d[$0].squareRoot(), $0) }
        }
        let density = near.map { q -> Double in
            var s = 0.0
            for (d, j) in q { s += max(d, near[j][k - 1].0) }
            return 1 / (s / Double(k) + 1e-10)
        }
        return (0..<n).map { i -> Double in
            var s = 0.0
            for (_, j) in near[i] { s += density[j] }
            return s / Double(k) / density[i]
        }
    }
}
