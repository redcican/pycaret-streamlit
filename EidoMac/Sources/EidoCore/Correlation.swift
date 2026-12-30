import Foundation

public enum CorrelationMethod: String, CaseIterable, Sendable {
    case pearson = "Pearson", spearman = "Spearman", kendall = "Kendall", distance = "Distance", association = "Mixed"
    /// Whether the sign says in which direction two columns move.
    public var signed: Bool { self == .pearson || self == .spearman || self == .kendall }
    /// Slower methods look at this many random rows at most.
    public var rowLimit: Int? {
        switch self {
        case .pearson, .association: return nil
        case .spearman: return 100_000
        case .kendall: return 10_000
        case .distance: return 500
        }
    }
}

/// How strongly every pair of columns is related. Each pair uses the rows where both values are known.
public struct CorrelationMap: Sendable {
    public let method: CorrelationMethod
    public let names: [String]
    public let values: Matrix           // NaN when a pair has no answer, such as a constant column
    public let rows: Int                // rows looked at
    public let leftOut: Int             // usable columns beyond the limit
    public static let columnLimit = 100, levelLimit = 50

    /// `keeping` names a column that stays when the file has too many, such as the one to predict.
    public init(_ t: Table, _ method: CorrelationMethod, keeping: String? = nil) {
        self.method = method
        let idx = method.rowLimit.map { Diagnostics.sample(t.rowCount, $0) } ?? Array(0..<t.rowCount)
        rows = idx.count
        let whole = idx.count == t.rowCount
        // Text with very many different values is an ID or free text, which matches everything by accident.
        let usable = t.columns.filter { c in
            if c.isNumeric { return c.missing < c.count }
            return method == .association && (2...CorrelationMap.levelLimit).contains(Set(c.strings.compactMap { $0 }).count)
        }
        var shown = Array(usable.prefix(CorrelationMap.columnLimit))
        if let k = usable.dropFirst(shown.count).first(where: { $0.name == keeping }) { shown[shown.count - 1] = k }
        let cols = shown.map { whole ? $0 : $0.select(idx) }
        names = cols.map(\.name); leftOut = usable.count - cols.count
        let p = cols.count
        var pairs = [(Int, Int)]()
        for i in 0..<p { for j in 0..<i { pairs.append((i, j)) } }
        let x = cols.map { c -> [Double] in
            if c.isNumeric { return c.numbers }
            let s = c.strings, at = Dictionary(uniqueKeysWithValues: Set(s.compactMap { $0 }).sorted().enumerated().map { ($1, Double($0)) })
            return s.map { $0.map { at[$0]! } ?? .nan }
        }
        let full = x.map { v in !v.contains { $0.isNaN } }
        var ready = x           // columns without gaps are ranked or centered once and not for every pair
        if method == .spearman { ready = parallelMap(p) { full[$0] ? CorrelationMap.ranks(x[$0]) : x[$0] } }
        if method == .distance { ready = parallelMap(p) { full[$0] ? CorrelationMap.centered(x[$0]) : [] } }
        let prepared = ready
        let r = parallelMap(pairs.count) { q -> Double in
            let (i, j) = pairs[q]
            if method == .pearson { return CorrelationMap.pearson(x[i], x[j]) }
            if method == .association {
                switch (cols[i].isNumeric, cols[j].isNumeric) {
                case (true, true): return abs(CorrelationMap.pearson(x[i], x[j]))
                case (true, false): return CorrelationMap.ratio(x[i], by: x[j])
                case (false, true): return CorrelationMap.ratio(x[j], by: x[i])
                case (false, false): return CorrelationMap.cramer(x[i], x[j])
                }
            }
            if full[i] && full[j] {
                switch method {
                case .spearman: return CorrelationMap.pearson(prepared[i], prepared[j])
                case .distance: return CorrelationMap.distance(prepared[i], prepared[j])
                default: return CorrelationMap.kendall(x[i], x[j])
                }
            }
            let both = x[i].indices.filter { !x[i][$0].isNaN && !x[j][$0].isNaN }, a = both.map { x[i][$0] }, b = both.map { x[j][$0] }
            switch method {
            case .spearman: return CorrelationMap.pearson(CorrelationMap.ranks(a), CorrelationMap.ranks(b))
            case .distance: return CorrelationMap.distance(CorrelationMap.centered(a), CorrelationMap.centered(b))
            default: return CorrelationMap.kendall(a, b)
            }
        }
        var m = LinAlg.identity(p)
        for (q, (i, j)) in pairs.enumerated() { m[i, j] = r[q]; m[j, i] = r[q] }
        values = m
    }

    /// Column order that puts related columns next to each other: average linkage on 1 - |r|.
    public func similarOrder() -> [Int] {
        let p = names.count
        var groups = (0..<p).map { [$0] }
        var d = (0..<p).map { i in (0..<p).map { j in 1 - (values[i, j].isNaN ? 0 : abs(values[i, j])) } }
        while groups.count > 1 {
            var best = (0, 1), low = Double.infinity
            for i in groups.indices { for j in 0..<i where d[i][j] < low { low = d[i][j]; best = (j, i) } }
            let (a, b) = best, na = Double(groups[a].count), nb = Double(groups[b].count)
            for k in groups.indices where k != a && k != b { d[a][k] = (na * d[a][k] + nb * d[b][k]) / (na + nb); d[k][a] = d[a][k] }
            groups[a] += groups[b]
            groups.remove(at: b); d.remove(at: b)
            for k in d.indices { d[k].remove(at: b) }
        }
        return groups.first ?? []
    }
    /// The given column first, then the others from the strongest relation to it to the weakest.
    public func order(by name: String) -> [Int]? {
        guard let t = names.firstIndex(of: name) else { return nil }
        func s(_ i: Int) -> Double { i == t ? 2 : (values[t, i].isNaN ? -1 : abs(values[t, i])) }
        return names.indices.sorted { s($0) != s($1) ? s($0) > s($1) : $0 < $1 }
    }

    // MARK: Pairs

    static func pearson(_ a: [Double], _ b: [Double]) -> Double {
        var n = 0.0, ma = 0.0, mb = 0.0
        for i in a.indices where !a[i].isNaN && !b[i].isNaN { n += 1; ma += a[i]; mb += b[i] }
        guard n > 2 else { return .nan }
        ma /= n; mb /= n
        var ab = 0.0, aa = 0.0, bb = 0.0
        for i in a.indices where !a[i].isNaN && !b[i].isNaN { let u = a[i] - ma, v = b[i] - mb; ab += u * v; aa += u * u; bb += v * v }
        // Rounding leaves a trace of spread in a constant column.
        guard aa > 1e-20 * n * ma * ma, bb > 1e-20 * n * mb * mb, aa > 0, bb > 0 else { return .nan }
        return min(1, max(-1, ab / (aa.squareRoot() * bb.squareRoot())))
    }
    /// Ranks from 1, where equal values share their average rank.
    static func ranks(_ v: [Double]) -> [Double] {
        let o = v.indices.sorted { v[$0] < v[$1] }
        var out = [Double](repeating: 0, count: v.count), i = 0
        while i < o.count {
            var j = i
            while j + 1 < o.count && v[o[j + 1]] == v[o[i]] { j += 1 }
            for k in i...j { out[o[k]] = Double(i + j) / 2 + 1 }
            i = j + 1
        }
        return out
    }
    /// Kendall's tau-b by Knight's method, which sorts instead of comparing all pairs.
    static func kendall(_ a: [Double], _ b: [Double]) -> Double {
        let n = a.count
        guard n > 2 else { return .nan }
        let o = a.indices.sorted { a[$0] != a[$1] ? a[$0] < a[$1] : b[$0] < b[$1] }
        func tied(_ same: (Int) -> Bool) -> Double {
            var total = 0.0, run = 1.0
            for i in 1..<n { if same(i) { run += 1 } else { total += run * (run - 1) / 2; run = 1 } }
            return total + run * (run - 1) / 2
        }
        let ta = tied { a[o[$0]] == a[o[$0 - 1]] }, tab = tied { a[o[$0]] == a[o[$0 - 1]] && b[o[$0]] == b[o[$0 - 1]] }
        var v = o.map { b[$0] }, w = v, swaps = 0.0, width = 1
        while width < n {
            var lo = 0
            while lo < n {
                let mid = min(lo + width, n), hi = min(lo + 2 * width, n)
                var i = lo, j = mid, k = lo
                while i < mid || j < hi {
                    if j >= hi || (i < mid && v[i] <= v[j]) { w[k] = v[i]; i += 1 } else { w[k] = v[j]; j += 1; swaps += Double(mid - i) }
                    k += 1
                }
                lo = hi
            }
            swap(&v, &w); width *= 2
        }
        let tb = tied { v[$0] == v[$0 - 1] }, all = Double(n) * Double(n - 1) / 2, under = (all - ta).squareRoot() * (all - tb).squareRoot()
        return under > 0 ? min(1, max(-1, (all - ta - tb + tab - 2 * swaps) / under)) : .nan
    }
    /// Distances between all values with row and column means removed, in the bias-corrected form of Székely and Rizzo.
    static func centered(_ v: [Double]) -> [Double] {
        let n = v.count
        guard n > 3 else { return [] }
        var d = [Double](repeating: 0, count: n * n), row = [Double](repeating: 0, count: n)
        for i in 0..<n { for j in 0..<n { let q = abs(v[i] - v[j]); d[i * n + j] = q; row[i] += q } }
        let all = row.reduce(0, +) / Double((n - 1) * (n - 2)), k = Double(n - 2)
        for i in 0..<n { for j in 0..<n { d[i * n + j] = i == j ? 0 : d[i * n + j] - row[i] / k - row[j] / k + all } }
        return d
    }
    /// Distance correlation, which also sees curved relations. About 0 means independent.
    static func distance(_ a: [Double], _ b: [Double]) -> Double {
        guard !a.isEmpty, a.count == b.count else { return .nan }
        var ab = 0.0, aa = 0.0, bb = 0.0
        for i in a.indices { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i] }
        guard aa > 0, bb > 0 else { return .nan }
        return min(1, max(0, ab / (aa.squareRoot() * bb.squareRoot()))).squareRoot()
    }
    /// Share of a number's spread that lies between categories, as a correlation. Corrected for the number of categories.
    static func ratio(_ v: [Double], by g: [Double]) -> Double {
        var sum = [Double: (n: Double, s: Double)](), n = 0.0, s = 0.0
        for i in v.indices where !v[i].isNaN && !g[i].isNaN { let q = sum[g[i]] ?? (0, 0); sum[g[i]] = (q.n + 1, q.s + v[i]); n += 1; s += v[i] }
        let k = Double(sum.count), mean = s / n
        guard k > 1, n > k else { return .nan }
        var within = 0.0, total = 0.0
        for i in v.indices where !v[i].isNaN && !g[i].isNaN { let q = sum[g[i]]!, e = v[i] - q.s / q.n, t = v[i] - mean; within += e * e; total += t * t }
        guard total > 1e-20 * n * mean * mean, total > 0 else { return .nan }
        return min(1, max(0, 1 - (within / (n - k)) / (total / (n - 1)))).squareRoot()
    }
    /// Cramér's V between two category columns, with Bergsma's bias correction.
    static func cramer(_ a: [Double], _ b: [Double]) -> Double {
        var cell = [Int: Double](), ra = [Int: Double](), rb = [Int: Double](), n = 0.0
        for i in a.indices where !a[i].isNaN && !b[i].isNaN { let u = Int(a[i]), v = Int(b[i]); cell[u * 1000 + v, default: 0] += 1; ra[u, default: 0] += 1; rb[v, default: 0] += 1; n += 1 }
        let r = Double(ra.count), k = Double(rb.count)
        guard r > 1, k > 1, n > 1 else { return .nan }
        var chi = 0.0           // chi² / n, from the filled cells alone
        for (c, o) in cell { chi += o * o / (ra[c / 1000]! * rb[c % 1000]!) }
        let phi = max(0, chi - 1 - (r - 1) * (k - 1) / (n - 1)), rr = r - (r - 1) * (r - 1) / (n - 1), kk = k - (k - 1) * (k - 1) / (n - 1), under = min(rr, kk) - 1
        return under > 0 ? min(1, (phi / under).squareRoot()) : .nan
    }
}
