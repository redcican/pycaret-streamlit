import Foundation

public struct Explanation: Sendable {
    public let features: [String]
    public let base: Double
    public let values: Matrix       // rows x features contributions
    public let inputs: Matrix       // the feature values explained
    public let exact: Bool
    public let unit: String
    /// Mean absolute contribution, strongest first.
    public var ranking: [(feature: Int, importance: Double)] {
        (0..<features.count).map { j in (j, (0..<values.rows).reduce(0) { $0 + abs(values[$1, j]) } / Double(max(1, values.rows))) }.sorted { $0.1 > $1.1 }
    }
}

public enum Explainer {
    /// SHAP values: exact TreeSHAP for tree models, exact for linear regression, antithetic permutation sampling for everything else.
    public static func shap(_ m: TrainedModel, _ rows: Matrix, background: Matrix, output k: Int = 0, permutations: Int = 8, seed: Int = 42) -> Explanation {
        let names = m.prep.featureNames
        if case .trees(let t) = m.model, t.combine == .sum, m.scaler.kind == .none { return trees(t, rows, k, names, m.objective) }
        if !m.objective.isClassification, m.scaler.kind == .none, case .scaled(let mean, let scale, _, let ts, .linear(let l)) = m.model {
            let bg = background.columnMeans
            var v = Matrix(rows: rows.rows, cols: rows.cols)
            for i in 0..<rows.rows { for j in 0..<rows.cols { v[i, j] = l.coef[j, 0] * ts * (rows[i, j] - bg[j]) / scale[j] } }
            _ = mean
            return Explanation(features: names, base: m.output(Matrix(rows: 1, cols: rows.cols, data: bg))[0, 0], values: v, inputs: rows, exact: true, unit: m.target)
        }
        return sampled({ m.output($0).column(m.objective.isClassification ? k : 0) }, rows, background, names, permutations, seed, m.objective.isClassification ? "probability" : m.target)
    }

    static func sampled(_ f: @escaping (Matrix) -> [Double], _ X: Matrix, _ B: Matrix, _ names: [String], _ m: Int, _ seed: Int, _ unit: String) -> Explanation {
        let p = X.cols
        let base = Stats.mean(f(B))
        var V = Matrix(rows: X.rows, cols: p)
        for i in 0..<X.rows {
            var rng = SeededRandom(seed &+ i &* 13)
            var batch = [Double](), orders = [[Int]]()
            batch.reserveCapacity(2 * m * (p + 1) * p)
            for _ in 0..<m {
                let o = Array(0..<p).shuffled(using: &rng), b = B.row(rng.int(B.rows))
                for order in [o, Array(o.reversed())] {
                    var x = b
                    orders.append(order); batch += x
                    for j in order { x[j] = X[i, j]; batch += x }
                }
            }
            let y = f(Matrix(rows: orders.count * (p + 1), cols: p, data: batch))
            for (q, o) in orders.enumerated() { for (s, j) in o.enumerated() { V[i, j] += (y[q * (p + 1) + s + 1] - y[q * (p + 1) + s]) / Double(orders.count) } }
        }
        // Spread the sampling error so that contributions always add up to the prediction.
        let y = f(X)
        for i in 0..<X.rows {
            let r = V.row(i), gap = y[i] - base - r.reduce(0, +), s = r.reduce(0) { $0 + abs($1) }
            if s > 1e-12 { for j in 0..<p { V[i, j] += gap * abs(r[j]) / s } }
        }
        return Explanation(features: names, base: base, values: V, inputs: X, exact: false, unit: unit)
    }

    private struct PathItem { var d: Int; var z: Double; var o: Double; var w: Double }

    static func trees(_ t: TreeEnsemble, _ X: Matrix, _ k: Int, _ names: [String], _ o: Objective) -> Explanation {
        // Binary boosting has a single log-odds output for the second class.
        let single = t.base.count == 1, out = single ? 0 : k, sign = single && o.isClassification && k == 0 ? -1.0 : 1.0
        var base = t.base[out]
        for (i, tr) in t.trees.enumerated() where tr.outputs > 1 || t.outputIndex[i] == out { base += t.weights[i] * expected(tr, 0, tr.outputs > 1 ? out : 0) }
        let deepest = t.trees.map(\.depth).max() ?? 0
        let rows = parallelMap(X.rows) { i -> [Double] in
            var phi = [Double](repeating: 0, count: X.cols)
            let x = X.row(i), room = (deepest + 3) * (deepest + 4)
            withUnsafeTemporaryAllocation(of: PathItem.self, capacity: room) { path in phi.withUnsafeMutableBufferPointer { phi in x.withUnsafeBufferPointer { x in
                for (q, tr) in t.trees.enumerated() where tr.outputs > 1 || t.outputIndex[q] == out {
                    if Stop.requested { return }
                    tr.feature.withUnsafeBufferPointer { f in tr.threshold.withUnsafeBufferPointer { th in tr.left.withUnsafeBufferPointer { l in tr.right.withUnsafeBufferPointer { r in
                        tr.cover.withUnsafeBufferPointer { c in tr.values.withUnsafeBufferPointer { v in
                            Walker(feature: f.baseAddress!, threshold: th.baseAddress!, left: l.baseAddress!, right: r.baseAddress!, cover: c.baseAddress!, values: v.baseAddress!, outputs: tr.outputs,
                                   x: x.baseAddress!, phi: phi.baseAddress!, k: tr.outputs > 1 ? out : 0, scale: t.weights[q] * sign).walk(0, path.baseAddress!, 0, 1, 1, -1)
                        } }
                    } } } }
                }
            } } }
            return phi
        }
        return Explanation(features: names, base: base * sign, values: Matrix(rows: X.rows, cols: X.cols, data: Array(rows.joined())), inputs: X, exact: true,
                           unit: !o.isClassification ? "target units" : (t.link == .identity ? "probability" : "log-odds"))
    }
    static func expected(_ t: Tree, _ n: Int, _ k: Int) -> Double {
        if t.feature[n] < 0 { return t.values[n * t.outputs + k] }
        let l = Int(t.left[n]), r = Int(t.right[n]), c = t.cover[l] + t.cover[r]
        return c > 0 ? (t.cover[l] * expected(t, l, k) + t.cover[r] * expected(t, r, k)) / c : 0
    }
    /// Path-dependent TreeSHAP (Lundberg et al., 2020, algorithm 2). Features the row does not follow all get the same share
    /// at a leaf, which is worked out once (Yang, 2021). Every level keeps its copy of the path in one piece of memory.
    private struct Walker {
        let feature: UnsafePointer<Int32>, threshold: UnsafePointer<Double>, left: UnsafePointer<Int32>, right: UnsafePointer<Int32>
        let cover: UnsafePointer<Double>, values: UnsafePointer<Double>, outputs: Int
        let x: UnsafePointer<Double>, phi: UnsafeMutablePointer<Double>, k: Int, scale: Double

        func walk(_ n: Int, _ m: UnsafeMutablePointer<PathItem>, _ parents: Int, _ pz: Double, _ po: Double, _ pd: Int) {
            (m + parents).initialize(to: PathItem(d: pd, z: pz, o: po, w: parents == 0 ? 1 : 0))
            var count = parents + 1
            let len = Double(count)
            for i in stride(from: count - 2, through: 0, by: -1) {
                m[i + 1].w += po * m[i].w * Double(i + 1) / len
                m[i].w = pz * m[i].w * (len - Double(i) - 1) / len
            }
            if feature[n] < 0 {
                let v = values[n * outputs + k] * scale, l = count - 1
                if v == 0 || l == 0 { return }
                var cold = 0.0
                for j in 0..<l { cold += m[j].w / Double(l - j) }
                cold *= -Double(l + 1) * v
                for i in 1...l {
                    let o = m[i].o, z = m[i].z
                    if o == 0 { if z != 0 { phi[m[i].d] += cold }; continue }
                    var rest = m[l].w, s = 0.0
                    for j in stride(from: l - 1, through: 0, by: -1) {
                        let t = rest / (Double(j + 1) * o)
                        s += t
                        rest = m[j].w - t * z * Double(l - j)
                    }
                    phi[m[i].d] += s * Double(l + 1) * (o - z) * v
                }
                return
            }
            let f = Int(feature[n]), l = Int(left[n]), r = Int(right[n])
            let (hot, cold) = x[f] <= threshold[n] ? (l, r) : (r, l)
            var iz = 1.0, io = 1.0, q = 1
            while q < count && m[q].d != f { q += 1 }
            if q < count { iz = m[q].z; io = m[q].o; Explainer.unwind(m, count, q); count -= 1 }
            let c = cover[l] + cover[r]
            if c <= 0 { return }
            let next = m + count + 1
            if cover[hot] > 0 || io > 0 { next.initialize(from: m, count: count); walk(hot, next, count, iz * cover[hot] / c, io, f) }
            if cover[cold] > 0 { next.initialize(from: m, count: count); walk(cold, next, count, iz * cover[cold] / c, 0, f) }
        }
    }
    private static func unwind(_ m: UnsafeMutablePointer<PathItem>, _ count: Int, _ i: Int) {
        let l = count - 1, o = m[i].o, z = m[i].z
        var n = m[l].w
        for j in stride(from: l - 1, through: 0, by: -1) {
            if o != 0 {
                let t = m[j].w
                m[j].w = n * Double(l + 1) / (Double(j + 1) * o)
                n = t - m[j].w * z * Double(l - j) / Double(l + 1)
            } else { m[j].w = m[j].w * Double(l + 1) / (z * Double(l - j)) }
        }
        for j in i..<l { m[j].d = m[j + 1].d; m[j].z = m[j + 1].z; m[j].o = m[j + 1].o }
    }
    /// How many rows an explanation covers. Every row visits every leaf, so large forests get fewer.
    public static func rowLimit(_ m: TrainedModel) -> Int {
        guard case .trees(let t) = m.model, t.combine == .sum else { return 200 }
        let leaves = t.trees.reduce(0) { $0 + $1.feature.count / 2 + 1 }
        return max(40, min(200, 60_000_000 / max(1, leaves)))
    }
}
