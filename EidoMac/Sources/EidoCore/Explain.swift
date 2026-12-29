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
        let rows = parallelMap(X.rows) { i -> [Double] in
            var phi = [Double](repeating: 0, count: X.cols)
            let x = X.row(i)
            for (q, tr) in t.trees.enumerated() where tr.outputs > 1 || t.outputIndex[q] == out {
                walk(tr, 0, x, [], 1, 1, -1, tr.outputs > 1 ? out : 0, t.weights[q] * sign, &phi)
            }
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
    /// Path-dependent TreeSHAP (Lundberg et al., 2020, algorithm 2).
    private static func walk(_ t: Tree, _ n: Int, _ x: [Double], _ parent: [PathItem], _ pz: Double, _ po: Double, _ pd: Int, _ k: Int, _ scale: Double, _ phi: inout [Double]) {
        var m = parent
        m.append(PathItem(d: pd, z: pz, o: po, w: m.isEmpty ? 1 : 0))
        let len = Double(m.count)
        for i in stride(from: m.count - 2, through: 0, by: -1) {
            m[i + 1].w += po * m[i].w * Double(i + 1) / len
            m[i].w = pz * m[i].w * (len - Double(i) - 1) / len
        }
        if t.feature[n] < 0 {
            let v = t.values[n * t.outputs + k] * scale
            for i in 1..<max(1, m.count) { phi[m[i].d] += unwoundSum(m, i) * (m[i].o - m[i].z) * v }
            return
        }
        let f = Int(t.feature[n]), l = Int(t.left[n]), r = Int(t.right[n])
        let (hot, cold) = x[f] <= t.threshold[n] ? (l, r) : (r, l)
        var iz = 1.0, io = 1.0
        if let q = m.indices.dropFirst().first(where: { m[$0].d == f }) { iz = m[q].z; io = m[q].o; unwind(&m, q) }
        let c = t.cover[l] + t.cover[r]
        if c <= 0 { return }
        if t.cover[hot] > 0 || io > 0 { walk(t, hot, x, m, iz * t.cover[hot] / c, io, f, k, scale, &phi) }
        if t.cover[cold] > 0 { walk(t, cold, x, m, iz * t.cover[cold] / c, 0, f, k, scale, &phi) }
    }
    private static func unwind(_ m: inout [PathItem], _ i: Int) {
        let l = m.count - 1, o = m[i].o, z = m[i].z
        var n = m[l].w
        for j in stride(from: l - 1, through: 0, by: -1) {
            if o != 0 {
                let t = m[j].w
                m[j].w = n * Double(l + 1) / (Double(j + 1) * o)
                n = t - m[j].w * z * Double(l - j) / Double(l + 1)
            } else { m[j].w = m[j].w * Double(l + 1) / (z * Double(l - j)) }
        }
        for j in i..<l { m[j].d = m[j + 1].d; m[j].z = m[j + 1].z; m[j].o = m[j + 1].o }
        m.removeLast()
    }
    private static func unwoundSum(_ m: [PathItem], _ i: Int) -> Double {
        let l = m.count - 1, o = m[i].o, z = m[i].z
        var n = m[l].w, s = 0.0
        for j in stride(from: l - 1, through: 0, by: -1) {
            if o != 0 {
                let t = n * Double(l + 1) / (Double(j + 1) * o)
                s += t
                n = m[j].w - t * z * Double(l - j) / Double(l + 1)
            } else if z != 0 { s += m[j].w * Double(l + 1) / (z * Double(l - j)) }
        }
        return s
    }
}
