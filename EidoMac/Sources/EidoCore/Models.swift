import Foundation

public enum Objective: Codable, Sendable, Equatable {
    case regression
    case classification(classes: Int)
    public var outputs: Int { if case .classification(let k) = self { return k }; return 1 }
    public var isClassification: Bool { self != .regression }
}

enum Link: String, Codable, Sendable { case identity, sigmoid, softmax, oneVsRest }

/// Turns raw scores into regression values or class probabilities.
func applyLink(_ m: Matrix, _ link: Link) -> Matrix {
    switch link {
    case .identity: return m
    case .sigmoid:
        var o = Matrix(rows: m.rows, cols: 2)
        for i in 0..<m.rows { let p = sigmoid(m[i, 0]); o[i, 0] = 1 - p; o[i, 1] = p }
        return o
    case .softmax:
        var o = m
        o.data.withUnsafeMutableBufferPointer { p in for i in 0..<m.rows { softmaxInPlace(p.baseAddress! + i * m.cols, m.cols) } }
        return o
    case .oneVsRest:
        var o = m
        for i in 0..<m.rows {
            var s = 0.0
            for k in 0..<m.cols { let p = sigmoid(m[i, k]); o[i, k] = p; s += p }
            for k in 0..<m.cols { o[i, k] = s > 0 ? o[i, k] / s : 1 / Double(m.cols) }
        }
        return o
    }
}

public struct LinearModel: Codable, Sendable {
    var coef: Matrix            // features x outputs
    var intercept: [Double]
    var link: Link
    func raw(_ X: Matrix) -> Matrix {
        var r = X.times(coef)
        for i in 0..<r.rows { for k in 0..<r.cols { r[i, k] += intercept[k] } }
        return r
    }
}

/// RBF machine: score = sum_i dual_i * k(x, x_i) + intercept, then optional Platt scaling.
public struct KernelModel: Codable, Sendable {
    var support: Matrix
    var dual: Matrix
    var intercept: [Double]
    var gamma: Double
    var platt: [[Double]]       // per output [slope, offset]; empty when unused
    var link: Link
    func raw(_ X: Matrix) -> Matrix { inBatches(X, cols: intercept.count, part) }
    private func part(_ X: Matrix) -> Matrix {
        var k = pairwiseSquared(X, support)
        for i in k.data.indices { k.data[i] = exp(-gamma * k.data[i]) }
        var r = k.times(dual)
        for i in 0..<r.rows { for c in 0..<r.cols {
            let v = r[i, c] + intercept[c]
            r[i, c] = platt.isEmpty ? v : platt[c][0] * v + platt[c][1]
        } }
        return r
    }
}

public struct NeighborModel: Codable, Sendable {
    var X: Matrix
    var y: [Double]
    var k: Int
    var distanceWeighted: Bool
    var objective: Objective
    func predict(_ Q: Matrix) -> Matrix {
        let K = objective.outputs, n = X.rows, k = min(self.k, n), p = X.cols, block = 64, chunk = 4096
        guard p > 0, n > 0 else { return Matrix(rows: Q.rows, cols: K) }
        let norms = (0..<n).map { i in (0..<p).reduce(0) { $0 + X[i, $1] * X[i, $1] } }
        // |q - x|² = |q|² + |x|² - 2 q·x. Matrix products give all of these at once, and the few rows that come close are measured exactly.
        let chunks = stride(from: 0, to: n, by: chunk).map { s in (s, X.selectRows(Array(s..<min(n, s + chunk))).transposed) }
        let parts = parallelMap((Q.rows + block - 1) / block) { b -> [Double] in
            if Stop.requested { return [Double](repeating: 0, count: (min(Q.rows, (b + 1) * block) - b * block) * K) }
            let lo = b * block, hi = min(Q.rows, lo + block), B = Q.selectRows(Array(lo..<hi))
            let size = (0..<B.rows).map { i in (0..<p).reduce(0) { $0 + B[i, $1] * B[i, $1] } }
            var near = [[(Double, Int)]](repeating: [], count: B.rows)
            for (start, T) in chunks {
                let G = B.times(T)
                G.data.withUnsafeBufferPointer { gp in X.data.withUnsafeBufferPointer { xp in B.data.withUnsafeBufferPointer { bp in norms.withUnsafeBufferPointer { np in
                    for i in 0..<B.rows {
                        let g = gp.baseAddress! + i * T.cols, q = bp.baseAddress! + i * p, qq = size[i]
                        var bound = near[i].count < k ? Double.infinity : near[i][k - 1].0
                        for c in 0..<T.cols {
                            let r = start + c, total = qq + np[r]
                            if total - 2 * g[c] > bound + 1e-9 * total { continue }     // more than the rounding error too far
                            let d = squaredDistance(q, xp.baseAddress! + r * p, p)
                            if near[i].count == k && d >= bound { continue }
                            var at = near[i].count
                            while at > 0 && near[i][at - 1].0 > d { at -= 1 }
                            near[i].insert((d, r), at: at)
                            if near[i].count > k { near[i].removeLast() }
                            if near[i].count == k { bound = near[i][k - 1].0 }
                        }
                    }
                } } } }
            }
            return near.flatMap { best -> [Double] in
            var out = [Double](repeating: 0, count: K), s = 0.0
            for (d, r) in best {
                let w = distanceWeighted ? 1 / (d.squareRoot() + 1e-9) : 1
                if objective.isClassification { out[Int(y[r])] += w } else { out[0] += w * y[r] }
                s += w
            }
            return out.map { s > 0 ? $0 / s : 0 }
            }
        }
        return Matrix(rows: Q.rows, cols: K, data: Array(parts.joined()))
    }
}

/// Class-conditional Gaussians: diagonal (naive Bayes) or full covariance (QDA).
public struct GaussianModel: Codable, Sendable {
    var prior: [Double]
    var means: Matrix           // classes x features
    var variances: Matrix       // used when precisions is empty
    var precisions: [Matrix]
    var logDet: [Double]
    func raw(_ X: Matrix) -> Matrix {
        let K = prior.count, p = X.cols
        let parts = parallelMap(X.rows) { i -> [Double] in
            (0..<K).map { c in
                var s = log(prior[c]) - 0.5 * logDet[c]
                if precisions.isEmpty {
                    for j in 0..<p { let d = X[i, j] - means[c, j]; s -= 0.5 * d * d / variances[c, j] }
                } else {
                    let d = (0..<p).map { X[i, $0] - means[c, $0] }
                    var q = 0.0
                    for a in 0..<p { var t = 0.0; for b in 0..<p { t += precisions[c][a, b] * d[b] }; q += d[a] * t }
                    s -= 0.5 * q
                }
                return s
            }
        }
        return Matrix(rows: X.rows, cols: K, data: Array(parts.joined()))
    }
}

/// Everything a trained estimator can be. A value type, so models save as plain data.
public indirect enum FittedModel: Codable, Sendable {
    case linear(LinearModel)
    case kernel(KernelModel)
    case neighbors(NeighborModel)
    case gaussian(GaussianModel)
    case trees(TreeEnsemble)
    case network(DenseNetwork, link: LinkBox)
    /// Standardizes inputs (and restores the target scale) around another model.
    case scaled(mean: [Double], scale: [Double], targetMean: Double, targetScale: Double, inner: FittedModel)
    case blend([FittedModel], weights: [Double])
    case stack([FittedModel], meta: FittedModel, passthrough: Bool)

    /// n x 1 predictions for regression, n x classes probabilities for classification.
    public func predict(_ X: Matrix) -> Matrix {
        switch self {
        case .linear(let m): return applyLink(m.raw(X), m.link)
        case .kernel(let m): return applyLink(m.raw(X), m.link)
        case .neighbors(let m): return m.predict(X)
        case .gaussian(let m): return applyLink(m.raw(X), .softmax)
        case .trees(let m): return applyLink(m.raw(X), m.link)
        case .network(let n, let l): return applyLink(n.predict(X), l.link)
        case .scaled(let mean, let scale, let tm, let ts, let inner):
            var r = inner.predict(X.standardized(mean, scale))
            if tm != 0 || ts != 1 { for i in r.data.indices { r.data[i] = r.data[i] * ts + tm } }
            return r
        case .blend(let ms, let w):
            var out = ms[0].predict(X)
            for i in out.data.indices { out.data[i] *= w[0] }
            for k in 1..<max(1, ms.count) where w[k] != 0 {
                let p = ms[k].predict(X)
                for i in out.data.indices { out.data[i] += w[k] * p.data[i] }
            }
            return out
        case .stack(let ms, let meta, let pass):
            return meta.predict(FittedModel.stackFeatures(ms.map { $0.predict(X) }, X, pass))
        }
    }
    static func stackFeatures(_ preds: [Matrix], _ X: Matrix, _ pass: Bool) -> Matrix {
        var m = Matrix(rows: X.rows, cols: 0)
        for p in preds {
            // Binary probabilities are redundant, keep one column.
            m = m.appendingColumns(p.cols == 2 ? p.selectCols([1]) : p)
        }
        return pass ? m.appendingColumns(X) : m
    }
    /// Model-native importance when the model has one.
    public var nativeImportance: [Double]? {
        switch self {
        case .trees(let t): return t.gainImportance
        case .linear(let m):
            let v = (0..<m.coef.rows).map { j in (0..<m.coef.cols).reduce(0) { $0 + abs(m.coef[j, $1]) } }
            let s = v.reduce(0, +)
            return s > 0 ? v.map { $0 / s } : v
        case .scaled(_, _, _, _, let i): return i.nativeImportance
        default: return nil
        }
    }
}
public struct LinkBox: Codable, Sendable { var link: Link }

// MARK: - Neural network

/// Fully connected network with ReLU hidden layers, trained by Adam. Used by the MLP, TVAE and GAN.
public struct DenseNetwork: Codable, Sendable {
    var sizes: [Int]
    var weights: [Matrix]       // in x out
    var biases: [[Double]]
    var leak: Double
    private var step = 0
    private var mw: [[Double]] = [], vw: [[Double]] = [], mb: [[Double]] = [], vb: [[Double]] = []

    init(sizes: [Int], leak: Double = 0, rng: inout SeededRandom) {
        self.sizes = sizes; self.leak = leak
        weights = []; biases = []
        for l in 0..<(sizes.count - 1) {
            let s = (2.0 / Double(sizes[l] + (l == sizes.count - 2 ? sizes[l + 1] : 0))).squareRoot()
            weights.append(Matrix(rows: sizes[l], cols: sizes[l + 1], data: (0..<(sizes[l] * sizes[l + 1])).map { _ in s * rng.normal() }))
            biases.append([Double](repeating: 0, count: sizes[l + 1]))
        }
        mw = weights.map { [Double](repeating: 0, count: $0.data.count) }; vw = mw
        mb = biases.map { [Double](repeating: 0, count: $0.count) }; vb = mb
    }
    func forward(_ X: Matrix) -> [Matrix] {
        var acts = [X]
        for l in weights.indices {
            var z = acts[l].times(weights[l])
            let last = l == weights.count - 1, c = z.cols
            let rows = z.rows, leak = leak
            z.data.withUnsafeMutableBufferPointer { zp in biases[l].withUnsafeBufferPointer { bp in
                for i in 0..<rows {
                    let r = zp.baseAddress! + i * c
                    if last { for j in 0..<c { r[j] += bp[j] } } else { for j in 0..<c { let v = r[j] + bp[j]; r[j] = v > 0 ? v : leak * v } }
                }
            } }
            acts.append(z)
        }
        return acts
    }
    func predict(_ X: Matrix) -> Matrix { forward(X).last! }

    struct Gradients { var w: [Matrix]; var b: [[Double]]; var input: Matrix }
    /// The gradient of the inputs is only worked out when it is asked for.
    func backward(_ acts: [Matrix], _ outputGradient: Matrix, inputs: Bool = true) -> Gradients {
        var d = outputGradient, gw = weights, gb = biases
        for l in stride(from: weights.count - 1, through: 0, by: -1) {
            gw[l] = acts[l].times(d, flipSelf: true)
            var b = [Double](repeating: 0, count: d.cols)
            b.withUnsafeMutableBufferPointer { b in d.data.withUnsafeBufferPointer { v in for i in 0..<d.rows { for j in 0..<d.cols { b[j] += v[i * d.cols + j] } } } }
            gb[l] = b
            if l == 0 && !inputs { break }
            d = d.times(weights[l], flipOther: true)
            if l > 0 { let leak = leak; d.data.withUnsafeMutableBufferPointer { v in acts[l].data.withUnsafeBufferPointer { a in for i in v.indices { v[i] *= a[i] <= 0 ? leak : 1 } } } }
        }
        return Gradients(w: gw, b: gb, input: d)
    }
    mutating func adam(_ g: Gradients, rate: Double, decay: Double = 0, beta1: Double = 0.9, beta2: Double = 0.999) {
        step += 1
        let c1 = 1 - pow(beta1, Double(step)), c2 = 1 - pow(beta2, Double(step))
        func update(_ p: inout [Double], _ g: [Double], _ m: inout [Double], _ v: inout [Double], _ decay: Double) {
            let n = p.count
            p.withUnsafeMutableBufferPointer { p in g.withUnsafeBufferPointer { g in m.withUnsafeMutableBufferPointer { m in v.withUnsafeMutableBufferPointer { v in
                for i in 0..<n {
                    let gi = g[i] + decay * p[i]
                    m[i] = beta1 * m[i] + (1 - beta1) * gi
                    v[i] = beta2 * v[i] + (1 - beta2) * gi * gi
                    p[i] -= rate * (m[i] / c1) / ((v[i] / c2).squareRoot() + 1e-8)
                }
            } } } }
        }
        for l in weights.indices {
            update(&weights[l].data, g.w[l].data, &mw[l], &vw[l], decay)
            update(&biases[l], g.b[l], &mb[l], &vb[l], 0)
        }
    }
    mutating func clip(_ c: Double) {
        for l in weights.indices { for i in weights[l].data.indices { weights[l].data[i] = min(c, max(-c, weights[l].data[i])) } }
    }
    /// Drops optimizer state, which is only needed while training.
    mutating func freeze() { mw = []; vw = []; mb = []; vb = [] }
}
