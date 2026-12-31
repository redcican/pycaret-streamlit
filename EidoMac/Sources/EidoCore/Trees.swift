import Foundation

/// Features quantized to at most 255 bins. Shared by every tree learner.
final class BinnedMatrix: @unchecked Sendable {
    let n: Int, p: Int
    let bins: UnsafeMutablePointer<UInt8>       // column-major
    deinit { bins.deallocate() }
    let edges: [[Double]]      // bin b holds x <= edges[b]
    let low: [[Double]], high: [[Double]]   // smallest and largest value in each bin
    let offsets: [Int]
    let totalBins: Int

    init(_ X: Matrix, maxBins: Int = 255) {
        n = X.rows; p = X.cols
        let columns = parallelMap(X.cols) { j -> ([Double], [UInt8], [Double], [Double]) in
            let col = X.column(j)
            let sorted = col.sorted()
            var uniq = [Double]()
            for v in sorted where uniq.last != v { uniq.append(v) }
            var e = [Double]()
            if uniq.count <= maxBins {
                for i in 0..<max(0, uniq.count - 1) { e.append(uniq[i] + (uniq[i + 1] - uniq[i]) / 2) }
            } else {
                for b in 1..<maxBins {
                    let k = b * sorted.count / maxBins
                    let v = sorted[k - 1] + (sorted[k] - sorted[k - 1]) / 2
                    if e.last.map({ v > $0 }) ?? true { e.append(v) }
                }
            }
            let codes = col.map { v -> UInt8 in
                var lo = 0, hi = e.count
                while lo < hi { let m = (lo + hi) / 2; if v <= e[m] { hi = m } else { lo = m + 1 } }
                return UInt8(lo)
            }
            var lo = [Double](repeating: .infinity, count: e.count + 1), hi = [Double](repeating: -.infinity, count: e.count + 1)
            for (v, c) in zip(col, codes) { lo[Int(c)] = min(lo[Int(c)], v); hi[Int(c)] = max(hi[Int(c)], v) }
            return (e, codes, lo, hi)
        }
        edges = columns.map { $0.0 }; low = columns.map { $0.2 }; high = columns.map { $0.3 }
        let out = UnsafeMutablePointer<UInt8>.allocate(capacity: max(1, X.rows * X.cols))
        for (j, c) in columns.enumerated() { c.1.withUnsafeBufferPointer { b in if !b.isEmpty { (out + j * X.rows).initialize(from: b.baseAddress!, count: b.count) } } }
        bins = out
        var off = [Int](), t = 0
        for e in edges { off.append(t); t += e.count + 1 }
        offsets = off; totalBins = t
    }
}

public struct Tree: Codable, Sendable {
    var feature: [Int32] = []       // -1 marks a leaf
    var threshold: [Double] = []
    var left: [Int32] = []
    var right: [Int32] = []
    var cover: [Double] = []
    var gain: [Double] = []
    var values: [Double] = []       // nodes * outputs
    var outputs = 1

    mutating func addNode(value: [Double], cover c: Double) -> Int {
        feature.append(-1); threshold.append(0); left.append(-1); right.append(-1)
        cover.append(c); gain.append(0); values.append(contentsOf: value)
        return feature.count - 1
    }
    @inline(__always) func leaf(_ x: UnsafePointer<Double>) -> Int {
        var k = 0
        while feature[k] >= 0 { k = Int(x[Int(feature[k])] <= threshold[k] ? left[k] : right[k]) }
        return k
    }
    var depth: Int {
        func d(_ k: Int) -> Int { feature[k] < 0 ? 0 : 1 + max(d(Int(left[k])), d(Int(right[k]))) }
        return feature.isEmpty ? 0 : d(0)
    }
}

struct GrowOptions {
    var maxDepth = 6
    var maxLeaves = Int.max
    var minSamplesLeaf = 1
    var minSamplesSplit = 2
    var minChildWeight = 0.0
    var lambda = 0.0
    var minGain = 1e-12
    var featureFraction = 1.0       // sampled anew at every node
    var randomThresholds = false    // extremely randomized trees
    var oblivious = false           // one split per level, CatBoost style
}

/// Any additive or median-combined set of trees.
public struct TreeEnsemble: Codable, Sendable {
    enum Combine: String, Codable, Sendable { case sum, weightedMedian }
    var trees: [Tree]
    var weights: [Double]
    var outputIndex: [Int]      // output a single-output tree adds to
    var base: [Double]
    var link: Link
    var combine: Combine = .sum
    var features: Int

    /// All nodes in one piece of memory. Reading them from the separate arrays of every tree took several times as long.
    private struct Node { var threshold: Double; var feature: Int32; var left: Int32; var right: Int32 }

    func raw(_ X: Matrix) -> Matrix {
        let K = base.count, n = X.rows, count = trees.count
        var out = Matrix(rows: n, cols: K)
        if n == 0 { return out }
        var nodes = [Node](), values = [Double](), roots = [(node: Int, value: Int)]()
        nodes.reserveCapacity(trees.reduce(0) { $0 + $1.feature.count }); values.reserveCapacity(trees.reduce(0) { $0 + $1.values.count })
        for t in trees {
            roots.append((nodes.count, values.count))
            for k in t.feature.indices { nodes.append(Node(threshold: t.threshold[k], feature: t.feature[k], left: t.left[k], right: t.right[k])) }
            values.append(contentsOf: t.values)
        }
        let chunk = 256, chunks = (n + chunk - 1) / chunk
        let parts = parallelMap(chunks) { c -> [Double] in
            let lo = c * chunk, m = min(n, lo + chunk) - lo
            var o = [Double](repeating: 0, count: m * K), votes = [(Double, Double)](repeating: (0, 0), count: combine == .weightedMedian ? m * count : 0)
            X.data.withUnsafeBufferPointer { xp in nodes.withUnsafeBufferPointer { np in values.withUnsafeBufferPointer { vp in
                let x0 = xp.baseAddress! + lo * X.cols
                for i in 0..<m { for k in 0..<K { o[i * K + k] = base[k] } }
                // Tree by tree, so that the nodes of one tree stay close at hand.
                for t in 0..<count {
                    let tree = np.baseAddress! + roots[t].node, v = vp.baseAddress! + roots[t].value, w = weights[t], single = trees[t].outputs == 1, at = outputIndex[t]
                    for i in 0..<m {
                        let x = x0 + i * X.cols
                        var k = 0
                        while tree[k].feature >= 0 { k = Int(x[Int(tree[k].feature)] <= tree[k].threshold ? tree[k].left : tree[k].right) }
                        if combine == .weightedMedian { votes[i * count + t] = (v[k], w) }
                        else if single { o[i * K + at] += w * v[k] }
                        else { for q in 0..<K { o[i * K + q] += w * v[k * K + q] } }
                    }
                }
            } } }
            if combine == .weightedMedian {
                for i in 0..<m {
                    let v = votes[(i * count)..<((i + 1) * count)].sorted { $0.0 < $1.0 }, half = v.reduce(0) { $0 + $1.1 } / 2
                    var acc = 0.0, r = v.last?.0 ?? 0
                    for e in v { acc += e.1; if acc >= half { r = e.0; break } }
                    o[i * K] = r
                }
            }
            return o
        }
        out.data = Array(parts.joined())
        return out
    }

    /// Total split gain per feature, normalized to sum to one.
    var gainImportance: [Double] {
        var imp = [Double](repeating: 0, count: features)
        for t in trees { for k in t.feature.indices where t.feature[k] >= 0 { imp[Int(t.feature[k])] += t.gain[k] } }
        let s = imp.reduce(0, +)
        return s > 0 ? imp.map { $0 / s } : imp
    }
}

enum TreeLearners {
    /// Decision tree, random forest and extra trees.
    static func forest(_ X: Matrix, _ y: [Double], _ task: Objective, w: [Double]?, count: Int, bootstrap: Bool,
                       options: GrowOptions, seed: Int) -> TreeEnsemble {
        let binned = BinnedMatrix(X)
        let stats = RowStats.of(y, task, w), K = max(1, stats.classes)
        let trees = parallelMap(count) { k -> Tree in
            if Stop.requested { return Tree() }
            var rng = SeededRandom(seed &+ k &* 7919)
            let rows = bootstrap ? (0..<X.rows).map { _ in Int32(rng.int(X.rows)) }.sorted() : (0..<X.rows).map { Int32($0) }
            return TreeGrower(binned: binned, options: options, classes: stats.classes).grow(rows: rows, stats: stats, seed: seed &+ k &* 104729)
        }
        return TreeEnsemble(trees: trees, weights: [Double](repeating: 1 / Double(count), count: count),
                            outputIndex: [Int](repeating: 0, count: count), base: [Double](repeating: 0, count: K),
                            link: .identity, features: X.cols)
    }

    static func boost(_ X: Matrix, _ y: [Double], _ task: Objective, w: [Double]?, rounds: Int, rate: Double, subsample: Double,
                      options: GrowOptions, seed: Int) -> TreeEnsemble {
        let binned = BinnedMatrix(X), n = X.rows
        let sw = w ?? [Double](repeating: 1, count: n), total = sw.reduce(0, +)
        var K = 1, link = Link.identity, base: [Double]
        switch task {
        case .regression: base = [(0..<n).reduce(0) { $0 + y[$1] * sw[$1] } / total]
        case .classification(let c):
            var prior = [Double](repeating: 1e-6, count: c)
            for i in 0..<n { prior[Int(y[i])] += sw[i] / total }
            if c == 2 { link = .sigmoid; base = [log(prior[1] / prior[0])] } else { K = c; link = .softmax; base = prior.map { log($0) } }
        }
        // Scores and probabilities are stored class by class, so every class can update its own part at the same time.
        let F = UnsafeMutablePointer<Double>.allocate(capacity: n * K), P = UnsafeMutablePointer<Double>.allocate(capacity: link == .softmax ? n * K : 0)
        defer { F.deallocate(); P.deallocate() }
        for k in 0..<K { (F + k * n).initialize(repeating: base[k], count: n) }
        if link == .softmax { P.initialize(repeating: 0, count: n * K) }
        var trees = [Tree](), index = [Int]()
        let growers = (0..<K).map { _ in TreeGrower(binned: binned, options: options) }      // kept, with their memory, from tree to tree
        var rng = SeededRandom(seed)
        let block = 8192, everyRow = (0..<n).map { Int32($0) }, spread = link
        for round in 0..<rounds {
            if Stop.requested { break }
            if spread == .softmax {
                DispatchQueue.concurrentPerform(iterations: (n + block - 1) / block) { b in
                    withUnsafeTemporaryAllocation(of: Double.self, capacity: K) { row in
                        let row = row.baseAddress!
                        for i in (b * block)..<min(n, (b + 1) * block) {
                            for k in 0..<K { (row + k).initialize(to: F[k * n + i]) }
                            softmaxInPlace(row, K)
                            for k in 0..<K { P[k * n + i] = row[k] }
                        }
                    }
                }
            }
            let rows: [Int32] = subsample < 1 ? everyRow.filter { _ in rng.uniform() < subsample } : everyRow
            let used = rows.count > 1 ? rows : everyRow
            let fresh = parallelMap(K) { k -> Tree in
                let f = F + k * n, q = P + (spread == .softmax ? k * n : 0)
                let gh = UnsafeMutablePointer<Double>.allocate(capacity: 2 * n), g = gh, h = gh + n
                defer { gh.deallocate() }
                y.withUnsafeBufferPointer { y in sw.withUnsafeBufferPointer { sw in
                    func fill(_ b: Int) {
                        let part = (b * block)..<min(n, (b + 1) * block)
                        switch spread {
                        case .sigmoid: for i in part { let p = sigmoid(f[i]); g[i] = sw[i] * (y[i] - p); h[i] = sw[i] * max(p * (1 - p), 1e-9) }
                        case .softmax: for i in part { let p = q[i]; g[i] = sw[i] * ((Int(y[i]) == k ? 1 : 0) - p); h[i] = sw[i] * max(p * (1 - p), 1e-9) }
                        default: for i in part { g[i] = sw[i] * (y[i] - f[i]); h[i] = sw[i] }
                        }
                    }
                    let blocks = (n + block - 1) / block
                    if K == 1 && blocks > 2 { DispatchQueue.concurrentPerform(iterations: blocks, execute: fill) } else { for b in 0..<blocks { fill(b) } }
                } }
                let grower = growers[k]
                let tree = grower.grow(rows: used, stats: RowStats(target: g, weight: h, count: n), seed: seed &+ round &* 7919 &+ k)
                tree.values.withUnsafeBufferPointer { v in
                    if used.count == n { grower.eachLeaf { leaf, rows in let step = rate * v[leaf]; for r in rows { f[Int(r)] += step } } }
                    else { X.data.withUnsafeBufferPointer { xp in for i in 0..<n { f[i] += rate * v[tree.leaf(xp.baseAddress! + i * X.cols)] } } }
                }
                return tree
            }
            for (k, t) in fresh.enumerated() { trees.append(t); index.append(k) }
        }
        return TreeEnsemble(trees: trees, weights: [Double](repeating: rate, count: trees.count), outputIndex: index,
                            base: base, link: link, features: X.cols)
    }

    /// SAMME for classification, AdaBoost.R2 for regression.
    static func adaBoost(_ X: Matrix, _ y: [Double], _ task: Objective, rounds: Int, rate: Double, depth: Int, seed: Int) -> TreeEnsemble {
        let binned = BinnedMatrix(X), n = X.rows
        var w = [Double](repeating: 1 / Double(n), count: n)
        var trees = [Tree](), weights = [Double]()
        var opt = GrowOptions(); opt.maxDepth = depth
        let all = (0..<n).map { Int32($0) }, grower = TreeGrower(binned: binned, options: opt, classes: task.isClassification ? task.outputs : 0)
        for r in 0..<rounds {
            if r > 0 && Stop.requested { break }
            var tree = grower.grow(rows: all, stats: RowStats.of(y, task, w), seed: seed &+ r), leaf = [Int](repeating: 0, count: n)
            grower.eachLeaf { k, rows in for i in rows { leaf[Int(i)] = k } }
            if case .classification(let K) = task {
                // Leaves vote for one class.
                for k in tree.feature.indices {
                    let c = argmax(Array(tree.values[(k * K)..<((k + 1) * K)]))
                    for q in 0..<K { tree.values[k * K + q] = q == c ? 1 : 0 }
                }
                let wrong = (0..<n).map { tree.values[leaf[$0] * K + Int(y[$0])] < 0.5 }
                let err = (0..<n).reduce(0) { $0 + (wrong[$1] ? w[$1] : 0) }
                if err <= 1e-12 { trees.append(tree); weights.append(10); break }
                let a = rate * (log((1 - err) / err) + log(Double(K - 1)))
                if a <= 0 { if trees.isEmpty { trees.append(tree); weights.append(1) }; break }
                for i in 0..<n where wrong[i] { w[i] *= exp(a) }
                trees.append(tree); weights.append(a)
            } else {
                let e = (0..<n).map { abs(tree.values[leaf[$0]] - y[$0]) }, m = e.max() ?? 0
                if m <= 0 { trees.append(tree); weights.append(10); break }
                let err = (0..<n).reduce(0) { $0 + w[$1] * e[$1] / m }
                if err >= 0.5 { if trees.isEmpty { trees.append(tree); weights.append(1) }; break }
                let b = max(err, 1e-9) / (1 - err)
                for i in 0..<n { w[i] *= pow(b, (1 - e[i] / m) * rate) }
                trees.append(tree); weights.append(rate * log(1 / b))
            }
            let s = w.reduce(0, +)
            for i in 0..<n { w[i] /= s }
        }
        var out = TreeEnsemble(trees: trees, weights: weights, outputIndex: [Int](repeating: 0, count: trees.count),
                               base: [0], link: .identity, features: X.cols)
        if case .classification(let K) = task {
            out.base = [Double](repeating: 0, count: K)
            out.link = .softmax
            let s = weights.reduce(0, +)
            out.weights = weights.map { $0 / s * Double(K) }
        } else { out.combine = .weightedMedian }
        return out
    }
}
