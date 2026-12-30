import Foundation

/// Features quantized to at most 255 bins. Shared by every tree learner.
final class BinnedMatrix: @unchecked Sendable {
    let n: Int, p: Int
    let bins: [UInt8]          // column-major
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
        bins = Array(columns.map { $0.1 }.joined())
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

/// Histogram tree grower. Maximizes sum_k G_k^2 / (H + lambda), which is Gini on one-hot targets,
/// variance on numeric targets, and the Newton gain on boosting gradients.
struct TreeGrower {
    let binned: BinnedMatrix
    let target: [Double]    // n * outputs, already weighted
    let hessian: [Double]
    let outputs: Int
    let options: GrowOptions
    var rng: SeededRandom

    private struct Split { var gain = -Double.infinity; var feature = -1; var bin = 0; var next = 0 }   // next: first bin in use right of the split
    private struct Candidate { var node: Int; var start: Int; var end: Int; var depth: Int; var hist: [Double]?; var split: Split }

    init(binned: BinnedMatrix, target: [Double], hessian: [Double], outputs: Int, options: GrowOptions, seed: Int) {
        self.binned = binned; self.target = target; self.hessian = hessian
        self.outputs = outputs; self.options = options; rng = SeededRandom(seed)
    }

    private func score(_ g: UnsafePointer<Double>, _ h: Double) -> Double {
        var s = 0.0
        for k in 0..<outputs { s += g[k] * g[k] }
        return s / (h + options.lambda + 1e-12)
    }
    private func totals(_ rows: ArraySlice<Int32>) -> [Double] {
        var t = [Double](repeating: 0, count: outputs + 2)
        for r in rows {
            for k in 0..<outputs { t[k] += target[Int(r) * outputs + k] }
            t[outputs] += hessian[Int(r)]; t[outputs + 1] += 1
        }
        return t
    }
    private func leafValue(_ t: [Double]) -> [Double] { (0..<outputs).map { t[$0] / (t[outputs] + options.lambda + 1e-12) } }

    private func accumulate(_ j: Int, _ rows: UnsafeBufferPointer<Int32>, into h: UnsafeMutablePointer<Double>) {
        let s = outputs + 2, K = outputs
        binned.bins.withUnsafeBufferPointer { bp in target.withUnsafeBufferPointer { tp in hessian.withUnsafeBufferPointer { hp in
            let col = bp.baseAddress! + j * binned.n, t = tp.baseAddress!, w = hp.baseAddress!
            if K == 1 {
                for r32 in rows { let r = Int(r32), q = h + Int(col[r]) * 3; q[0] += t[r]; q[1] += w[r]; q[2] += 1 }
            } else {
                for r32 in rows {
                    let r = Int(r32), q = h + Int(col[r]) * s
                    for k in 0..<K { q[k] += t[r * K + k] }
                    q[K] += w[r]; q[K + 1] += 1
                }
            }
        } } }
    }

    private func histogram(_ rows: ArraySlice<Int32>) -> [Double] {
        let s = outputs + 2
        var h = [Double](repeating: 0, count: binned.totalBins * s)
        if outputs == 1 { fill(&h, rows); return h }
        h.withUnsafeMutableBufferPointer { hp in
            let base = hp.baseAddress!
            rows.withUnsafeBufferPointer { rp in
                if rows.count * binned.p > 400_000 {
                    DispatchQueue.concurrentPerform(iterations: binned.p) { j in accumulate(j, rp, into: base + binned.offsets[j] * s) }
                } else {
                    for j in 0..<binned.p { accumulate(j, rp, into: base + binned.offsets[j] * s) }
                }
            }
        }
        return h
    }

    /// One output: gradients are lined up in row order once, so every column reads them in sequence.
    private func fill(_ h: inout [Double], _ rows: ArraySlice<Int32>) {
        let n = rows.count, N = binned.n
        withUnsafeTemporaryAllocation(of: Double.self, capacity: 2 * n + 1) { gh in
            let gh = gh.baseAddress!
            h.withUnsafeMutableBufferPointer { hp in rows.withUnsafeBufferPointer { rp in binned.bins.withUnsafeBufferPointer { bp in
                target.withUnsafeBufferPointer { tp in hessian.withUnsafeBufferPointer { wp in
                    for i in 0..<n { let r = Int(rp[i]); (gh + 2 * i).initialize(to: tp[r]); (gh + 2 * i + 1).initialize(to: wp[r]) }
                } }
                let base = hp.baseAddress!, idx = rp.baseAddress!, bins = bp.baseAddress!
                func column(_ j: Int) {
                    let col = bins + j * N, out = base + binned.offsets[j] * 3
                    for i in 0..<n {
                        let q = out + Int(col[Int(idx[i])]) * 3
                        q[0] += gh[2 * i]; q[1] += gh[2 * i + 1]; q[2] += 1
                    }
                }
                if n == 0 { return }
                if n * binned.p > 400_000 { DispatchQueue.concurrentPerform(iterations: binned.p, execute: column) } else { for j in 0..<binned.p { column(j) } }
            } } }
        }
    }

    private mutating func scan(_ j: Int, _ h: UnsafePointer<Double>, _ total: [Double], _ parent: Double, _ best: inout Split) {
        let K = outputs, s = K + 2, nb = binned.edges[j].count
        if nb == 0 { return }
        var only = -1
        if options.randomThresholds {
            var lo = 0, hi = nb
            while lo < nb && h[lo * s + K + 1] == 0 { lo += 1 }
            while hi > lo && h[hi * s + K + 1] == 0 { hi -= 1 }
            if hi <= lo { return }
            only = lo + rng.int(hi - lo)
        }
        var l = [Double](repeating: 0, count: K), r = l
        var hl = 0.0, cl = 0.0, open = false     // open: the best split is here and its right neighbor is not known yet
        defer { if open { best.next = nb } }
        let minLeaf = Double(options.minSamplesLeaf)
        for b in 0..<nb {
            let q = h + b * s
            if q[K + 1] == 0 && only != b { continue }
            if open { best.next = b; open = false }
            for k in 0..<K { l[k] += q[k] }
            hl += q[K]; cl += q[K + 1]
            if only >= 0 && b != only { if b > only { break }; continue }
            let cr = total[K + 1] - cl, hr = total[K] - hl
            if cl < minLeaf || hl < options.minChildWeight { continue }
            if cr < minLeaf || hr < options.minChildWeight { break }
            for k in 0..<K { r[k] = total[k] - l[k] }
            let g = score(l, hl) + score(r, hr) - parent
            if g > best.gain { best = Split(gain: g, feature: j, bin: b, next: b + 1); open = only < 0 }
        }
    }

    /// Halfway between the neighboring values present in the node, as in CART. A bin edge would hug one side when bins between them are empty.
    private func threshold(_ s: Split) -> Double {
        let edge = binned.edges[s.feature][s.bin]
        if options.randomThresholds { return edge }
        let a = binned.high[s.feature][s.bin], b = binned.low[s.feature][s.next]
        return a < b && b.isFinite && a.isFinite ? max(edge, a + (b - a) / 2) : edge
    }

    /// Below this many rows most bins of a node are empty, and visiting only the bins in use is much faster.
    private var sparseBelow: Int { binned.totalBins / max(1, 2 * binned.p) }

    /// The same search as `accumulate` and `scan`, over the bins in use. `h` must be all zeros and is left that way.
    private mutating func scanSparse(_ j: Int, _ rows: UnsafeBufferPointer<Int32>, _ h: UnsafeMutablePointer<Double>, _ used: UnsafeMutablePointer<Int>,
                                     _ l: UnsafeMutablePointer<Double>, _ total: [Double], _ parent: Double, _ best: inout Split) {
        let K = outputs, s = K + 2
        accumulate(j, rows, into: h)
        var m = 0
        binned.bins.withUnsafeBufferPointer { bp in
            let col = bp.baseAddress! + j * binned.n
            for r in rows {
                let b = Int(col[Int(r)]), q = h + b * s
                if q[K + 1] < 0 { continue }            // a negative count marks a bin already listed
                q[K + 1] = -q[K + 1]
                var i = m
                while i > 0 && used[i - 1] > b { used[i] = used[i - 1]; i -= 1 }
                used[i] = b; m += 1
            }
        }
        let minLeaf = Double(options.minSamplesLeaf)
        if m > 1 {
            let only = options.randomThresholds ? used[0] + rng.int(used[m - 1] - used[0]) : -1
            for k in 0..<K { l[k] = 0 }
            var hl = 0.0, cl = 0.0
            for i in 0..<(m - 1) {
                let b = used[i], q = h + b * s
                for k in 0..<K { l[k] += q[k] }
                hl += q[K]; cl -= q[K + 1]
                if only >= 0 && used[i + 1] <= only { continue }        // the cut lies further right
                let cr = total[K + 1] - cl, hr = total[K] - hl
                if cl < minLeaf || hl < options.minChildWeight { if only >= 0 { break }; continue }
                if cr < minLeaf || hr < options.minChildWeight { break }
                var a = 0.0, c = 0.0
                for k in 0..<K { let r = total[k] - l[k]; a += l[k] * l[k]; c += r * r }
                let g = a / (hl + options.lambda + 1e-12) + c / (hr + options.lambda + 1e-12) - parent
                if g > best.gain { best = Split(gain: g, feature: j, bin: only >= 0 ? only : b, next: only >= 0 ? only + 1 : used[i + 1]) }
                if only >= 0 { break }
            }
        }
        for i in 0..<m { let q = h + used[i] * s; for k in 0..<s { q[k] = 0 } }
    }

    private mutating func bestSplit(_ rows: ArraySlice<Int32>, _ total: [Double], _ hist: [Double]?) -> Split {
        var best = Split()
        let parent = score(total, total[outputs]), s = outputs + 2
        let sparse = rows.count < sparseBelow
        if sparse && hist == nil && options.featureFraction >= 1 && !options.randomThresholds {
            withUnsafeTemporaryAllocation(of: Double.self, capacity: 257 * s) { t in withUnsafeTemporaryAllocation(of: Int.self, capacity: 256) { u in
                t.initialize(repeating: 0)
                rows.withUnsafeBufferPointer { rp in for j in 0..<binned.p where !binned.edges[j].isEmpty { scanSparse(j, rp, t.baseAddress!, u.baseAddress!, t.baseAddress! + 256 * s, total, parent, &best) } }
            } }
            return best
        }
        if let hist {
            hist.withUnsafeBufferPointer { hp in
                for j in 0..<binned.p { scan(j, hp.baseAddress! + binned.offsets[j] * s, total, parent, &best) }
            }
            return best
        }
        let want = max(1, Int((Double(binned.p) * options.featureFraction).rounded()))
        var order = Array(0..<binned.p), tried = 0
        var scratch = [Double](repeating: 0, count: 257 * s)
        for i in 0..<binned.p {
            if tried >= want && best.feature >= 0 { break }
            order.swapAt(i, i + rng.int(binned.p - i))
            let j = order[i]
            if binned.edges[j].isEmpty { continue }
            tried += 1
            scratch.withUnsafeMutableBufferPointer { sp in
                let b = sp.baseAddress!
                if sparse {
                    withUnsafeTemporaryAllocation(of: Int.self, capacity: 256) { u in
                        rows.withUnsafeBufferPointer { scanSparse(j, $0, b, u.baseAddress!, b + 256 * s, total, parent, &best) }
                    }
                    return
                }
                for k in 0..<((binned.edges[j].count + 1) * s) { b[k] = 0 }
                rows.withUnsafeBufferPointer { accumulate(j, $0, into: b) }
                scan(j, b, total, parent, &best)
            }
        }
        return best
    }

    private func partition(_ idx: inout [Int32], _ start: Int, _ end: Int, _ split: Split) -> Int {
        let base = split.feature * binned.n
        var l = [Int32](), r = [Int32]()
        l.reserveCapacity(end - start)
        for i in start..<end { if Int(binned.bins[base + Int(idx[i])]) <= split.bin { l.append(idx[i]) } else { r.append(idx[i]) } }
        for (i, v) in l.enumerated() { idx[start + i] = v }
        for (i, v) in r.enumerated() { idx[start + l.count + i] = v }
        return start + l.count
    }

    mutating func grow(rows input: [Int32]) -> Tree {
        options.oblivious ? growOblivious(input) : growGreedy(input)
    }

    private mutating func growGreedy(_ input: [Int32]) -> Tree {
        var tree = Tree(); tree.outputs = outputs
        var idx = input
        let full = options.featureFraction >= 1 && !options.randomThresholds
        let t0 = totals(idx[...])
        _ = tree.addNode(value: leafValue(t0), cover: t0[outputs + 1])
        func splittable(_ count: Int, _ depth: Int) -> Bool { depth < options.maxDepth && count >= max(2, options.minSamplesSplit) }
        var open = [Candidate]()
        if splittable(idx.count, 0) {
            let h = full ? histogram(idx[...]) : nil
            let s = bestSplit(idx[...], t0, h)
            if s.gain > options.minGain { open.append(Candidate(node: 0, start: 0, end: idx.count, depth: 0, hist: h, split: s)) }
        }
        var leaves = 1
        while !open.isEmpty && leaves < options.maxLeaves && !Stop.requested {
            var pick = open.count - 1
            if options.maxLeaves != Int.max { for i in open.indices where open[i].split.gain > open[pick].split.gain { pick = i } }
            var c = open.remove(at: pick)
            let mid = partition(&idx, c.start, c.end, c.split)
            let ranges = [(c.start, mid), (mid, c.end)]
            let tot = ranges.map { totals(idx[$0.0..<$0.1]) }
            let kids = tot.map { tree.addNode(value: leafValue($0), cover: $0[outputs + 1]) }
            tree.feature[c.node] = Int32(c.split.feature)
            tree.threshold[c.node] = threshold(c.split)
            tree.left[c.node] = Int32(kids[0]); tree.right[c.node] = Int32(kids[1])
            tree.gain[c.node] = c.split.gain
            leaves += 1
            let need = ranges.map { splittable($0.1 - $0.0, c.depth + 1) }
            var hists: [[Double]?] = [nil, nil]
            let dense = (0..<2).contains { need[$0] && ranges[$0].1 - ranges[$0].0 >= sparseBelow }
            if full && dense {
                // Build the smaller child and subtract it from the parent.
                let small = ranges[0].1 - ranges[0].0 <= ranges[1].1 - ranges[1].0 ? 0 : 1
                let hs = histogram(idx[ranges[small].0..<ranges[small].1])
                if need[1 - small], var big = c.hist {
                    c.hist = nil
                    big.withUnsafeMutableBufferPointer { b in hs.withUnsafeBufferPointer { s in for i in b.indices { b[i] -= s[i] } } }
                    hists[1 - small] = big
                }
                hists[small] = hs
            }
            for k in 0..<2 where need[k] {
                let s = bestSplit(idx[ranges[k].0..<ranges[k].1], tot[k], hists[k])
                if s.gain > options.minGain {
                    open.append(Candidate(node: kids[k], start: ranges[k].0, end: ranges[k].1, depth: c.depth + 1, hist: hists[k], split: s))
                }
            }
        }
        return tree
    }

    private mutating func growOblivious(_ input: [Int32]) -> Tree {
        var tree = Tree(); tree.outputs = outputs
        var idx = input
        let t0 = totals(idx[...]), s = outputs + 2
        _ = tree.addNode(value: leafValue(t0), cover: t0[outputs + 1])
        var level = [(node: 0, start: 0, end: idx.count, total: t0)], hists = [histogram(idx[...])]
        let deepest = min(options.maxDepth, 10)
        for depth in 0..<deepest where !Stop.requested {
            var best = Split()
            for j in 0..<binned.p {
                if options.featureFraction < 1 && rng.uniform() > options.featureFraction { continue }
                let nb = binned.edges[j].count
                if nb == 0 { continue }
                var gains = [Double](repeating: 0, count: nb)
                for (q, leaf) in level.enumerated() where leaf.end > leaf.start {
                    let parent = score(leaf.total, leaf.total[outputs])
                    if outputs == 1 {
                        let lambda = options.lambda + 1e-12, G = leaf.total[0], H = leaf.total[1], first = binned.offsets[j] * 3
                        hists[q].withUnsafeBufferPointer { h in gains.withUnsafeMutableBufferPointer { out in
                            var g = 0.0, w = 0.0
                            for b in 0..<nb {
                                g += h[first + b * 3]; w += h[first + b * 3 + 1]
                                let r = G - g
                                out[b] += g * g / (w + lambda) + r * r / (max(0, H - w) + lambda) - parent
                            }
                        } }
                        continue
                    }
                    var l = [Double](repeating: 0, count: outputs), r = l, hl = 0.0
                    for b in 0..<nb {
                        let o = (binned.offsets[j] + b) * s
                        for k in 0..<outputs { l[k] += hists[q][o + k]; r[k] = leaf.total[k] - l[k] }
                        hl += hists[q][o + outputs]
                        gains[b] += score(l, hl) + score(r, max(0, leaf.total[outputs] - hl)) - parent
                    }
                }
                for b in 0..<nb where gains[b] > best.gain { best = Split(gain: gains[b], feature: j, bin: b) }
            }
            if best.feature < 0 || best.gain <= options.minGain { break }
            var next = level, below = [[Double]](); next.removeAll()
            for (q, leaf) in level.enumerated() {
                let mid = partition(&idx, leaf.start, leaf.end, best)
                let a = totals(idx[leaf.start..<mid]), b = totals(idx[mid..<leaf.end])
                let l = tree.addNode(value: leafValue(a), cover: a[outputs + 1]), r = tree.addNode(value: leafValue(b), cover: b[outputs + 1])
                tree.feature[leaf.node] = Int32(best.feature)
                tree.threshold[leaf.node] = binned.edges[best.feature][best.bin]
                tree.left[leaf.node] = Int32(l); tree.right[leaf.node] = Int32(r)
                tree.gain[leaf.node] = best.gain / Double(level.count)
                next.append((l, leaf.start, mid, a)); next.append((r, mid, leaf.end, b))
                if depth + 1 < deepest {
                    // Count the smaller side and subtract it from the parent.
                    let left = mid - leaf.start <= leaf.end - mid, small = histogram(left ? idx[leaf.start..<mid] : idx[mid..<leaf.end])
                    var big = hists[q]; hists[q] = []
                    big.withUnsafeMutableBufferPointer { b in small.withUnsafeBufferPointer { s in for i in b.indices { b[i] -= s[i] } } }
                    below += left ? [small, big] : [big, small]
                }
            }
            level = next; hists = below
        }
        return tree
    }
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

    func raw(_ X: Matrix) -> Matrix {
        let K = base.count
        var out = Matrix(rows: X.rows, cols: K)
        let chunk = 256, chunks = (X.rows + chunk - 1) / chunk
        let parts = parallelMap(chunks) { c -> [Double] in
            let lo = c * chunk, hi = min(X.rows, lo + chunk)
            var o = [Double]()
            o.reserveCapacity((hi - lo) * K)
            X.data.withUnsafeBufferPointer { xp in
                for i in lo..<hi {
                    let x = xp.baseAddress! + i * X.cols
                    if combine == .weightedMedian {
                        let v = trees.indices.map { (trees[$0].values[trees[$0].leaf(x)], weights[$0]) }.sorted { $0.0 < $1.0 }
                        let half = v.reduce(0) { $0 + $1.1 } / 2
                        var acc = 0.0, r = v.last?.0 ?? 0
                        for e in v { acc += e.1; if acc >= half { r = e.0; break } }
                        o.append(r); continue
                    }
                    var s = base
                    for t in trees.indices {
                        let tr = trees[t], k = tr.leaf(x)
                        if tr.outputs == 1 { s[outputIndex[t]] += weights[t] * tr.values[k] }
                        else { for q in 0..<K { s[q] += weights[t] * tr.values[k * K + q] } }
                    }
                    o.append(contentsOf: s)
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
    static func targets(_ y: [Double], _ task: Objective, _ w: [Double]?) -> (Matrix, [Double]) {
        let n = y.count, h = w ?? [Double](repeating: 1, count: n)
        guard case .classification(let K) = task else { return (Matrix(rows: n, cols: 1, data: (0..<n).map { y[$0] * h[$0] }), h) }
        var t = Matrix(rows: n, cols: K)
        for i in 0..<n { t[i, Int(y[i])] = h[i] }
        return (t, h)
    }

    /// Decision tree, random forest and extra trees.
    static func forest(_ X: Matrix, _ y: [Double], _ task: Objective, w: [Double]?, count: Int, bootstrap: Bool,
                       options: GrowOptions, seed: Int) -> TreeEnsemble {
        let binned = BinnedMatrix(X)
        let (t, h) = targets(y, task, w)
        let trees = parallelMap(count) { k -> Tree in
            if Stop.requested { return Tree() }
            var rng = SeededRandom(seed &+ k &* 7919)
            let rows = bootstrap ? (0..<X.rows).map { _ in Int32(rng.int(X.rows)) }.sorted() : (0..<X.rows).map { Int32($0) }
            var g = TreeGrower(binned: binned, target: t.data, hessian: h, outputs: t.cols, options: options, seed: seed &+ k &* 104729)
            return g.grow(rows: rows)
        }
        return TreeEnsemble(trees: trees, weights: [Double](repeating: 1 / Double(count), count: count),
                            outputIndex: [Int](repeating: 0, count: count), base: [Double](repeating: 0, count: t.cols),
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
                var g = [Double](repeating: 0, count: n), h = g
                g.withUnsafeMutableBufferPointer { g in h.withUnsafeMutableBufferPointer { h in y.withUnsafeBufferPointer { y in sw.withUnsafeBufferPointer { sw in
                    switch spread {
                    case .sigmoid: for i in 0..<n { let p = sigmoid(f[i]); g[i] = sw[i] * (y[i] - p); h[i] = sw[i] * max(p * (1 - p), 1e-9) }
                    case .softmax: for i in 0..<n { let p = q[i]; g[i] = sw[i] * ((Int(y[i]) == k ? 1 : 0) - p); h[i] = sw[i] * max(p * (1 - p), 1e-9) }
                    default: for i in 0..<n { g[i] = sw[i] * (y[i] - f[i]); h[i] = sw[i] }
                    }
                } } } }
                var grower = TreeGrower(binned: binned, target: g, hessian: h, outputs: 1, options: options, seed: seed &+ round &* 7919 &+ k)
                let tree = grower.grow(rows: used)
                X.data.withUnsafeBufferPointer { xp in tree.values.withUnsafeBufferPointer { v in for i in 0..<n { f[i] += rate * v[tree.leaf(xp.baseAddress! + i * X.cols)] } } }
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
        let all = (0..<n).map { Int32($0) }
        for r in 0..<rounds {
            if r > 0 && Stop.requested { break }
            let (t, h) = targets(y, task, w)
            var g = TreeGrower(binned: binned, target: t.data, hessian: h, outputs: t.cols, options: opt, seed: seed &+ r)
            var tree = g.grow(rows: all)
            let leaf = X.data.withUnsafeBufferPointer { xp in (0..<n).map { tree.leaf(xp.baseAddress! + $0 * X.cols) } }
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
