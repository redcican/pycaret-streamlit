import Foundation

/// What each row adds to a histogram, as whole numbers. Sums and differences of whole numbers are exact, so a child
/// can be had by subtraction without rounding errors piling up, and one addition carries a weight and a count at once.
///
/// For numbers a row holds its gradient and, packed together, its weight and a count of one. For classes it holds only
/// the packed weight and count, which goes to the cell of its class.
final class RowStats: @unchecked Sendable {
    static let shift: Int64 = 26            // the low bits count rows, up to 67 million
    static let mask: Int64 = (1 << 26) - 1
    let n: Int
    let classes: Int                        // 0 for numbers
    let numbers: [SIMD2<Int64>]
    let labels: [Int32], weights: [Int64]
    let gUnit: Double, hUnit: Double
    var width: Int { classes == 0 ? 2 : classes }

    /// The largest power of two that keeps the sum over all rows below `room`. Powers of two keep whole numbers exact.
    private static func scale(_ top: Double, _ n: Int, _ room: Int) -> Double {
        if !(top > 0) || !top.isFinite { return 1 }
        return scalbn(1, room - 1 - Int(ceil(log2(top * Double(max(1, n))))))
    }
    /// `target` is already multiplied by the weight.
    init(target: UnsafePointer<Double>, weight: UnsafePointer<Double>, count n: Int) {
        var a = 0.0, b = 0.0
        for i in 0..<n { a = max(a, abs(target[i])); b = max(b, weight[i]) }
        let g = RowStats.scale(a, n, 62), h = RowStats.scale(b, n, 37)
        self.n = n; classes = 0; labels = []; weights = []; gUnit = 1 / g; hUnit = 1 / h
        numbers = [SIMD2<Int64>](unsafeUninitializedCapacity: n) { out, count in
            for i in 0..<n {
                let t = target[i] * g, w = Int64(weight[i] * h + 0.5)
                (out.baseAddress! + i).initialize(to: SIMD2(t.isFinite ? Int64(t) : 0, (weight[i] > 0 ? max(w, 1) : 0) << RowStats.shift | 1))
            }
            count = n
        }
    }
    init(labels y: [Double], weight: [Double]?, classes K: Int) {
        n = y.count; classes = K; numbers = []; gUnit = 1
        labels = y.map { Int32($0) }
        let h = RowStats.scale(weight?.max() ?? 1, y.count, 37)
        hUnit = 1 / h
        weights = weight.map { $0.map { ($0 > 0 ? max(Int64($0 * h + 0.5), 1) : 0) << RowStats.shift | 1 } } ?? [Int64](repeating: Int64(h) << RowStats.shift | 1, count: y.count)
    }
    static func of(_ y: [Double], _ task: Objective, _ w: [Double]?) -> RowStats {
        if case .classification(let K) = task { return RowStats(labels: y, weight: w, classes: K) }
        let h = w ?? [Double](repeating: 1, count: y.count), t = w.map { zip(y, $0).map { $0 * $1 } } ?? y
        return t.withUnsafeBufferPointer { t in h.withUnsafeBufferPointer { RowStats(target: t.baseAddress!, weight: $0.baseAddress!, count: y.count) } }
    }
}

/// Histogram tree grower. Maximizes sum_k G_k^2 / (H + lambda), which is Gini on classes,
/// variance on numeric targets, and the Newton gain on boosting gradients.
final class TreeGrower {
    private typealias Cell = UnsafeMutablePointer<Int64>
    private struct Split { var gain = -Double.infinity; var feature = -1; var bin = 0; var next = 0 }   // next: first bin in use right of the split
    private struct Candidate { var node: Int; var start: Int; var end: Int; var depth: Int; var hist: Cell?; var split = Split() }

    private let binned: BinnedMatrix, options: GrowOptions
    private var stats: RowStats, rng = SeededRandom(0)
    private let W: Int, K: Int, scalar: Bool, lambda: Double
    private let bins: UnsafeMutablePointer<UInt8>
    private let sparseBelow: Int            // below this many rows most bins are empty, and visiting only those in use is faster
    private let histSize: Int

    // Scratch memory that lives as long as the tree grows. Asking for new memory at every node took longer than the search.
    private var idx: UnsafeMutablePointer<Int32>, spare: UnsafeMutablePointer<Int32>, room = 0
    private var line: Cell, tags: UnsafeMutablePointer<Int32>
    private let small: Cell, sumL: Cell, order: UnsafeMutablePointer<Int>
    private var pool = [Cell]()
    private var whole = false               // idx is simply every row in order

    private var tree = Tree()
    private var sums = [Int64]()            // width numbers for each node
    private var spans = [(start: Int, end: Int)]()

    /// `classes` is 0 for numbers.
    init(binned: BinnedMatrix, options: GrowOptions, classes: Int = 0) {
        self.binned = binned; self.options = options; stats = RowStats(labels: [], weight: nil, classes: classes)
        W = stats.width; scalar = stats.classes == 0; K = scalar ? 1 : stats.classes; lambda = options.lambda + 1e-12
        bins = binned.bins
        sparseBelow = max(2, binned.totalBins / max(1, 2 * binned.p)); histSize = binned.totalBins * stats.width
        idx = .allocate(capacity: 0); spare = .allocate(capacity: 0); line = .allocate(capacity: 0); tags = .allocate(capacity: 0)
        small = .allocate(capacity: 256 * W); small.initialize(repeating: 0, count: 256 * W)
        sumL = .allocate(capacity: W); order = .allocate(capacity: max(1, binned.p))
    }
    deinit {
        idx.deallocate(); spare.deallocate(); line.deallocate(); tags.deallocate(); small.deallocate(); sumL.deallocate(); order.deallocate()
        for h in pool { h.deallocate() }
    }

    func grow(rows input: [Int32], stats s: RowStats, seed: Int) -> Tree {
        precondition(s.width == W && (s.classes == 0) == scalar)
        stats = s; rng = SeededRandom(seed)
        let m = input.count
        if m > room {
            idx.deallocate(); spare.deallocate(); line.deallocate(); tags.deallocate()
            idx = .allocate(capacity: m); spare = .allocate(capacity: m); line = .allocate(capacity: scalar ? 2 * m : m); tags = .allocate(capacity: scalar ? 0 : m); room = m
        }
        input.withUnsafeBufferPointer { if m > 0 { idx.initialize(from: $0.baseAddress!, count: m) } }
        whole = m == binned.n && (0..<m).allSatisfy { Int(input[$0]) == $0 }
        tree = Tree(); tree.outputs = K; sums = []; spans = []
        _ = add(0, m)
        if options.oblivious { growOblivious(m) } else { growGreedy(m) }
        return tree
    }
    /// The rows that ended in each leaf of the last tree.
    func eachLeaf(_ f: (Int, UnsafeBufferPointer<Int32>) -> Void) {
        for k in tree.feature.indices where tree.feature[k] < 0 { f(k, UnsafeBufferPointer(start: idx + spans[k].start, count: spans[k].end - spans[k].start)) }
    }

    // MARK: Nodes

    private func add(_ start: Int, _ end: Int) -> Int {
        let k = tree.feature.count, at = k * W
        for _ in 0..<W { sums.append(0) }
        spans.append((start, end))
        sums.withUnsafeMutableBufferPointer { s in
            let t = s.baseAddress! + at
            if scalar {
                stats.numbers.withUnsafeBufferPointer { q in
                    var a = SIMD2<Int64>()
                    for i in start..<end { a &+= q[Int(idx[i])] }
                    t[0] = a[0]; t[1] = a[1]
                }
            } else {
                stats.labels.withUnsafeBufferPointer { l in stats.weights.withUnsafeBufferPointer { w in
                    for i in start..<end { let r = Int(idx[i]); t[Int(l[r])] &+= w[r] }
                } }
            }
            let h = weight(t) + lambda
            for q in 0..<K { tree.values.append((scalar ? Double(t[0]) * stats.gUnit : Double(t[q] >> RowStats.shift) * stats.hUnit) / h) }
        }
        tree.feature.append(-1); tree.threshold.append(0); tree.left.append(-1); tree.right.append(-1)
        tree.cover.append(Double(end - start)); tree.gain.append(0)
        return k
    }
    @inline(__always) private func weight(_ t: Cell) -> Double {
        if scalar { return Double(t[1] >> RowStats.shift) * stats.hUnit }
        var s: Int64 = 0
        for k in 0..<K { s &+= t[k] >> RowStats.shift }
        return Double(s) * stats.hUnit
    }
    private func score(_ t: Cell) -> Double {
        if scalar { let g = Double(t[0]) * stats.gUnit; return g * g / (weight(t) + lambda) }
        var s = 0.0
        for k in 0..<K { let g = Double(t[k] >> RowStats.shift) * stats.hUnit; s += g * g }
        return s / (weight(t) + lambda)
    }

    // MARK: Histograms

    /// Lines up what the rows of a node add, so that every column reads it in sequence.
    private func lineUp(_ start: Int, _ end: Int) {
        let r = idx + start, n = end - start
        if scalar {
            stats.numbers.withUnsafeBufferPointer { q in
                line.withMemoryRebound(to: SIMD2<Int64>.self, capacity: n) { out in for i in 0..<n { out[i] = q[Int(r[i])] } }
            }
        } else {
            stats.labels.withUnsafeBufferPointer { l in stats.weights.withUnsafeBufferPointer { w in
                for i in 0..<n { let k = Int(r[i]); line[i] = w[k]; tags[i] = l[k] }
            } }
        }
    }
    private func accumulate(_ j: Int, _ start: Int, _ n: Int, into out: Cell) {
        let col = bins + j * binned.n, r = idx + start
        if scalar {
            line.withMemoryRebound(to: SIMD2<Int64>.self, capacity: n) { q in
                out.withMemoryRebound(to: SIMD2<Int64>.self, capacity: 256) { o in
                    if whole && n == binned.n { for i in 0..<n { o[Int(col[i])] &+= q[i] } }
                    else { for i in 0..<n { o[Int(col[Int(r[i])])] &+= q[i] } }
                }
            }
        } else {
            for i in 0..<n { out[Int(col[Int(r[i])]) * K + Int(tags[i])] &+= line[i] }
        }
    }
    private func histogram(_ start: Int, _ end: Int) -> Cell {
        let h = pool.popLast() ?? .allocate(capacity: max(1, histSize)), n = end - start
        h.initialize(repeating: 0, count: histSize)
        if n == 0 { return h }
        lineUp(start, end)
        if n * binned.p > 400_000 { DispatchQueue.concurrentPerform(iterations: binned.p) { self.accumulate($0, start, n, into: h + self.binned.offsets[$0] * self.W) } }
        else { for j in 0..<binned.p { accumulate(j, start, n, into: h + binned.offsets[j] * W) } }
        return h
    }

    // MARK: Splits

    /// Gain of cutting between `l` and the rest of `t`, or nil when one side is too small. `stop` says that no later cut can work either.
    @inline(__always) private func gain(_ l: Cell, _ t: Cell, _ parent: Double, _ minLeaf: Int64, _ stop: inout Bool) -> Double? {
        let mask = RowStats.mask, shift = RowStats.shift
        if scalar {
            let c = l[1] & mask, a = l[1] >> shift, h = Double(a) * stats.hUnit
            if c < minLeaf || h < options.minChildWeight { return nil }
            let cr = (t[1] & mask) - c, hr = Double((t[1] >> shift) - a) * stats.hUnit
            if cr < minLeaf || hr < options.minChildWeight { stop = true; return nil }
            let g = Double(l[0]) * stats.gUnit, r = Double(t[0] &- l[0]) * stats.gUnit
            return g * g / (h + lambda) + r * r / (hr + lambda) - parent
        }
        var c: Int64 = 0, cr: Int64 = 0, a: Int64 = 0, b: Int64 = 0, x = 0.0, y = 0.0
        for k in 0..<K {
            let p = l[k], q = t[k] &- p, u = Double(p >> shift), v = Double(q >> shift)
            c &+= p & mask; cr &+= q & mask; a &+= p >> shift; b &+= q >> shift
            x += u * u; y += v * v
        }
        let unit = stats.hUnit, h = Double(a) * unit, hr = Double(b) * unit
        if c < minLeaf || h < options.minChildWeight { return nil }
        if cr < minLeaf || hr < options.minChildWeight { stop = true; return nil }
        return unit * unit * (x / (h + lambda) + y / (hr + lambda)) - parent
    }
    @inline(__always) private func isEmpty(_ q: Cell) -> Bool {
        if scalar { return q[1] & RowStats.mask == 0 }
        var c: Int64 = 0
        for k in 0..<K { c |= q[k] & RowStats.mask }
        return c == 0
    }
    @inline(__always) private func include(_ q: Cell) { for k in 0..<W { sumL[k] &+= q[k] } }

    /// Every bin from left to right.
    private func scan(_ j: Int, _ h: Cell, _ t: Cell, _ parent: Double, _ best: inout Split) {
        let nb = binned.edges[j].count, minLeaf = Int64(options.minSamplesLeaf)
        if nb == 0 { return }
        var only = -1
        if options.randomThresholds {
            var lo = 0, hi = nb
            while lo < nb && isEmpty(h + lo * W) { lo += 1 }
            while hi > lo && isEmpty(h + hi * W) { hi -= 1 }
            if hi <= lo { return }
            only = lo + rng.int(hi - lo)
        }
        for k in 0..<W { sumL[k] = 0 }
        var open = false, stop = false      // open: the best split is here and its right neighbor is not known yet
        for b in 0..<nb {
            let q = h + b * W
            if isEmpty(q) && only != b { continue }
            if open { best.next = b; open = false }
            include(q)
            if only >= 0 && b != only { continue }
            if let g = gain(sumL, t, parent, minLeaf, &stop) { if g > best.gain { best = Split(gain: g, feature: j, bin: b, next: b + 1); open = only < 0 } }
            if stop || only >= 0 { break }
        }
        if open {
            var b = best.bin + 1
            while b < nb && isEmpty(h + b * W) { b += 1 }
            best.next = b
        }
    }
    /// The same search for a node with few rows. A bit for each bin in use keeps them in order without sorting.
    private func scanSparse(_ j: Int, _ start: Int, _ n: Int, _ t: Cell, _ parent: Double, _ best: inout Split) {
        let col = bins + j * binned.n, r = idx + start, h = small
        var used = (UInt64(0), UInt64(0), UInt64(0), UInt64(0))
        withUnsafeMutableBytes(of: &used) { raw in
            let bits = raw.bindMemory(to: UInt64.self).baseAddress!
            if scalar {
                for i in 0..<n { let b = Int(col[Int(r[i])]); h[2 * b] &+= line[2 * i]; h[2 * b + 1] &+= line[2 * i + 1]; bits[b >> 6] |= 1 << UInt64(b & 63) }
            } else {
                for i in 0..<n { let b = Int(col[Int(r[i])]); h[b * K + Int(tags[i])] &+= line[i]; bits[b >> 6] |= 1 << UInt64(b & 63) }
            }
            func following(_ b: Int) -> Int {       // the first bin in use from b on, or 256
                if b >= 256 { return 256 }
                var w = b >> 6, v = (bits[w] >> UInt64(b & 63)) << UInt64(b & 63)
                while v == 0 { w += 1; if w == 4 { return 256 }; v = bits[w] }
                return w << 6 + v.trailingZeroBitCount
            }
            let first = following(0)
            var last = 255
            while (bits[last >> 6] >> UInt64(last & 63)) & 1 == 0 { last -= 1 }
            if last > first {
                let only = options.randomThresholds ? first + rng.int(last - first) : -1, minLeaf = Int64(options.minSamplesLeaf)
                for k in 0..<W { sumL[k] = 0 }
                var b = first, stop = false
                while b < last {
                    include(h + b * W)
                    let next = following(b + 1)
                    if only < 0 || next > only {
                        if let g = gain(sumL, t, parent, minLeaf, &stop), g > best.gain { best = Split(gain: g, feature: j, bin: only >= 0 ? only : b, next: only >= 0 ? only + 1 : next) }
                        if stop || only >= 0 { break }
                    }
                    b = next
                }
            }
            var b = first
            while b < 256 { let q = h + b * W; for k in 0..<W { q[k] = 0 }; b = following(b + 1) }
        }
    }
    /// Many columns split a small node equally well, and the first one seen wins. In file order the same columns would win every time.
    private func shuffle() {
        let p = binned.p
        for j in 0..<p { order[j] = j }
        for i in 0..<p { let o = i + rng.int(p - i), j = order[o]; order[o] = order[i]; order[i] = j }
    }
    private func bestSplit(_ node: Int, _ start: Int, _ end: Int, _ hist: Cell?) -> Split {
        var best = Split()
        let n = end - start
        sums.withUnsafeMutableBufferPointer { s in
            let t = s.baseAddress! + node * W, parent = score(t)
            if let hist {
                shuffle()
                for i in 0..<binned.p { let j = order[i]; scan(j, hist + binned.offsets[j] * W, t, parent, &best) }
                return
            }
            lineUp(start, end)
            let sparse = n < sparseBelow
            if sparse && options.featureFraction >= 1 && !options.randomThresholds {
                shuffle()
                for i in 0..<binned.p where !binned.edges[order[i]].isEmpty { scanSparse(order[i], start, n, t, parent, &best) }
                return
            }
            let p = binned.p, want = max(1, Int((Double(p) * options.featureFraction).rounded()))
            for j in 0..<p { order[j] = j }
            var tried = 0
            for i in 0..<p {
                if tried >= want && best.feature >= 0 { break }
                let other = i + rng.int(p - i), j = order[other]
                order[other] = order[i]; order[i] = j
                if binned.edges[j].isEmpty { continue }
                tried += 1
                if sparse { scanSparse(j, start, n, t, parent, &best); continue }
                accumulate(j, start, n, into: small)
                scan(j, small, t, parent, &best)
                small.initialize(repeating: 0, count: (binned.edges[j].count + 1) * W)
            }
        }
        return best
    }
    /// Halfway between the neighboring values present in the node, as in CART. A bin edge would hug one side when bins between them are empty.
    private func threshold(_ s: Split) -> Double {
        let edge = binned.edges[s.feature][s.bin]
        if options.randomThresholds { return edge }
        let a = binned.high[s.feature][s.bin], b = binned.low[s.feature][s.next]
        return a < b && b.isFinite && a.isFinite ? max(edge, a + (b - a) / 2) : edge
    }
    /// Keeps the order of the rows on both sides.
    private func partition(_ start: Int, _ end: Int, _ split: Split) -> Int {
        let col = bins + split.feature * binned.n, bin = split.bin
        var a = start, b = 0
        for i in start..<end {
            let r = idx[i], left = Int(col[Int(r)]) <= bin ? 1 : 0
            idx[a] = r; spare[b] = r
            a += left; b += 1 - left
        }
        (idx + a).update(from: spare, count: b)
        whole = false
        return a
    }
    /// The histogram of the smaller side is counted. The larger side is what remains of the parent's.
    private func divide(_ parent: Cell, _ start: Int, _ mid: Int, _ end: Int) -> (Cell, Cell) {
        let left = mid - start <= end - mid, count = left ? histogram(start, mid) : histogram(mid, end)
        if (left ? mid - start : end - mid) > 0 { for i in 0..<histSize { parent[i] &-= count[i] } }
        return left ? (count, parent) : (parent, count)
    }

    // MARK: Growing

    private func growGreedy(_ m: Int) {
        let full = options.featureFraction >= 1 && !options.randomThresholds
        func splittable(_ count: Int, _ depth: Int) -> Bool { depth < options.maxDepth && count >= max(2, options.minSamplesSplit) }
        var open = [Candidate]()
        func consider(_ node: Int, _ depth: Int, _ hist: Cell?) {
            let (a, b) = spans[node], s = bestSplit(node, a, b, hist)
            if s.gain > options.minGain { open.append(Candidate(node: node, start: a, end: b, depth: depth, hist: hist, split: s)) } else if let hist { pool.append(hist) }
        }
        if splittable(m, 0) { consider(0, 0, full && m >= sparseBelow ? histogram(0, m) : nil) }
        var leaves = 1
        while !open.isEmpty && leaves < options.maxLeaves && !Stop.requested {
            var pick = open.count - 1
            if options.maxLeaves != Int.max { for i in open.indices where open[i].split.gain > open[pick].split.gain { pick = i } }
            let c = open.remove(at: pick), mid = partition(c.start, c.end, c.split)
            let l = add(c.start, mid), r = add(mid, c.end)
            link(c.node, c.split.feature, threshold(c.split), c.split.gain, l, r)
            leaves += 1
            let needL = splittable(mid - c.start, c.depth + 1), needR = splittable(c.end - mid, c.depth + 1)
            // Small nodes look at their rows directly, which is faster than a histogram that is mostly empty.
            let dense = (needL && mid - c.start >= sparseBelow) || (needR && c.end - mid >= sparseBelow)
            if let h = c.hist, dense, leaves < options.maxLeaves {
                let (a, b) = divide(h, c.start, mid, c.end)
                if needL { consider(l, c.depth + 1, a) } else { pool.append(a) }
                if needR { consider(r, c.depth + 1, b) } else { pool.append(b) }
            } else {
                if let h = c.hist { pool.append(h) }
                if leaves >= options.maxLeaves { break }
                if needL { consider(l, c.depth + 1, nil) }
                if needR { consider(r, c.depth + 1, nil) }
            }
        }
        for c in open { if let h = c.hist { pool.append(h) } }
    }
    private func link(_ k: Int, _ feature: Int, _ threshold: Double, _ gain: Double, _ l: Int, _ r: Int) {
        tree.feature[k] = Int32(feature); tree.threshold[k] = threshold; tree.gain[k] = gain
        tree.left[k] = Int32(l); tree.right[k] = Int32(r)
    }

    /// One question for each level. Used by boosting only, where every tree has one output.
    private func growOblivious(_ m: Int) {
        precondition(scalar)
        var level: [(node: Int, hist: Cell)] = [(0, histogram(0, m))]
        let deepest = min(options.maxDepth, 10), p = binned.p, gu = stats.gUnit, hu = stats.hUnit, lambda = lambda
        for depth in 0..<deepest where !Stop.requested {
            let ask = (0..<p).map { j in (options.featureFraction >= 1 || rng.uniform() <= options.featureFraction) && !binned.edges[j].isEmpty }
            let now = level.filter { spans[$0.node].end > spans[$0.node].start }.map { l -> (h: Cell, g: Double, w: Double) in (l.hist, Double(sums[2 * l.node]) * gu, Double(sums[2 * l.node + 1] >> RowStats.shift) * hu) }
            func search(_ j: Int) -> Split {
                var s = Split()
                if !ask[j] { return s }
                let nb = binned.edges[j].count, first = 2 * binned.offsets[j]
                withUnsafeTemporaryAllocation(of: Double.self, capacity: 3 * nb) { t in
                    let sum = t.baseAddress!, g = sum + nb, w = g + nb
                    t.initialize(repeating: 0)
                    for leaf in now {
                        let h = leaf.h + first, G = leaf.g, H = leaf.w, parent = G * G / (H + lambda)
                        var a = SIMD2<Int64>()
                        for b in 0..<nb { a &+= SIMD2(h[2 * b], h[2 * b + 1]); g[b] = Double(a[0]) * gu; w[b] = Double(a[1] >> RowStats.shift) * hu }
                        for b in 0..<nb { let r = G - g[b], v = H - w[b]; sum[b] += g[b] * g[b] / (w[b] + lambda) + r * r / ((v > 0 ? v : 0) + lambda) - parent }
                    }
                    for b in 0..<nb where sum[b] > s.gain { s = Split(gain: sum[b], feature: j, bin: b) }
                }
                return s
            }
            let found = now.count * binned.totalBins > 60_000 ? parallelMap(p, search) : (0..<p).map(search)
            var best = Split()
            for s in found where s.gain > best.gain { best = s }
            if best.feature < 0 || best.gain <= options.minGain { break }
            var next = [(node: Int, hist: Cell)]()
            for leaf in level {
                let (a, b) = spans[leaf.node], mid = partition(a, b, best), l = add(a, mid), r = add(mid, b)
                link(leaf.node, best.feature, binned.edges[best.feature][best.bin], best.gain / Double(level.count), l, r)
                if depth + 1 < deepest { let (x, y) = divide(leaf.hist, a, mid, b); next.append((l, x)); next.append((r, y)) } else { pool.append(leaf.hist) }
            }
            level = next
        }
        for l in level { pool.append(l.hist) }
    }
}
