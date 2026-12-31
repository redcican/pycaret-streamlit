import Foundation

public struct ClusterAlgorithm: Sendable, Identifiable {
    public let id: String, name: String
    public let needsCount: Bool
    public static let all: [ClusterAlgorithm] = [
        .init(id: "kmeans", name: "K-Means", needsCount: true), .init(id: "gmm", name: "Gaussian Mixture", needsCount: true),
        .init(id: "ap", name: "Affinity Propagation", needsCount: false), .init(id: "meanshift", name: "Mean Shift", needsCount: false),
        .init(id: "sc", name: "Spectral", needsCount: true), .init(id: "hclust", name: "Agglomerative (Ward)", needsCount: true),
        .init(id: "dbscan", name: "DBSCAN", needsCount: false), .init(id: "optics", name: "OPTICS", needsCount: false),
        .init(id: "birch", name: "BIRCH", needsCount: true), .init(id: "kmodes", name: "K-Modes", needsCount: true),
    ]
}

/// Assigns new rows by the nearest reference point. Density methods keep their core points and a reach.
public struct ClusterModel: Codable, Sendable {
    public let algorithm: String
    var mean: [Double], scale: [Double]
    var references: Matrix
    var referenceLabels: [Int]
    var reach: Double?
    public let labels: [Int]        // -1 marks noise
    public var clusterCount: Int { Set(labels.filter { $0 >= 0 }).count }
    public func assign(_ X: Matrix) -> [Int] {
        if references.rows == 0 { return [Int](repeating: -1, count: X.rows) }
        let p = X.cols, block = 512, m = references.rows
        return parallelMap((X.rows + block - 1) / block) { b -> [Int] in
            if Stop.requested { return [Int](repeating: -1, count: min(X.rows, (b + 1) * block) - b * block) }
            let B = X.selectRows(Array((b * block)..<min(X.rows, (b + 1) * block))).standardized(mean, scale)
            return B.data.withUnsafeBufferPointer { bp in references.data.withUnsafeBufferPointer { rp in
                (0..<B.rows).map { i in
                    var at = 0, near = Double.infinity
                    if p > 0 { for r in 0..<m { let d = squaredDistance(bp.baseAddress! + i * p, rp.baseAddress! + r * p, p); if d < near { near = d; at = r } } }
                    if let reach, near > reach * reach { return -1 }
                    return referenceLabels[at]
                }
            } }
        }.flatMap { $0 }
    }
}

public enum Clusterers {
    static let rowLimit = 3000      // for methods that need all pairwise distances

    /// Throws a CancellationError when the task was cancelled, because the clusters are then unfinished.
    public static func fit(_ id: String, _ X: Matrix, k: Int, seed: Int = 42) throws -> ClusterModel {
        try Stop.check()
        let m = try fitted(id, X, k: k, seed: seed)
        try Stop.check()
        return m
    }
    private static func fitted(_ id: String, _ X: Matrix, k: Int, seed: Int) throws -> ClusterModel {
        guard X.rows >= 3 else { throw EidoError("Clustering needs at least three rows.") }
        let k = min(max(1, k), X.rows - 1)
        let mean = X.columnMeans, scale = X.columnScales(means: mean), Z = X.standardized(mean, scale)
        func model(_ refs: Matrix, _ refLabels: [Int], reach: Double? = nil) -> ClusterModel {
            var m = ClusterModel(algorithm: id, mean: mean, scale: scale, references: refs, referenceLabels: refLabels, reach: reach, labels: [])
            m = ClusterModel(algorithm: id, mean: mean, scale: scale, references: refs, referenceLabels: refLabels, reach: reach, labels: m.assign(X))
            return m
        }
        if id == "kmeans" { let r = kMeans(Z, k: k, seed: seed); return model(r.centers, Array(0..<r.centers.rows)) }
        if id == "gmm" { return byLabels(id, mixture(Z, k: k, seed: seed), Z, mean, scale) }
        if id == "birch" { return byLabels(id, birch(Z, k: k), Z, mean, scale) }
        if id == "kmodes" { return byLabels(id, kModes(Z, k: k, seed: seed), Z, mean, scale) }
        // The remaining methods run on a sample and extend to every row through their references.
        var rng = SeededRandom(seed)
        let S = Z.rows > rowLimit ? Z.selectRows(Array(Array(0..<Z.rows).shuffled(using: &rng).prefix(rowLimit)).sorted()) : Z
        switch id {
        case "hclust": return model(S, ward(S, k: k))
        case "sc": return model(S, spectral(S, k: k, seed: seed))
        case "ap": return model(S, affinity(S))
        case "meanshift": let r = meanShift(S); return model(r, Array(0..<r.rows))
        case "dbscan", "optics":
            let D = pairwiseSquared(S, S), minPts = max(4, min(10, S.cols + 1))
            let eps = kneeDistance(D, minPts)
            let l = id == "dbscan" ? dbscan(D, eps, minPts) : optics(D, eps * 2, minPts)
            // Only core points may pull new rows in. Border points would let noise next to them join.
            let reach = id == "dbscan" ? eps : eps * 1.5, need = id == "dbscan" ? minPts : minPts + 1     // counts include the point itself
            let core = parallelMap(l.count) { i in l[i] >= 0 && D.row(i).reduce(0) { $0 + ($1 <= reach * reach ? 1 : 0) } >= need }
            let kept = l.indices.filter { core[$0] }
            return model(S.selectRows(kept), kept.map { l[$0] }, reach: reach)
        default: throw EidoError("Unknown clustering method.")
        }
    }

    private static func byLabels(_ id: String, _ l: [Int], _ Z: Matrix, _ mean: [Double], _ scale: [Double]) -> ClusterModel {
        let c = centers(Z, l)
        return ClusterModel(algorithm: id, mean: mean, scale: scale, references: c.0, referenceLabels: c.1, reach: nil, labels: l)
    }
    static func centers(_ X: Matrix, _ labels: [Int]) -> (Matrix, [Int]) {
        let ids = Array(Set(labels.filter { $0 >= 0 })).sorted()
        var m = Matrix(rows: 0, cols: X.cols)
        for c in ids { m = m.appendingRows(Matrix(rows: 1, cols: X.cols, data: X.selectRows(labels.indices.filter { labels[$0] == c }).columnMeans)) }
        return (m, ids)
    }
    /// Renumbers clusters 0... by first appearance.
    static func compact(_ l: [Int]) -> [Int] {
        var map = [Int: Int]()
        return l.map { v in if v < 0 { return -1 }; if let m = map[v] { return m }; map[v] = map.count; return map[v]! }
    }

    static func kMeans(_ X: Matrix, k: Int, seed: Int, iterations: Int = 300, restarts: Int = 8) -> (centers: Matrix, labels: [Int], inertia: Double) {
        let n = X.rows, p = X.cols, k = min(k, n)
        let runs = parallelMap(restarts) { r -> (Matrix, [Int], Double) in
            var rng = SeededRandom(seed &+ r &* 101)
            var C = X.selectRows([rng.int(n)])
            var near = pairwiseSquared(X, C).data
            while C.rows < k {
                var u = rng.uniform() * near.reduce(0, +), pick = n - 1
                for i in 0..<n { u -= near[i]; if u <= 0 { pick = i; break } }
                let c = X.selectRows([pick]), d = pairwiseSquared(X, c).data
                C = C.appendingRows(c)
                for i in 0..<n { near[i] = min(near[i], d[i]) }
            }
            var labels = [Int](repeating: -1, count: n), inertia = 0.0
            for pass in 0..<iterations {
                // The first pass always runs, because callers use the labels as positions.
                if pass > 0 && Stop.requested { break }
                var changed = false
                inertia = 0
                X.data.withUnsafeBufferPointer { xp in C.data.withUnsafeBufferPointer { cp in
                    guard p > 0 else { return }
                    for i in 0..<n {
                        var b = 0, bd = Double.infinity
                        for c in 0..<k { let d = squaredDistance(xp.baseAddress! + i * p, cp.baseAddress! + c * p, p); if d < bd { bd = d; b = c } }
                        if labels[i] != b { labels[i] = b; changed = true }
                        inertia += bd
                    }
                } }
                if !changed { break }
                var S = Matrix(rows: k, cols: p), m = [Double](repeating: 0, count: k)
                for i in 0..<n { m[labels[i]] += 1; for j in 0..<p { S[labels[i], j] += X[i, j] } }
                for c in 0..<k { if m[c] > 0 { for j in 0..<p { C[c, j] = S[c, j] / m[c] } } else { let q = rng.int(n); for j in 0..<p { C[c, j] = X[q, j] } } }
            }
            return (C, labels, inertia)
        }
        let b = runs.min { $0.2 < $1.2 }!
        return (b.0, b.1, b.2)
    }

    static func mixture(_ X: Matrix, k: Int, seed: Int) -> [Int] {
        let n = X.rows, p = X.cols
        var l = kMeans(X, k: k, seed: seed).labels
        var R = Matrix(rows: n, cols: k)
        for i in 0..<n { R[i, l[i]] = 1 }
        var last = -Double.infinity
        for _ in 0..<100 {
            if Stop.requested { break }
            let g = (0..<k).map { c -> (Double, [Double], [Double]) in
                var w = 1e-9, m = [Double](repeating: 0, count: p), v = m
                for i in 0..<n { w += R[i, c]; for j in 0..<p { m[j] += R[i, c] * X[i, j] } }
                m = m.map { $0 / w }
                for i in 0..<n { for j in 0..<p { v[j] += R[i, c] * (X[i, j] - m[j]) * (X[i, j] - m[j]) } }
                return (w / Double(n), m, v.map { $0 / w + 1e-3 })
            }
            var ll = 0.0
            for i in 0..<n {
                var s = g.map { c in log(c.0) - 0.5 * (0..<p).reduce(0) { $0 + log(c.2[$1]) + pow(X[i, $1] - c.1[$1], 2) / c.2[$1] } }
                let m = s.max()!
                ll += m + log(s.reduce(0) { $0 + exp($1 - m) })
                s.withUnsafeMutableBufferPointer { softmaxInPlace($0.baseAddress!, k) }
                for c in 0..<k { R[i, c] = s[c] }
            }
            if ll - last < 1e-4 * Double(n) { break }
            last = ll
        }
        l = (0..<n).map { argmax(R.row($0)) }
        return compact(l)
    }

    /// Ward linkage by the nearest-neighbor chain, cut at k clusters.
    static func ward(_ X: Matrix, k: Int) -> [Int] {
        let n = X.rows
        var D = pairwiseSquared(X, X), size = [Double](repeating: 1, count: n), alive = [Bool](repeating: true, count: n)
        var merges = [(Int, Int, Double)](), chain = [Int]()
        while merges.count < n - 1 {
            if chain.isEmpty { chain.append(alive.firstIndex(of: true)!) }
            let a = chain.last!, prev = chain.count > 1 ? chain[chain.count - 2] : -1
            var b = prev, bd = prev >= 0 ? D[a, prev] : Double.infinity
            for j in 0..<n where alive[j] && j != a && D[a, j] < bd { bd = D[a, j]; b = j }
            if b == prev {
                chain.removeLast(2)
                merges.append((a, b, bd))
                let sa = size[a], sb = size[b]
                for j in 0..<n where alive[j] && j != a && j != b {
                    let v = ((sa + size[j]) * D[a, j] + (sb + size[j]) * D[b, j] - size[j] * bd) / (sa + sb + size[j])
                    D[b, j] = v; D[j, b] = v
                }
                alive[a] = false; size[b] = sa + sb
            } else { chain.append(b) }
        }
        var parent = Array(0..<n)
        func root(_ i: Int) -> Int { var r = i; while parent[r] != r { parent[r] = parent[parent[r]]; r = parent[r] }; return r }
        for m in merges.sorted(by: { $0.2 < $1.2 }).prefix(n - k) { parent[root(m.0)] = root(m.1) }
        return compact((0..<n).map(root))
    }

    static func spectral(_ X: Matrix, k: Int, seed: Int) -> [Int] {
        var A = Learners.rbf(X, 1 / Double(max(1, X.cols)))
        let d = (0..<A.rows).map { 1 / max(A.row($0).reduce(0, +), 1e-12).squareRoot() }
        for i in 0..<A.rows { for j in 0..<A.cols { A[i, j] *= d[i] * d[j] } }
        var V = LinAlg.topEigen(A, k, seed: seed).vectors
        for i in 0..<V.rows { let s = max(V.row(i).reduce(0) { $0 + $1 * $1 }.squareRoot(), 1e-12); for j in 0..<V.cols { V[i, j] /= s } }
        return compact(kMeans(V, k: k, seed: seed).labels)
    }

    static func affinity(_ X: Matrix) -> [Int] {
        let n = X.rows
        var S = pairwiseSquared(X, X)
        for i in S.data.indices { S.data[i] = -S.data[i] }
        var off = [Double](); off.reserveCapacity(n * n)
        for i in 0..<n { for j in 0..<n where i != j { off.append(S[i, j]) } }
        // A preference well below the median similarity keeps the number of exemplars readable.
        let pref = Stats.median(off) * max(1, Double(n) / 25)
        for i in 0..<n { S[i, i] = pref - 1e-9 * Double(i) }
        var R = Matrix(rows: n, cols: n), A = R, stable = 0, last = [Int]()
        for _ in 0..<300 {
            if Stop.requested { break }
            for i in 0..<n {
                var m1 = -Double.infinity, m2 = m1, at = -1
                for j in 0..<n { let v = A[i, j] + S[i, j]; if v > m1 { m2 = m1; m1 = v; at = j } else if v > m2 { m2 = v } }
                for j in 0..<n { R[i, j] = 0.7 * R[i, j] + 0.3 * (S[i, j] - (j == at ? m2 : m1)) }
            }
            var s = [Double](repeating: 0, count: n)
            for i in 0..<n { for j in 0..<n where i != j { s[j] += max(0, R[i, j]) } }
            for i in 0..<n { for j in 0..<n {
                let v = i == j ? s[j] : min(0, R[j, j] + s[j] - max(0, R[i, j]))
                A[i, j] = 0.7 * A[i, j] + 0.3 * v
            } }
            let ex = (0..<n).filter { A[$0, $0] + R[$0, $0] > 0 }
            stable = ex == last ? stable + 1 : 0
            last = ex
            if stable >= 20 && !ex.isEmpty { break }
        }
        if last.isEmpty { return [Int](repeating: 0, count: n) }
        return compact((0..<n).map { i in last.contains(i) ? i : last.max { S[i, $0] < S[i, $1] }! })
    }

    static func meanShift(_ X: Matrix) -> Matrix {
        let n = X.rows, p = X.cols, q = max(1, Int(0.3 * Double(n)))
        let D = pairwiseSquared(X, X)
        let h = max(Stats.mean((0..<n).map { D.row($0).sorted()[q - 1].squareRoot() }), 1e-6), h2 = h * h
        var rng = SeededRandom(1)
        let seeds = Array(0..<n).shuffled(using: &rng).prefix(300)
        let list = Array(seeds)
        let modes = parallelMap(list.count) { s -> ([Double], Int) in
            var m = X.row(list[s]), c = 0
            for _ in 0..<100 {
                if Stop.requested { break }
                var a = [Double](repeating: 0, count: p); c = 0
                for i in 0..<n {
                    var d = 0.0
                    for j in 0..<p { let e = X[i, j] - m[j]; d += e * e }
                    if d <= h2 { c += 1; for j in 0..<p { a[j] += X[i, j] } }
                }
                if c == 0 { break }
                let next = a.map { $0 / Double(c) }, move = zip(next, m).reduce(0) { $0 + pow($1.0 - $1.1, 2) }
                m = next
                if move < 1e-6 * h2 { break }
            }
            return (m, c)
        }.sorted { $0.1 > $1.1 }
        var out = Matrix(rows: 0, cols: p)
        for (m, _) in modes {
            let c = Matrix(rows: 1, cols: p, data: m)
            if out.rows == 0 || pairwiseSquared(c, out).data.min()! > h2 { out = out.appendingRows(c) }
        }
        return out
    }

    /// Knee of the sorted k-distance curve, the usual way to choose a DBSCAN radius.
    static func kneeDistance(_ D: Matrix, _ minPts: Int) -> Double {
        let d = (0..<D.rows).map { D.row($0).sorted()[min(minPts, D.cols - 1)].squareRoot() }.sorted()
        let a = d[0], b = d[d.count - 1], n = Double(d.count - 1)
        if b - a < 1e-12 { return max(b, 1e-6) }
        let i = d.indices.max { (Double($0) / n - (d[$0] - a) / (b - a)) < (Double($1) / n - (d[$1] - a) / (b - a)) }!
        return max(d[i], 1e-6)
    }
    static func dbscan(_ D: Matrix, _ eps: Double, _ minPts: Int) -> [Int] {
        let n = D.rows, e2 = eps * eps
        let near = parallelMap(n) { i in (0..<n).filter { D[i, $0] <= e2 } }
        var l = [Int](repeating: -1, count: n), c = 0
        for s in 0..<n where l[s] < 0 && near[s].count >= minPts {
            var queue = [s]; l[s] = c
            while let i = queue.popLast() { for j in near[i] where l[j] < 0 { l[j] = c; if near[j].count >= minPts { queue.append(j) } } }
            c += 1
        }
        return l
    }
    static func optics(_ D: Matrix, _ maxEps: Double, _ minPts: Int) -> [Int] {
        let n = D.rows
        let core = (0..<n).map { D.row($0).sorted()[min(minPts, n - 1)].squareRoot() }
        var reach = [Double](repeating: .infinity, count: n), done = [Bool](repeating: false, count: n), order = [Int]()
        for _ in 0..<n where !Stop.requested {
            var i = -1
            for j in 0..<n where !done[j] && (i < 0 || reach[j] < reach[i]) { i = j }
            done[i] = true; order.append(i)
            if core[i] <= maxEps { for j in 0..<n where !done[j] { let d = max(core[i], D[i, j].squareRoot()); if d <= maxEps && d < reach[j] { reach[j] = d } } }
        }
        let cut = maxEps * 0.75
        var l = [Int](repeating: -1, count: n), c = -1
        for i in order { if reach[i] > cut { if core[i] <= cut { c += 1; l[i] = c } } else if c >= 0 { l[i] = c } }
        let size = Dictionary(grouping: l.filter { $0 >= 0 }) { $0 }.mapValues(\.count)
        return compact(l.map { $0 >= 0 && size[$0]! >= minPts ? $0 : -1 })
    }

    /// One pass of clustering features, then Ward on their centroids.
    static func birch(_ X: Matrix, k: Int) -> [Int] {
        let n = X.rows, p = X.cols
        var radius = 0.5 * Double(max(1, p)).squareRoot() * 0.5
        while true {
            var sums = [Double](), centers = [Double](), counts = [Double](), at = [Int]()
            at.reserveCapacity(n)
            for i in 0..<n {
                if i & 1023 == 0 && Stop.requested { return [Int](repeating: 0, count: n) }
                var b = -1, bd = Double.infinity
                X.data.withUnsafeBufferPointer { xp in centers.withUnsafeBufferPointer { cp in
                    for c in counts.indices where p > 0 { let d = squaredDistance(cp.baseAddress! + c * p, xp.baseAddress! + i * p, p); if d < bd { bd = d; b = c } }
                } }
                if b < 0 || bd > radius * radius { b = counts.count; sums += [Double](repeating: 0, count: p); centers += [Double](repeating: 0, count: p); counts.append(0) }
                counts[b] += 1; at.append(b)
                for j in 0..<p { sums[b * p + j] += X[i, j]; centers[b * p + j] = sums[b * p + j] / counts[b] }
                if counts.count > 1500 { break }
            }
            if counts.count > 1500 { radius *= 1.5; continue }
            if counts.count <= k { if radius < 1e-6 { return compact(at) }; radius *= 0.5; continue }
            let C = Matrix(rows: counts.count, cols: p, data: centers)
            let l = ward(C, k: k)
            return compact(at.map { l[$0] })
        }
    }

    /// Continuous features are cut into quantile levels so that every column is categorical.
    static func kModes(_ X: Matrix, k: Int, seed: Int) -> [Int] {
        let n = X.rows, p = X.cols
        // Every column has at most ten levels, stored row by row.
        let levels = 10
        let byColumn: [[UInt8]] = parallelMap(p) { j -> [UInt8] in
            let c = X.column(j), u = Set(c)
            if u.count <= levels { let o = u.sorted(); return c.map { v in UInt8(o.firstIndex(of: v)!) } }
            let s = c.sorted(), cuts = (1..<6).map { Stats.quantile(sorted: s, Double($0) / 6) }
            return c.map { v -> UInt8 in UInt8(cuts.filter { v > $0 }.count) }
        }
        var codes = [UInt8](repeating: 0, count: n * p)
        for j in 0..<p { for i in 0..<n { codes[i * p + j] = byColumn[j][i] } }
        let runs = parallelMap(6) { [codes] r -> ([Int], Int) in
            var rng = SeededRandom(seed &+ r)
            let first = Array(0..<n).shuffled(using: &rng).prefix(k)
            var modes: [UInt8] = first.flatMap { i in Array(codes[(i * p)..<((i + 1) * p)]) }
            var l = [Int](repeating: -1, count: n), cost = 0
            for _ in 0..<100 {
                if Stop.requested { break }
                cost = 0
                var changed = false, counts = [Int](repeating: 0, count: k * p * levels), size = [Int](repeating: 0, count: k)
                codes.withUnsafeBufferPointer { cp in modes.withUnsafeBufferPointer { mp in counts.withUnsafeMutableBufferPointer { np in
                    for i in 0..<n {
                        let x = cp.baseAddress! + i * p
                        var b = 0, bd = Int.max
                        for c in 0..<k {
                            let m = mp.baseAddress! + c * p
                            var d = 0
                            for j in 0..<p { d += x[j] == m[j] ? 0 : 1 }
                            if d < bd { bd = d; b = c }
                        }
                        cost += bd; size[b] += 1
                        if l[i] != b { l[i] = b; changed = true }
                        for j in 0..<p { np[(b * p + j) * levels + Int(x[j])] += 1 }
                    }
                } } }
                if !changed { break }
                // The most common level wins, and the lowest one on a tie.
                for c in 0..<k where size[c] > 0 { for j in 0..<p {
                    let at = (c * p + j) * levels
                    var top = 0
                    for q in 1..<levels where counts[at + q] > counts[at + top] { top = q }
                    modes[c * p + j] = UInt8(top)
                } }
            }
            return (l, cost)
        }
        return compact(runs.min { $0.1 < $1.1 }!.0)
    }

    /// Silhouette (sampled beyond 2,000 rows), Calinski-Harabasz and Davies-Bouldin.
    public static func scores(_ X: Matrix, _ labels: [Int]) -> Scores {
        let used = labels.indices.filter { labels[$0] >= 0 }
        let Y = X.selectRows(used), l = used.map { labels[$0] }, (C, ids) = centers(Y, l), k = ids.count, n = Y.rows
        guard k > 1, n > k else { return ["Silhouette": .nan, "Calinski-Harabasz": .nan, "Davies-Bouldin": .nan] }
        let at = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($1, $0) })
        let all = Matrix(rows: 1, cols: Y.cols, data: Y.columnMeans)
        var size = [Double](repeating: 0, count: k), within = 0.0, spread = size
        let D = pairwiseSquared(Y, C)
        for i in 0..<n { let c = at[l[i]]!; size[c] += 1; within += D[i, c]; spread[c] += D[i, c].squareRoot() }
        let toAll = pairwiseSquared(C, all).data, between = (0..<k).reduce(0) { $0 + size[$1] * toAll[$1] }
        let CC = pairwiseSquared(C, C)
        var db = 0.0
        for i in 0..<k {
            var worst = 0.0
            for j in 0..<k where j != i { worst = max(worst, (spread[i] / size[i] + spread[j] / size[j]) / max(CC[i, j].squareRoot(), 1e-12)) }
            db += worst / Double(k)
        }
        return ["Silhouette": Stats.mean(silhouettes(Y, l).map(\.value)), "Calinski-Harabasz": between / Double(k - 1) / max(within / Double(n - k), 1e-12), "Davies-Bouldin": db]
    }
    public static func silhouettes(_ X: Matrix, _ labels: [Int], limit: Int = 2000) -> [(cluster: Int, value: Double)] {
        var rng = SeededRandom(3)
        var idx = labels.indices.filter { labels[$0] >= 0 }
        if idx.count > limit { idx = Array(idx.shuffled(using: &rng).prefix(limit)) }
        let S = X.selectRows(idx), l = idx.map { labels[$0] }, ids = Array(Set(l)).sorted()
        let at = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($1, $0) }), c = l.map { at[$0]! }
        var size = [Double](repeating: 0, count: ids.count)
        for v in c { size[v] += 1 }
        return parallelMap(S.rows) { i in
            var sum = [Double](repeating: 0, count: ids.count)
            for j in 0..<S.rows where j != i {
                var d = 0.0
                for q in 0..<S.cols { let e = S[i, q] - S[j, q]; d += e * e }
                sum[c[j]] += d.squareRoot()
            }
            if size[c[i]] < 2 || ids.count < 2 { return (l[i], 0) }
            let a = sum[c[i]] / (size[c[i]] - 1), b = ids.indices.filter { $0 != c[i] }.map { sum[$0] / size[$0] }.min()!
            return (l[i], (b - a) / max(a, b, 1e-12))
        }
    }
}
