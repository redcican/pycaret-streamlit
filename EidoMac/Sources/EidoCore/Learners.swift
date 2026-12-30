import Foundation

enum Learners {
    // MARK: Least squares family. X and y arrive standardized.

    static func linear(_ coef: [Double], _ intercept: Double) -> FittedModel {
        .linear(LinearModel(coef: Matrix(rows: coef.count, cols: 1, data: coef), intercept: [intercept], link: .identity))
    }
    static func ridgeSolve(_ X: Matrix, _ Y: Matrix, alpha: Double, w: [Double]? = nil) -> (Matrix, [Double]) {
        let n = X.rows, p = X.cols, K = Y.cols
        let sw = w ?? [Double](repeating: 1, count: n), total = sw.reduce(0, +)
        var mx = [Double](repeating: 0, count: p), my = [Double](repeating: 0, count: K)
        for i in 0..<n {
            for j in 0..<p { mx[j] += sw[i] * X[i, j] / total }
            for k in 0..<K { my[k] += sw[i] * Y[i, k] / total }
        }
        var A = X, B = Y
        for i in 0..<n {
            let s = sw[i].squareRoot()
            for j in 0..<p { A[i, j] = s * (X[i, j] - mx[j]) }
            for k in 0..<K { B[i, k] = s * (Y[i, k] - my[k]) }
        }
        let coef: Matrix
        if p <= n || alpha == 0 {
            let t = A.transposed
            var G = t.times(A)
            for j in 0..<p { G[j, j] += alpha }
            coef = LinAlg.solveSPD(G, t.times(B))
        } else {
            var G = A.times(A.transposed)
            for i in 0..<n { G[i, i] += alpha }
            coef = A.transposed.times(LinAlg.solveSPD(G, B))
        }
        let b = (0..<K).map { k in my[k] - (0..<p).reduce(0) { $0 + mx[$1] * coef[$1, k] } }
        return (coef, b)
    }
    static func column(_ y: [Double]) -> Matrix { Matrix(rows: y.count, cols: 1, data: y) }

    static func elasticNet(_ X: Matrix, _ y: [Double], alpha: Double, l1: Double) -> [Double] {
        let n = Double(X.rows), p = X.cols
        let t = X.transposed, G = t.times(X), c = t.times(column(y)).data
        var b = [Double](repeating: 0, count: p), Gb = b
        for _ in 0..<1000 {
            if Stop.requested { break }
            var change = 0.0
            for j in 0..<p {
                let gjj = G[j, j] / n
                if gjj < 1e-14 { continue }
                let r = (c[j] - Gb[j]) / n + gjj * b[j]
                let s = r > alpha * l1 ? r - alpha * l1 : (r < -alpha * l1 ? r + alpha * l1 : 0)
                let v = s / (gjj + alpha * (1 - l1)), d = v - b[j]
                if d != 0 { for k in 0..<p { Gb[k] += d * G[j, k] }; b[j] = v; change = max(change, abs(d)) }
            }
            if change < 1e-7 { break }
        }
        return b
    }

    /// Least angle regression, with the lasso modification when `lasso` is set.
    static func leastAngle(_ X: Matrix, _ y: [Double], maxFeatures: Int, alpha: Double, lasso: Bool) -> [Double] {
        let p = X.cols, n = Double(X.rows)
        let G = X.transposed.times(X), Xy = X.transposed.times(column(y)).data
        var b = [Double](repeating: 0, count: p), active = [Int](), blocked = Set<Int>(), dropped = -1
        for _ in 0..<(8 * max(p, 1)) {
            let c = (0..<p).map { j in Xy[j] - active.reduce(0) { $0 + G[j, $1] * b[$1] } }
            let C = (active.isEmpty ? (0..<p).filter { !blocked.contains($0) } : active).map { abs(c[$0]) }.max() ?? 0
            if C / n <= max(alpha, 1e-10) { break }
            if dropped < 0 && active.count < min(maxFeatures, X.rows - 1) {
                let free = (0..<p).filter { !active.contains($0) && !blocked.contains($0) }
                if let j = free.max(by: { abs(c[$0]) < abs(c[$1]) }), abs(c[j]) >= C * (1 - 1e-7) || active.isEmpty { active.append(j) }
            }
            dropped = -1
            if active.isEmpty { break }
            let sub = Matrix(rows: active.count, cols: active.count, data: active.flatMap { i in active.map { G[i, $0] } })
            let s = active.map { c[$0] >= 0 ? 1.0 : -1.0 }
            guard LinAlg.cholesky(sub) != nil else { blocked.insert(active.removeLast()); continue }
            let d = LinAlg.solveSPD(sub, column(s)).data
            // Moving by gamma * d lowers every active correlation by gamma.
            var gamma = C - alpha * n
            let atCap = active.count >= min(maxFeatures, X.rows - 1)
            if !(atCap && !lasso) {
                for j in 0..<p where !active.contains(j) && !blocked.contains(j) {
                    let a = active.indices.reduce(0) { $0 + G[j, active[$1]] * d[$1] }
                    for g in [(C - c[j]) / (1 - a), (C + c[j]) / (1 + a)] where g > 1e-10 && g < gamma { gamma = g }
                }
            }
            if lasso { for (i, j) in active.enumerated() where b[j] != 0 {
                let g = -b[j] / d[i]
                if g > 1e-12 && g < gamma { gamma = g; dropped = i }
            } }
            for (i, j) in active.enumerated() { b[j] += gamma * d[i] }
            if dropped >= 0 { b[active[dropped]] = 0; active.remove(at: dropped) }
            if gamma >= C - alpha * n - 1e-12 { break }
        }
        return b
    }

    static func matchingPursuit(_ X: Matrix, _ y: [Double], features: Int) -> [Double] {
        let p = X.cols
        let G = X.transposed.times(X), Xy = X.transposed.times(column(y)).data
        var active = [Int](), b = [Double](repeating: 0, count: p)
        for _ in 0..<min(features, p, X.rows) {
            let c = (0..<p).map { j in active.contains(j) ? 0 : abs(Xy[j] - active.reduce(0) { $0 + G[j, $1] * b[$1] }) }
            let j = argmax(c)
            if c[j] < 1e-10 { break }
            active.append(j)
            let sub = Matrix(rows: active.count, cols: active.count, data: active.flatMap { i in active.map { G[i, $0] } })
            let s = LinAlg.solveSPD(sub, column(active.map { Xy[$0] })).data
            for (i, j) in active.enumerated() { b[j] = s[i] }
        }
        return b
    }

    /// Evidence maximization. `perFeature` gives automatic relevance determination.
    static func bayesianRidge(_ X: Matrix, _ y: [Double], perFeature: Bool) -> [Double] {
        let n = X.rows, p = X.cols
        let G = X.transposed.times(X), Xy = X.transposed.times(column(y))
        var alpha = 1 / max(1e-9, y.reduce(0) { $0 + $1 * $1 } / Double(n)), lambda = [Double](repeating: 1, count: p)
        var b = [Double](repeating: 0, count: p)
        for _ in 0..<100 {
            var A = G
            for i in A.data.indices { A.data[i] *= alpha }
            for j in 0..<p { A[j, j] += lambda[j] }
            let S = LinAlg.solveSPD(A, LinAlg.identity(p))
            let nb = S.times(Xy).data.map { $0 * alpha }
            let sse = { () -> Double in
                let f = X.times(column(nb)).data
                return y.indices.reduce(0) { $0 + (y[$1] - f[$1]) * (y[$1] - f[$1]) }
            }()
            let g = (0..<p).map { 1 - lambda[$0] * S[$0, $0] }
            if perFeature { for j in 0..<p { lambda[j] = min(1e8, (max(g[j], 0) + 2e-6) / (nb[j] * nb[j] + 2e-6)) } }
            else { let l = (g.reduce(0, +) + 2e-6) / (nb.reduce(0) { $0 + $1 * $1 } + 2e-6); lambda = [Double](repeating: l, count: p) }
            alpha = (Double(n) - g.reduce(0, +) + 2e-6) / (sse + 2e-6)
            let change = zip(b, nb).reduce(0) { $0 + abs($1.0 - $1.1) }
            b = nb
            if change < 1e-4 { break }
        }
        return perFeature ? b.indices.map { lambda[$0] > 1e4 ? 0 : b[$0] } : b
    }

    static func huber(_ X: Matrix, _ y: [Double], epsilon: Double, alpha: Double) -> FittedModel {
        var w = [Double](repeating: 1, count: y.count), out = (Matrix(rows: X.cols, cols: 1), [0.0])
        for _ in 0..<50 {
            let next = ridgeSolve(X, column(y), alpha: alpha, w: w)
            let f = X.times(next.0).data
            let r = y.indices.map { abs(y[$0] - f[$0] - next.1[0]) }
            let s = max(Stats.median(r) / 0.6745, 1e-9)
            w = r.map { $0 <= epsilon * s ? 1 : epsilon * s / $0 }
            let d = zip(next.0.data, out.0.data).map { abs($0 - $1) }.max() ?? 0
            out = next
            if d < 1e-7 { break }
        }
        return linear(out.0.data, out.1[0])
    }

    static func ransac(_ X: Matrix, _ y: [Double], trials: Int, seed: Int) -> FittedModel {
        let n = X.rows, m = min(n, X.cols + 1)
        let med = Stats.median(y), threshold = max(Stats.median(y.map { abs($0 - med) }), 1e-9)
        func inliers(_ idx: [Int], alpha: Double) -> [Int] {
            let (c, b) = ridgeSolve(X.selectRows(idx), column(idx.map { y[$0] }), alpha: alpha)
            let f = X.times(c).data
            return (0..<n).filter { abs(y[$0] - f[$0] - b[0]) <= threshold }
        }
        let runs = parallelMap(trials) { t -> [Int] in
            var rng = SeededRandom(seed &+ t &* 31)
            return inliers(Array(Array(0..<n).shuffled(using: &rng).prefix(m)), alpha: 1e-6)
        }
        var best = runs.max { $0.count < $1.count } ?? []
        // Local optimization (LO-RANSAC): a minimal sample fits its own noise, so refit on the consensus set while it grows.
        // The set can leave out the only rows where a feature varies. The ridge term keeps that feature's coefficient from exploding.
        let ridge = 1.0
        while best.count > m {
            let next = inliers(best, alpha: ridge)
            if next.count <= best.count { break }
            best = next
        }
        let use = best.count > m ? best : Array(0..<n)
        let (c, b) = ridgeSolve(X.selectRows(use), column(use.map { y[$0] }), alpha: ridge)
        return linear(c.data, b[0])
    }

    /// Spatial median of least-squares fits on random subsets.
    static func theilSen(_ X: Matrix, _ y: [Double], subsets: Int, seed: Int) -> FittedModel {
        let n = X.rows, p = X.cols, m = min(n, max(p + 1, min(n, 3 * (p + 1))))
        let fits = parallelMap(subsets) { t -> [Double] in
            var rng = SeededRandom(seed &+ t &* 17)
            let idx = Array(Array(0..<n).shuffled(using: &rng).prefix(m))
            let (c, b) = ridgeSolve(X.selectRows(idx), column(idx.map { y[$0] }), alpha: 1e-3)
            return c.data + b
        }
        var med = (0...p).map { j in Stats.median(fits.map { $0[j] }) }
        for _ in 0..<100 {
            var s = 0.0, acc = [Double](repeating: 0, count: p + 1)
            for f in fits {
                let d = max(zip(f, med).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }.squareRoot(), 1e-10)
                s += 1 / d
                for j in 0...p { acc[j] += f[j] / d }
            }
            let next = acc.map { $0 / s }
            let move = zip(next, med).map { abs($0 - $1) }.max() ?? 0
            med = next
            if move < 1e-8 { break }
        }
        return linear(Array(med.prefix(p)), med[p])
    }

    static func passiveAggressive(_ X: Matrix, _ y: [Double], C: Double, epsilon: Double, seed: Int) -> FittedModel {
        var rng = SeededRandom(seed)
        let p = X.cols
        var w = [Double](repeating: 0, count: p), b = 0.0, aw = w, ab = 0.0, steps = 0.0
        for epoch in 0..<60 {
            if Stop.requested { break }
            for i in Array(0..<X.rows).shuffled(using: &rng) {
                var f = b, q = 1.0
                for j in 0..<p { f += w[j] * X[i, j]; q += X[i, j] * X[i, j] }
                let loss = abs(y[i] - f) - epsilon
                if loss > 0 {
                    let t = min(C, loss / q) * (y[i] > f ? 1 : -1)
                    for j in 0..<p { w[j] += t * X[i, j] }
                    b += t
                }
                if epoch >= 10 { for j in 0..<p { aw[j] += w[j] }; ab += b; steps += 1 }
            }
        }
        return linear(aw.map { $0 / max(1, steps) }, ab / max(1, steps))
    }

    // MARK: Linear classifiers

    static func logistic(_ X: Matrix, _ y: [Double], classes: Int, C: Double, w: [Double]?) -> FittedModel {
        let n = X.rows, p = X.cols, K = classes == 2 ? 1 : classes
        let sw = w ?? [Double](repeating: 1, count: n), lambda = 1 / (C * Double(n))
        let Xt = X.transposed
        let theta = lbfgs([Double](repeating: 0, count: (p + 1) * K)) { th in
            let coef = Matrix(rows: p, cols: K, data: Array(th[0..<(p * K)]))
            var F = X.times(coef), loss = 0.0
            for i in 0..<n {
                if K == 1 {
                    let z = F[i, 0] + th[p], s = y[i] > 0.5 ? 1.0 : 0.0
                    loss += sw[i] * (max(z, 0) - z * s + log1p(exp(-abs(z))))
                    F[i, 0] = sw[i] * (sigmoid(z) - s)
                } else {
                    var r = (0..<K).map { F[i, $0] + th[p * K + $0] }
                    r.withUnsafeMutableBufferPointer { softmaxInPlace($0.baseAddress!, K) }
                    let c = Int(y[i])
                    loss -= sw[i] * log(max(r[c], 1e-300))
                    for k in 0..<K { F[i, k] = sw[i] * (r[k] - (k == c ? 1 : 0)) }
                }
            }
            var g = Xt.times(F).data
            for k in 0..<K { g.append((0..<n).reduce(0) { $0 + F[$1, k] }) }
            let s = 1 / Double(n)
            for i in g.indices { g[i] *= s }
            var reg = 0.0
            for i in 0..<(p * K) { reg += th[i] * th[i]; g[i] += lambda * th[i] }
            return (loss * s + 0.5 * lambda * reg, g)
        }
        return .linear(LinearModel(coef: Matrix(rows: p, cols: K, data: Array(theta[0..<(p * K)])),
                                   intercept: Array(theta[(p * K)...]), link: K == 1 ? .sigmoid : .softmax))
    }

    static func ridgeClassifier(_ X: Matrix, _ y: [Double], classes: Int, alpha: Double) -> FittedModel {
        var Y = Matrix(rows: X.rows, cols: classes, repeating: -1)
        for i in 0..<X.rows { Y[i, Int(y[i])] = 1 }
        var (c, b) = ridgeSolve(X, Y, alpha: alpha)
        // Sharpen the +-1 regression scores into usable probabilities.
        for i in c.data.indices { c.data[i] *= 2 }
        b = b.map { $0 * 2 }
        return .linear(LinearModel(coef: c, intercept: b, link: .softmax))
    }

    static func gaussians(_ X: Matrix, _ y: [Double], classes: Int) -> (prior: [Double], means: Matrix, rows: [[Int]]) {
        var rows = [[Int]](repeating: [], count: classes)
        for i in y.indices { rows[Int(y[i])].append(i) }
        var m = Matrix(rows: classes, cols: X.cols)
        for c in 0..<classes where !rows[c].isEmpty { let v = X.selectRows(rows[c]).columnMeans; for j in 0..<X.cols { m[c, j] = v[j] } }
        return (rows.map { max(Double($0.count), 1e-3) / Double(y.count) }, m, rows)
    }
    static func covariance(_ X: Matrix, _ rows: [Int], _ mean: [Double]) -> Matrix {
        var A = X.selectRows(rows)
        for i in 0..<A.rows { for j in 0..<A.cols { A[i, j] -= mean[j] } }
        return A.transposed.times(A)
    }
    static func lda(_ X: Matrix, _ y: [Double], classes: Int, shrinkage: Double) -> FittedModel {
        let g = gaussians(X, y, classes: classes), p = X.cols
        var S = Matrix(rows: p, cols: p)
        for c in 0..<classes { let v = covariance(X, g.rows[c], g.means.row(c)); for i in S.data.indices { S.data[i] += v.data[i] } }
        shrink(&S, by: 1 / Double(max(1, X.rows - classes)), shrinkage)
        let W = LinAlg.solveSPD(S, g.means.transposed)
        let b = (0..<classes).map { c in log(g.prior[c]) - 0.5 * (0..<p).reduce(0) { $0 + g.means[c, $1] * W[$1, c] } }
        return .linear(LinearModel(coef: W, intercept: b, link: .softmax))
    }
    static func shrink(_ S: inout Matrix, by f: Double, _ shrinkage: Double) {
        for i in S.data.indices { S.data[i] *= f }
        var t = 0.0
        for j in 0..<S.rows { t += S[j, j] }
        t /= Double(max(1, S.rows))
        for i in S.data.indices { S.data[i] *= 1 - shrinkage }
        for j in 0..<S.rows { S[j, j] += shrinkage * t + 1e-9 }
    }
    static func qda(_ X: Matrix, _ y: [Double], classes: Int, shrinkage: Double) -> FittedModel {
        let g = gaussians(X, y, classes: classes)
        var prec = [Matrix](), det = [Double]()
        for c in 0..<classes {
            var S = covariance(X, g.rows[c], g.means.row(c))
            shrink(&S, by: 1 / Double(max(1, g.rows[c].count - 1)), shrinkage)
            var l = LinAlg.cholesky(S)
            while l == nil { for j in 0..<S.rows { S[j, j] += 1e-3 }; l = LinAlg.cholesky(S) }
            prec.append(LinAlg.solve(cholesky: l!, LinAlg.identity(S.rows)))
            det.append((0..<S.rows).reduce(0) { $0 + 2 * log(l![$1, $1]) })
        }
        return .gaussian(GaussianModel(prior: g.prior, means: g.means, variances: Matrix(rows: 0, cols: 0), precisions: prec, logDet: det))
    }
    static func naiveBayes(_ X: Matrix, _ y: [Double], classes: Int, smoothing: Double) -> FittedModel {
        let g = gaussians(X, y, classes: classes)
        let m = X.columnMeans
        let largest = (0..<X.cols).map { j in (0..<X.rows).reduce(0) { $0 + pow(X[$1, j] - m[j], 2) } / Double(X.rows) }.max() ?? 1
        var v = Matrix(rows: classes, cols: X.cols, repeating: smoothing * largest + 1e-12)
        var det = [Double](repeating: 0, count: classes)
        for c in 0..<classes {
            for i in g.rows[c] { for j in 0..<X.cols { v[c, j] += pow(X[i, j] - g.means[c, j], 2) / Double(g.rows[c].count) } }
            for j in 0..<X.cols { det[c] += log(v[c, j]) }
        }
        return .gaussian(GaussianModel(prior: g.prior, means: g.means, variances: v, precisions: [], logDet: det))
    }

    // MARK: Margin and kernel machines

    static func platt(_ f: [Double], _ y: [Double]) -> [Double] {
        let pos = y.reduce(0, +), neg = Double(y.count) - pos
        let hi = (pos + 1) / (pos + 2), lo = 1 / (neg + 2)
        // On rare classes the scores hardly vary, and the search stopped before it found their direction. Equal spread fixes that.
        let mid = Stats.mean(f), spread = max(Stats.std(f), 1e-12), f = f.map { ($0 - mid) / spread }
        let r = lbfgs([1, 0], iterations: 100) { t in
            var L = 0.0, a = 0.0, b = 0.0
            for i in f.indices {
                let z = t[0] * f[i] + t[1], s = y[i] > 0.5 ? hi : lo
                L += max(z, 0) - z * s + log1p(exp(-abs(z)))
                let d = sigmoid(z) - s
                a += d * f[i]; b += d
            }
            let n = Double(f.count)
            return (L / n, [a / n, b / n])
        }
        return [r[0] / spread, r[1] - r[0] * mid / spread]
    }

    /// Dual coordinate descent. epsilon < 0 selects hinge classification with y in {-1, 1}, otherwise epsilon regression.
    static func dualDescent(_ Q: Matrix, _ y: [Double], C: Double, epsilon: Double, seed: Int) -> [Double] {
        let n = Q.rows
        var rng = SeededRandom(seed)
        var a = [Double](repeating: 0, count: n), f = a
        for _ in 0..<200 {
            if Stop.requested { break }
            var change = 0.0
            for i in Array(0..<n).shuffled(using: &rng) {
                let q = max(Q[i, i], 1e-12), old = a[i]
                var v: Double
                if epsilon < 0 {
                    v = old + (y[i] - f[i]) / q
                    v = y[i] > 0 ? min(C, max(0, v)) : max(-C, min(0, v))
                } else {
                    let r = y[i] - f[i] + q * old
                    v = (r > epsilon ? r - epsilon : (r < -epsilon ? r + epsilon : 0)) / q
                    v = min(C, max(-C, v))
                }
                let d = v - old
                if abs(d) > 1e-12 {
                    a[i] = v
                    Q.data.withUnsafeBufferPointer { qp in f.withUnsafeMutableBufferPointer { f in let row = qp.baseAddress! + i * n; for k in 0..<n { f[k] += d * row[k] } } }
                    change = max(change, abs(d))
                }
            }
            if change < 1e-4 * C { break }
        }
        return a
    }
    static func defaultGamma(_ X: Matrix, _ factor: Double) -> Double {
        let m = X.columnMeans
        var v = 0.0
        for i in 0..<X.rows { for j in 0..<X.cols { v += pow(X[i, j] - m[j], 2) } }
        v /= Double(max(1, X.rows * X.cols))
        return factor / (Double(max(1, X.cols)) * max(v, 1e-9))
    }
    static func rbf(_ X: Matrix, _ gamma: Double) -> Matrix {
        var k = pairwiseSquared(X, X)
        let n = k.rows, w = k.cols
        k.data.withUnsafeMutableBufferPointer { d in
            guard let d = d.baseAddress else { return }
            DispatchQueue.concurrentPerform(iterations: n) { i in let r = d + i * w; for j in 0..<w { r[j] = exp(-gamma * r[j]) } }
        }
        return k
    }
    static func supportVector(_ X: Matrix, _ y: [Double], _ obj: Objective, C: Double, gammaFactor: Double, epsilon: Double, seed: Int) -> FittedModel {
        let gamma = defaultGamma(X, gammaFactor)
        var Q = rbf(X, gamma)
        Q.data.withUnsafeMutableBufferPointer { for i in $0.indices { $0[i] += 1 } }      // the constant kernel term is the bias
        guard case .classification(let classes) = obj else {
            let a = dualDescent(Q, y, C: C, epsilon: epsilon, seed: seed)
            return compact(X, column(a), [a.reduce(0, +)], gamma, [], .identity)
        }
        let heads = classes == 2 ? [1] : Array(0..<classes)
        let fits = parallelMap(heads.count) { h -> ([Double], [Double]) in
            let s = y.map { Int($0) == heads[h] ? 1.0 : -1.0 }
            let a = dualDescent(Q, s, C: C, epsilon: -1, seed: seed)
            return (a, platt(Q.times(column(a)).data, s.map { $0 > 0 ? 1 : 0 }))
        }
        return compact(X, Matrix(columns: fits.map { $0.0 }, rows: X.rows), fits.map { $0.0.reduce(0, +) }, gamma,
                       fits.map { $0.1 }, classes == 2 ? .sigmoid : .oneVsRest)
    }
    /// Keeps only rows with a non-zero dual coefficient.
    static func compact(_ X: Matrix, _ dual: Matrix, _ b: [Double], _ gamma: Double, _ platt: [[Double]], _ link: Link) -> FittedModel {
        let keep = (0..<X.rows).filter { i in (0..<dual.cols).contains { abs(dual[i, $0]) > 1e-12 } }
        return .kernel(KernelModel(support: X.selectRows(keep), dual: dual.selectRows(keep), intercept: b, gamma: gamma, platt: platt, link: link))
    }
    static func linearSVM(_ X: Matrix, _ y: [Double], classes: Int, C: Double, seed: Int) -> FittedModel {
        let heads = classes == 2 ? [1] : Array(0..<classes), n = X.rows, p = X.cols
        let fits = parallelMap(heads.count) { h -> [Double] in
            var rng = SeededRandom(seed &+ h)
            let s = y.map { Int($0) == heads[h] ? 1.0 : -1.0 }
            var w = [Double](repeating: 0, count: p + 1), a = [Double](repeating: 0, count: n)
            let q = (0..<n).map { i in 1 + (0..<p).reduce(0) { $0 + X[i, $1] * X[i, $1] } }
            for _ in 0..<100 {
                if Stop.requested { break }
                var change = 0.0
                for i in Array(0..<n).shuffled(using: &rng) {
                    var f = w[p]
                    for j in 0..<p { f += w[j] * X[i, j] }
                    let v = min(C, max(0, a[i] + (1 - s[i] * f) / q[i])), d = (v - a[i]) * s[i]
                    if abs(d) > 1e-12 { a[i] = v; for j in 0..<p { w[j] += d * X[i, j] }; w[p] += d; change = max(change, abs(d)) }
                }
                if change < 1e-4 { break }
            }
            let f = (0..<n).map { i in w[p] + (0..<p).reduce(0) { $0 + w[$1] * X[i, $1] } }
            let pl = platt(f, s.map { $0 > 0 ? 1 : 0 })
            return w.enumerated().map { $0.offset == p ? $0.element * pl[0] + pl[1] : $0.element * pl[0] }
        }
        return .linear(LinearModel(coef: Matrix(columns: fits.map { Array($0.prefix(p)) }, rows: p), intercept: fits.map { $0[p] },
                                   link: classes == 2 ? .sigmoid : .oneVsRest))
    }
    static func kernelRidge(_ X: Matrix, _ y: [Double], alpha: Double, gammaFactor: Double) -> FittedModel {
        let gamma = defaultGamma(X, gammaFactor), m = Stats.mean(y)
        var K = rbf(X, gamma)
        for i in 0..<X.rows { K[i, i] += alpha }
        return .kernel(KernelModel(support: X, dual: LinAlg.solveSPD(K, column(y.map { $0 - m })), intercept: [m], gamma: gamma, platt: [], link: .identity))
    }
    /// Laplace approximation, one versus rest.
    static func gaussianProcess(_ X: Matrix, _ y: [Double], classes: Int, gammaFactor: Double, variance: Double) -> FittedModel {
        let gamma = defaultGamma(X, gammaFactor), n = X.rows
        var K = rbf(X, gamma)
        K.data.withUnsafeMutableBufferPointer { for i in $0.indices { $0[i] *= variance } }
        let heads = classes == 2 ? [1] : Array(0..<classes)
        let duals = parallelMap(heads.count) { h -> [Double] in
            let t = y.map { Int($0) == heads[h] ? 1.0 : 0.0 }
            var f = [Double](repeating: 0, count: n), a = f
            for _ in 0..<25 {
                if Stop.requested { break }
                let p = f.map { sigmoid($0) }, s = p.map { max($0 * (1 - $0), 1e-10).squareRoot() }
                var B = K
                B.data.withUnsafeMutableBufferPointer { b in s.withUnsafeBufferPointer { s in for i in 0..<n { let u = s[i]; for j in 0..<n { b[i * n + j] *= u * s[j] }; b[i * n + i] += 1 } } }
                let b = (0..<n).map { s[$0] * s[$0] * f[$0] + t[$0] - p[$0] }
                let Kb = K.times(column(b)).data
                let z = LinAlg.solveSPD(B, column((0..<n).map { s[$0] * Kb[$0] })).data
                a = (0..<n).map { b[$0] - s[$0] * z[$0] }
                let nf = K.times(column(a)).data
                let move = zip(f, nf).map { abs($0 - $1) }.max() ?? 0
                f = nf
                if move < 1e-5 { break }
            }
            return a.map { $0 * variance }
        }
        return .kernel(KernelModel(support: X, dual: Matrix(columns: duals, rows: n), intercept: [Double](repeating: 0, count: heads.count),
                                   gamma: gamma, platt: [], link: classes == 2 ? .sigmoid : .oneVsRest))
    }

    // MARK: Neural network

    static func perceptron(_ X: Matrix, _ y: [Double], _ obj: Objective, hidden: [Int], alpha: Double, rate: Double, epochs: Int, seed: Int) -> FittedModel {
        var rng = SeededRandom(seed)
        let K = obj.outputs, n = X.rows, batch = min(200, max(16, n / 10), n)
        var net = DenseNetwork(sizes: [X.cols] + hidden + [K], rng: &rng)
        var best = Double.infinity, stale = 0
        for _ in 0..<epochs {
            if Stop.requested { break }
            let order = Array(0..<n).shuffled(using: &rng)
            var total = 0.0
            for s in stride(from: 0, to: n, by: batch) {
                let idx = Array(order[s..<min(n, s + batch)]), m = Double(idx.count)
                let acts = net.forward(X.selectRows(idx))
                var g = acts.last!
                if obj.isClassification { g = applyLink(g, .softmax) }
                for (r, i) in idx.enumerated() {
                    if obj.isClassification {
                        total -= log(max(g[r, Int(y[i])], 1e-300)); g[r, Int(y[i])] -= 1
                    } else { let d = g[r, 0] - y[i]; total += 0.5 * d * d; g[r, 0] = d }
                    for k in 0..<K { g[r, k] /= m }
                }
                net.adam(net.backward(acts, g, inputs: false), rate: rate, decay: alpha / m)
            }
            total /= Double(n)
            if total < best - 1e-4 { best = total; stale = 0 } else { stale += 1; if stale >= 15 { break } }
        }
        net.freeze()
        return .network(net, link: LinkBox(link: obj.isClassification ? .softmax : .identity))
    }
}
