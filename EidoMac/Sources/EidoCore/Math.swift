import Foundation
#if canImport(Accelerate)
import Accelerate
#endif

public struct EidoError: LocalizedError, Sendable {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var errorDescription: String? { message }
}

/// Deterministic, fast generator so every run is reproducible from its seed.
public struct SeededRandom: RandomNumberGenerator, Sendable {
    private var state: UInt64
    public init(_ seed: Int) { state = UInt64(bitPattern: Int64(seed)) &+ 0x9E3779B97F4A7C15 }
    public mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
    public mutating func uniform() -> Double { Double(next() >> 11) / 9007199254740992.0 }
    public mutating func int(_ n: Int) -> Int { Int(next() % UInt64(max(1, n))) }
    public mutating func normal() -> Double {
        let u = max(uniform(), 1e-300)
        return (-2 * log(u)).squareRoot() * cos(2 * .pi * uniform())
    }
}

/// Dense row-major matrix.
public struct Matrix: Codable, Sendable, Equatable {
    public var rows: Int
    public var cols: Int
    public var data: [Double]

    public init(rows: Int, cols: Int, repeating v: Double = 0) {
        self.rows = rows; self.cols = cols
        data = [Double](repeating: v, count: rows * cols)
    }
    public init(rows: Int, cols: Int, data: [Double]) {
        precondition(data.count == rows * cols)
        self.rows = rows; self.cols = cols; self.data = data
    }
    public init(columns: [[Double]], rows: Int) {
        self.init(rows: rows, cols: columns.count)
        let p = cols
        data.withUnsafeMutableBufferPointer { d in
            // Blocks of rows keep the part being written in the cache.
            for lo in stride(from: 0, to: rows, by: 512) {
                for (j, c) in columns.enumerated() { c.withUnsafeBufferPointer { c in for i in lo..<min(rows, lo + 512) { d[i * p + j] = c[i] } } }
            }
        }
    }
    public subscript(_ i: Int, _ j: Int) -> Double {
        @inline(__always) get { data[i * cols + j] }
        @inline(__always) set { data[i * cols + j] = newValue }
    }
    public func row(_ i: Int) -> [Double] { Array(data[(i * cols)..<((i + 1) * cols)]) }
    public func column(_ j: Int) -> [Double] {
        [Double](unsafeUninitializedCapacity: rows) { out, count in
            data.withUnsafeBufferPointer { d in for i in 0..<rows { (out.baseAddress! + i).initialize(to: d[i * cols + j]) } }
            count = rows
        }
    }

    public func selectRows(_ idx: [Int]) -> Matrix {
        var out = [Double](); out.reserveCapacity(idx.count * cols)
        for i in idx { out.append(contentsOf: data[(i * cols)..<((i + 1) * cols)]) }
        return Matrix(rows: idx.count, cols: cols, data: out)
    }
    public func selectCols(_ idx: [Int]) -> Matrix {
        var m = Matrix(rows: rows, cols: idx.count)
        let n = idx.count
        m.data.withUnsafeMutableBufferPointer { o in data.withUnsafeBufferPointer { d in idx.withUnsafeBufferPointer { idx in
            for i in 0..<rows { for k in 0..<n { o[i * n + k] = d[i * cols + idx[k]] } }
        } } }
        return m
    }
    public func appendingColumns(_ o: Matrix) -> Matrix {
        if o.cols == 0 { return self }
        var out = [Double](); out.reserveCapacity(rows * (cols + o.cols))
        for i in 0..<rows {
            out.append(contentsOf: data[(i * cols)..<((i + 1) * cols)])
            out.append(contentsOf: o.data[(i * o.cols)..<((i + 1) * o.cols)])
        }
        return Matrix(rows: rows, cols: cols + o.cols, data: out)
    }
    public func appendingRows(_ o: Matrix) -> Matrix {
        Matrix(rows: rows + o.rows, cols: cols, data: data + o.data)
    }
    public var transposed: Matrix {
        var t = Matrix(rows: cols, cols: rows)
        t.data.withUnsafeMutableBufferPointer { o in data.withUnsafeBufferPointer { d in
            for a in stride(from: 0, to: rows, by: 64) { for b in stride(from: 0, to: cols, by: 64) {
                for i in a..<min(rows, a + 64) { for j in b..<min(cols, b + 64) { o[j * rows + i] = d[i * cols + j] } }
            } }
        } }
        return t
    }
    public func times(_ b: Matrix) -> Matrix {
        precondition(cols == b.rows)
        var c = Matrix(rows: rows, cols: b.cols)
        if rows == 0 || cols == 0 || b.cols == 0 { return c }
        #if canImport(Accelerate)
        vDSP_mmulD(data, 1, b.data, 1, &c.data, 1, vDSP_Length(rows), vDSP_Length(b.cols), vDSP_Length(cols))
        #else
        for i in 0..<rows { for k in 0..<cols {
            let v = data[i * cols + k]
            if v != 0 { for j in 0..<b.cols { c.data[i * b.cols + j] += v * b.data[k * b.cols + j] } }
        } }
        #endif
        return c
    }
    /// This matrix turned on its side, times `b`, or this matrix times `b` turned on its side.
    func times(_ b: Matrix, flipSelf: Bool = false, flipOther: Bool = false) -> Matrix {
        #if canImport(Accelerate)
        let m = flipSelf ? cols : rows, inner = flipSelf ? rows : cols, k = flipOther ? b.rows : b.cols
        precondition(inner == (flipOther ? b.cols : b.rows))
        var c = Matrix(rows: m, cols: k)
        if m == 0 || inner == 0 || k == 0 { return c }
        cblas_dgemm(CblasRowMajor, flipSelf ? CblasTrans : CblasNoTrans, flipOther ? CblasTrans : CblasNoTrans, Int32(m), Int32(k), Int32(inner), 1, data, Int32(cols), b.data, Int32(b.cols), 0, &c.data, Int32(k))
        return c
        #else
        return (flipSelf ? transposed : self).times(flipOther ? b.transposed : b)
        #endif
    }
    public var columnMeans: [Double] {
        var m = [Double](repeating: 0, count: cols)
        m.withUnsafeMutableBufferPointer { m in data.withUnsafeBufferPointer { d in for i in 0..<rows { for j in 0..<cols { m[j] += d[i * cols + j] } } } }
        return m.map { $0 / Double(max(1, rows)) }
    }
    /// Population standard deviations, with 1 for constant columns.
    public func columnScales(means: [Double]) -> [Double] {
        var s = [Double](repeating: 0, count: cols)
        s.withUnsafeMutableBufferPointer { s in data.withUnsafeBufferPointer { x in means.withUnsafeBufferPointer { m in
            for i in 0..<rows { for j in 0..<cols { let d = x[i * cols + j] - m[j]; s[j] += d * d } }
        } } }
        return s.map { let v = ($0 / Double(max(1, rows))).squareRoot(); return v > 1e-12 ? v : 1 }
    }
    public func standardized(_ mean: [Double], _ scale: [Double]) -> Matrix {
        var m = self
        m.data.withUnsafeMutableBufferPointer { o in mean.withUnsafeBufferPointer { a in scale.withUnsafeBufferPointer { s in
            for i in 0..<rows { for j in 0..<cols { o[i * cols + j] = (o[i * cols + j] - a[j]) / s[j] } }
        } } }
        return m
    }
}

@inline(__always)
func dot(_ a: UnsafePointer<Double>, _ b: UnsafePointer<Double>, _ n: Int) -> Double {
    #if canImport(Accelerate)
    var r = 0.0
    vDSP_dotprD(a, 1, b, 1, &r, vDSP_Length(n))
    return r
    #else
    var r = 0.0
    for i in 0..<n { r += a[i] * b[i] }
    return r
    #endif
}

@inline(__always)
func squaredDistance(_ a: UnsafePointer<Double>, _ b: UnsafePointer<Double>, _ n: Int) -> Double {
    var r = 0.0
    for i in 0..<n { let d = a[i] - b[i]; r += d * d }
    return r
}

/// Squared distances between every row of `a` and every row of `b`.
func pairwiseSquared(_ a: Matrix, _ b: Matrix) -> Matrix {
    let n = b.rows, p = a.cols
    if a.rows == 0 || n == 0 || p == 0 { return Matrix(rows: a.rows, cols: n) }
    // Workers write into the result itself, so memory never holds it twice.
    let data = [Double](unsafeUninitializedCapacity: a.rows * n) { out, count in
        let o = out.baseAddress!, block = max(1, min(256, 65_536 / n)), blocks = (a.rows + block - 1) / block
        a.data.withUnsafeBufferPointer { ap in b.data.withUnsafeBufferPointer { bp in
            let x = ap.baseAddress!, y = bp.baseAddress!
            DispatchQueue.concurrentPerform(iterations: blocks) { q in
                for i in (q * block)..<min(a.rows, (q + 1) * block) {
                    for k in 0..<n { (o + i * n + k).initialize(to: squaredDistance(x + i * p, y + k * p, p)) }
                }
            }
        } }
        count = a.rows * n
    }
    return Matrix(rows: a.rows, cols: n, data: data)
}

/// Runs `f` on blocks of rows and joins the results, so that work which compares every row with a reference set needs bounded memory.
func inBatches(_ X: Matrix, cols: Int, size: Int = 2048, _ f: (Matrix) -> Matrix) -> Matrix {
    if X.rows <= size { return f(X) }
    var data = [Double]()
    data.reserveCapacity(X.rows * cols)
    for s in stride(from: 0, to: X.rows, by: size) { if Stop.requested { data += [Double](repeating: 0, count: X.rows * cols - data.count); break }; data += f(X.selectRows(Array(s..<min(X.rows, s + size)))).data }
    return Matrix(rows: X.rows, cols: cols, data: data)
}

/// Tells long loops that the person pressed Stop. Worker threads do not belong to the task that started them, so `parallelMap` hands it on.
/// A loop that sees `requested` leaves early with an unfinished result, and whoever called it must then call `check()`, which throws it away.
enum Stop {
    struct Owner: @unchecked Sendable { let task: UnsafeCurrentTask }      // only isCancelled is read, which any thread may do
    @TaskLocal static var owner: Owner?
    static var current: Owner? { owner ?? withUnsafeCurrentTask { $0.map(Owner.init) } }
    static var requested: Bool { current?.task.isCancelled ?? false }
    static func check() throws { if requested { throw CancellationError() } }
}

/// Ordered parallel map over all performance cores.
func parallelMap<T>(_ n: Int, lanes: Int = .max, _ body: @escaping (Int) -> T) -> [T] {
    if n <= 1 || lanes <= 1 { return (0..<max(0, n)).map(body) }
    if lanes < n {
        // Each lane takes the next item when it is free.
        let lock = NSLock()
        var next = 0, out = [T?](repeating: nil, count: n)
        _ = parallelMap(lanes) { _ in
            while true {
                lock.lock(); let i = next; next += 1; lock.unlock()
                if i >= n { return }
                let v = body(i)
                lock.lock(); out[i] = v; lock.unlock()
            }
        }
        return out.map { $0! }
    }
    let buffer = UnsafeMutablePointer<T?>.allocate(capacity: n)
    buffer.initialize(repeating: nil, count: n)
    defer { buffer.deinitialize(count: n); buffer.deallocate() }
    let owner = Stop.current     // the caller waits here, so its task outlives the workers
    DispatchQueue.concurrentPerform(iterations: n) { i in Stop.$owner.withValue(owner) { buffer[i] = body(i) } }
    return (0..<n).map { buffer[$0]! }
}

enum LinAlg {
    /// Lower Cholesky factor, or nil when the matrix is not positive definite.
    static func cholesky(_ a: Matrix) -> Matrix? {
        let n = a.rows
        if n == 0 { return a }
        #if canImport(Accelerate)
        if n > 16 {
            // LAPACK stores columns, so the upper triangle it fills is our lower one.
            var f = a, order = __CLPK_integer(n), lead = order, info = __CLPK_integer(0), part = Int8(UInt8(ascii: "U"))
            f.data.withUnsafeMutableBufferPointer { _ = dpotrf_(&part, &order, $0.baseAddress!, &lead, &info) }
            if info != 0 { return nil }
            f.data.withUnsafeMutableBufferPointer { d in for i in 0..<n { for j in (i + 1)..<max(n, i + 1) { d[i * n + j] = 0 } } }
            return f
        }
        #endif
        var l = Matrix(rows: n, cols: n)
        let ok = l.data.withUnsafeMutableBufferPointer { lp -> Bool in
            guard let L = lp.baseAddress else { return true }
            for i in 0..<n {
                for j in 0...i {
                    let s = a.data[i * n + j] - (j > 0 ? dot(L + i * n, L + j * n, j) : 0)
                    if i == j {
                        if !(s > 1e-14) { return false }
                        L[i * n + i] = s.squareRoot()
                    } else { L[i * n + j] = s / L[j * n + j] }
                }
            }
            return true
        }
        return ok ? l : nil
    }
    static func solve(cholesky l: Matrix, _ b: Matrix) -> Matrix {
        let n = l.rows, k = b.cols
        var x = b
        #if canImport(Accelerate)
        if n > 16 {
            l.data.withUnsafeBufferPointer { a in x.data.withUnsafeMutableBufferPointer { b in
                cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, Int32(n), Int32(k), 1, a.baseAddress!, Int32(n), b.baseAddress!, Int32(k))
                cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasTrans, CblasNonUnit, Int32(n), Int32(k), 1, a.baseAddress!, Int32(n), b.baseAddress!, Int32(k))
            } }
            return x
        }
        #endif
        for i in 0..<n {
            for j in 0..<i {
                let v = l.data[i * n + j]
                if v != 0 { for c in 0..<k { x.data[i * k + c] -= v * x.data[j * k + c] } }
            }
            for c in 0..<k { x.data[i * k + c] /= l.data[i * n + i] }
        }
        for i in stride(from: n - 1, through: 0, by: -1) {
            for c in 0..<k { x.data[i * k + c] /= l.data[i * n + i] }
            for j in 0..<i {
                let v = l.data[i * n + j]
                if v != 0 { for c in 0..<k { x.data[j * k + c] -= v * x.data[i * k + c] } }
            }
        }
        return x
    }
    /// Solves a symmetric system, adding as little jitter as positive definiteness needs.
    static func solveSPD(_ a: Matrix, _ b: Matrix) -> Matrix {
        let n = a.rows
        var trace = 0.0
        for i in 0..<n { trace += a[i, i] }
        let base = max(trace / Double(max(1, n)), 1e-12)
        var jitter = 0.0
        while true {
            var m = a
            for i in 0..<n { m[i, i] += jitter }
            if let l = cholesky(m) { return solve(cholesky: l, b) }
            jitter = jitter == 0 ? base * 1e-10 : jitter * 10
            if jitter > base * 1e6 { return Matrix(rows: n, cols: b.cols) }
        }
    }
    static func identity(_ n: Int) -> Matrix {
        var m = Matrix(rows: n, cols: n)
        for i in 0..<n { m[i, i] = 1 }
        return m
    }
    /// Full symmetric eigendecomposition by cyclic Jacobi. Eigenvectors are columns, values descend.
    static func eigenSymmetric(_ input: Matrix) -> (values: [Double], vectors: Matrix) {
        let n = input.rows
        var a = input, v = identity(n)
        for _ in 0..<60 {
            var off = 0.0, diag = 0.0
            for i in 0..<n { diag += a[i, i] * a[i, i]; for j in 0..<i { off += a[i, j] * a[i, j] } }
            if off <= 1e-22 * max(diag, 1e-300) { break }
            for p in 0..<n { for q in (p + 1)..<max(n, p + 1) {
                let apq = a[p, q]
                if abs(apq) < 1e-300 { continue }
                let theta = (a[q, q] - a[p, p]) / (2 * apq)
                let t = (theta >= 0 ? 1.0 : -1.0) / (abs(theta) + (theta * theta + 1).squareRoot())
                let c = 1 / (t * t + 1).squareRoot(), s = t * c
                for k in 0..<n { let x = a[k, p], y = a[k, q]; a[k, p] = c * x - s * y; a[k, q] = s * x + c * y }
                for k in 0..<n { let x = a[p, k], y = a[q, k]; a[p, k] = c * x - s * y; a[q, k] = s * x + c * y }
                for k in 0..<n { let x = v[k, p], y = v[k, q]; v[k, p] = c * x - s * y; v[k, q] = s * x + c * y }
            } }
        }
        let order = (0..<n).sorted { a[$0, $0] > a[$1, $1] }
        return (order.map { a[$0, $0] }, v.selectCols(order))
    }
    /// Leading eigenpairs by orthogonal iteration, for matrices too large for Jacobi.
    static func topEigen(_ a: Matrix, _ k: Int, seed: Int = 7, iterations: Int = 120) -> (values: [Double], vectors: Matrix) {
        let n = a.rows, k = min(k, n)
        if n <= 60 {
            let e = eigenSymmetric(a)
            return (Array(e.values.prefix(k)), e.vectors.selectCols(Array(0..<k)))
        }
        let m = min(n, k + 6)
        var rng = SeededRandom(seed)
        var q = Matrix(rows: n, cols: m, data: (0..<(n * m)).map { _ in rng.normal() })
        orthonormalize(&q)
        var previous = [Double]()
        for _ in 0..<iterations {
            q = a.times(q)
            let norms = orthonormalize(&q)
            if previous.count == norms.count, zip(previous, norms).prefix(k).allSatisfy({ abs($0 - $1) <= 1e-9 * max(1, abs($1)) }) { break }
            previous = norms
        }
        let small = eigenSymmetric(q.transposed.times(a.times(q)))
        return (Array(small.values.prefix(k)), q.times(small.vectors).selectCols(Array(0..<k)))
    }
    @discardableResult
    static func orthonormalize(_ q: inout Matrix) -> [Double] {
        var t = q.transposed
        var norms = [Double]()
        let n = q.rows
        for j in 0..<q.cols {
            for _ in 0..<2 {
                for k in 0..<j {
                    var d = 0.0
                    for i in 0..<n { d += t[j, i] * t[k, i] }
                    for i in 0..<n { t[j, i] -= d * t[k, i] }
                }
            }
            var s = 0.0
            for i in 0..<n { s += t[j, i] * t[j, i] }
            s = s.squareRoot()
            norms.append(s)
            for i in 0..<n { t[j, i] = s > 1e-300 ? t[j, i] / s : 0 }
        }
        q = t.transposed
        return norms
    }
}

/// Minimizes a smooth function with L-BFGS and Armijo backtracking.
func lbfgs(_ start: [Double], iterations: Int = 200, tolerance: Double = 1e-6, _ f: ([Double]) -> (Double, [Double])) -> [Double] {
    var x = start
    var (fx, g) = f(x)
    var history: [(s: [Double], y: [Double], rho: Double)] = []
    func inner(_ a: [Double], _ b: [Double]) -> Double { var r = 0.0; for i in a.indices { r += a[i] * b[i] }; return r }
    for _ in 0..<iterations {
        if Stop.requested { break }
        if (g.map { abs($0) }.max() ?? 0) < tolerance { break }
        var d = g
        var alphas = [Double]()
        for h in history.reversed() {
            let a = h.rho * inner(h.s, d); alphas.append(a)
            for i in d.indices { d[i] -= a * h.y[i] }
        }
        if let h = history.last { let k = inner(h.s, h.y) / max(inner(h.y, h.y), 1e-300); for i in d.indices { d[i] *= k } }
        for (h, a) in zip(history, alphas.reversed()) {
            let b = h.rho * inner(h.y, d)
            for i in d.indices { d[i] += (a - b) * h.s[i] }
        }
        var slope = -inner(g, d)
        if slope >= 0 { d = g; slope = -inner(g, g); history = [] }
        var step = history.isEmpty ? min(1, 1 / max(1e-12, inner(g, g).squareRoot())) : 1.0
        var moved = false
        for _ in 0..<40 {
            let nx = x.indices.map { x[$0] - step * d[$0] }
            let (nf, ng) = f(nx)
            if nf.isFinite && nf <= fx + 1e-4 * step * slope {
                let s = x.indices.map { nx[$0] - x[$0] }, y = x.indices.map { ng[$0] - g[$0] }
                let sy = inner(s, y)
                if sy > 1e-12 { history.append((s, y, 1 / sy)); if history.count > 10 { history.removeFirst() } }
                moved = abs(fx - nf) > 1e-12 * max(1, abs(fx))
                x = nx; fx = nf; g = ng
                break
            }
            step *= 0.5
        }
        if !moved { break }
    }
    return x
}

public enum Stats {
    /// Two-sided 5% critical value of Student's t, by the Cornish-Fisher expansion (within 0.01 from 4 degrees of freedom).
    static func tCritical(_ v: Double) -> Double {
        let z = 1.959964, a = (pow(z, 3) + z) / 4, b = (5 * pow(z, 5) + 16 * pow(z, 3) + 3 * z) / 96
        let c = (3 * pow(z, 7) + 19 * pow(z, 5) + 17 * pow(z, 3) - 15 * z) / 384
        return z + a / v + b / (v * v) + c / (v * v * v)
    }
    public static func mean(_ v: [Double]) -> Double { v.isEmpty ? .nan : v.reduce(0, +) / Double(v.count) }
    public static func std(_ v: [Double]) -> Double {
        if v.count < 2 { return 0 }
        let m = mean(v)
        return (v.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Double(v.count - 1)).squareRoot()
    }
    /// Linear-interpolated quantile of an ascending array.
    public static func quantile(sorted s: [Double], _ q: Double) -> Double {
        if s.isEmpty { return .nan }
        let p = min(max(q, 0), 1) * Double(s.count - 1), i = Int(p)
        return i + 1 < s.count ? s[i] + (p - Double(i)) * (s[i + 1] - s[i]) : s[i]
    }
    public static func median(_ v: [Double]) -> Double { quantile(sorted: v.sorted(), 0.5) }
    public static func correlation(_ a: [Double], _ b: [Double]) -> Double {
        let ma = mean(a), mb = mean(b)
        var ab = 0.0, aa = 0.0, bb = 0.0
        for i in a.indices { let x = a[i] - ma, y = b[i] - mb; ab += x * y; aa += x * x; bb += y * y }
        return aa > 0 && bb > 0 ? ab / (aa * bb).squareRoot() : 0
    }
    public static func normalCDF(_ x: Double) -> Double { 0.5 * erfc(-x / 2.0.squareRoot()) }
    /// Acklam's inverse normal approximation.
    public static func normalQuantile(_ p: Double) -> Double {
        let p = min(max(p, 1e-12), 1 - 1e-12)
        let a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.3577518672690, -30.66479806614716, 2.506628277459239]
        let b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572]
        let c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783]
        let d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416]
        func tail(_ q: Double) -> Double {
            let n = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
            let m = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
            return n / m
        }
        if p < 0.02425 { return tail((-2 * log(p)).squareRoot()) }
        if p > 1 - 0.02425 { return -tail((-2 * log(1 - p)).squareRoot()) }
        let q = p - 0.5, r = q * q
        let n = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        let m = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1
        return n / m
    }
}

@inline(__always) func sigmoid(_ x: Double) -> Double { x >= 0 ? 1 / (1 + exp(-x)) : exp(x) / (1 + exp(x)) }

func softmaxInPlace(_ p: UnsafeMutablePointer<Double>, _ n: Int) {
    var m = -Double.infinity
    for i in 0..<n { m = max(m, p[i]) }
    var s = 0.0
    for i in 0..<n { p[i] = exp(p[i] - m); s += p[i] }
    for i in 0..<n { p[i] /= s }
}

public func argmax(_ v: [Double]) -> Int {
    var b = 0
    for i in v.indices where v[i] > v[b] { b = i }
    return b
}
