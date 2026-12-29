import Foundation

public struct Metric: Sendable, Hashable, Identifiable {
    public let id: String
    public let higherIsBetter: Bool
    public static let regression = [Metric(id: "R2", higherIsBetter: true)] + ["MAE", "MSE", "RMSE", "RMSLE", "MAPE"].map { Metric(id: $0, higherIsBetter: false) }
    public static let classification = ["Accuracy", "AUC", "Recall", "Precision", "F1", "Kappa", "MCC"].map { Metric(id: $0, higherIsBetter: true) } + [Metric(id: "LogLoss", higherIsBetter: false)]
    public static func all(for o: Objective) -> [Metric] { o.isClassification ? classification : regression }
    public func isBetter(_ a: Double, than b: Double) -> Bool {
        if a.isNaN { return false }
        if b.isNaN { return true }
        return higherIsBetter ? a > b : a < b
    }
}
public typealias Scores = [String: Double]

public enum Metrics {
    public static func score(_ y: [Double], _ pred: Matrix, _ o: Objective) -> Scores {
        o.isClassification ? classification(y, pred) : regression(y, pred.data)
    }
    public static func regression(_ y: [Double], _ f: [Double]) -> Scores {
        let n = Double(y.count), m = Stats.mean(y)
        var se = 0.0, ae = 0.0, tot = 0.0, ape = 0.0, sle = 0.0, logOK = true
        for i in y.indices {
            let d = y[i] - f[i]
            se += d * d; ae += abs(d); tot += (y[i] - m) * (y[i] - m)
            ape += abs(d) / max(abs(y[i]), 2.220446049250313e-16)
            if y[i] <= -1 { logOK = false } else { let q = log1p(max(f[i], -1 + 1e-9)) - log1p(y[i]); sle += q * q }
        }
        return ["R2": tot > 0 ? 1 - se / tot : (se == 0 ? 1 : 0), "MAE": ae / n, "MSE": se / n, "RMSE": (se / n).squareRoot(),
                "RMSLE": logOK ? (sle / n).squareRoot() : .nan, "MAPE": ape / n]
    }
    public static func confusion(_ y: [Double], _ labels: [Int], classes: Int) -> [[Int]] {
        var c = [[Int]](repeating: [Int](repeating: 0, count: classes), count: classes)
        for i in y.indices { c[Int(y[i])][labels[i]] += 1 }
        return c
    }
    public static func labels(_ p: Matrix) -> [Int] { (0..<p.rows).map { argmax(p.row($0)) } }

    /// Precision, recall, F1 and support for each class.
    public static func report(_ c: [[Int]]) -> [(precision: Double, recall: Double, f1: Double, support: Int)] {
        c.indices.map { k in
            let tp = Double(c[k][k]), row = Double(c[k].reduce(0, +)), col = Double(c.reduce(0) { $0 + $1[k] })
            let p = col > 0 ? tp / col : 0, r = row > 0 ? tp / row : 0
            return (p, r, p + r > 0 ? 2 * p * r / (p + r) : 0, Int(row))
        }
    }
    /// Binary scores use the positive (second) class; multiclass scores are weighted by support.
    public static func classification(_ y: [Double], _ p: Matrix) -> Scores {
        let K = p.cols, n = Double(y.count), c = confusion(y, labels(p), classes: K), rep = report(c)
        let present = rep.filter { $0.support > 0 }
        func avg(_ f: (Int) -> Double) -> Double { K == 2 ? f(1) : rep.indices.reduce(0) { $0 + f($1) * Double(rep[$1].support) } / n }
        let acc = c.indices.reduce(0) { $0 + Double(c[$1][$1]) } / n
        let rows = c.map { Double($0.reduce(0, +)) }, cols = (0..<K).map { k in Double(c.reduce(0) { $0 + $1[k] }) }
        let chance = (0..<K).reduce(0) { $0 + rows[$1] * cols[$1] }
        let denom = ((n * n - cols.reduce(0) { $0 + $1 * $1 }) * (n * n - rows.reduce(0) { $0 + $1 * $1 })).squareRoot()
        var area = 0.0, weight = 0.0
        for k in (K == 2 ? 1..<2 : 0..<K) {
            let a = auc(y.map { Int($0) == k ? 1 : 0 }, p.column(k))
            if a.isNaN { continue }
            let w = K == 2 ? 1 : rows[k]
            area += w * a; weight += w
        }
        let ll = y.indices.reduce(0) { $0 - log(max(p[$1, Int(y[$1])], 1e-15)) } / n
        return ["Accuracy": acc, "AUC": weight > 0 ? area / weight : .nan, "Recall": avg { rep[$0].recall }, "Precision": avg { rep[$0].precision },
                "F1": avg { rep[$0].f1 }, "Kappa": present.count > 1 || chance < n * n ? (acc * n * n - chance) / max(n * n - chance, 1e-12) : 0,
                "MCC": denom > 0 ? (acc * n * n - chance) / denom : 0, "LogLoss": ll]
    }
    /// Rank-based AUC with tied scores averaged.
    public static func auc(_ y: [Double], _ s: [Double]) -> Double {
        if s.contains(where: { $0.isNaN }) { return .nan }      // NaN never equals itself, so ranking would not end
        let o = s.indices.sorted { s[$0] < s[$1] }
        var pos = 0.0, rank = 0.0, i = 0
        while i < o.count {
            var j = i
            while j < o.count && s[o[j]] == s[o[i]] { j += 1 }
            let r = Double(i + j + 1) / 2
            for k in i..<j where y[o[k]] > 0.5 { pos += 1; rank += r }
            i = j
        }
        let neg = Double(y.count) - pos
        return pos > 0 && neg > 0 ? (rank - pos * (pos + 1) / 2) / (pos * neg) : .nan
    }
}
