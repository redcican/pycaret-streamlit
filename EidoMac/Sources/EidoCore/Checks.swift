import Foundation

/// Something in the data that can make scores look better than they are, or hide a problem.
public struct DataCheck: Sendable, Identifiable, Equatable {
    public enum Kind: String, Sendable { case rowNumber, givesAnswer, dominates, rowOrder, duplicates, hiddenMissing }
    public let kind: Kind
    public let column: String?
    public let title: String, detail: String
    public var id: String { kind.rawValue + (column ?? "") }
}

public enum DataChecks {
    /// How well each column predicts the target alone, from 0 (nothing) to 1 (everything). The last entry is the row's position in the file.
    public static func alone(_ t: Table, target: String, classification: Bool, ignored: Set<String> = []) -> [(name: String?, score: Double)] {
        guard let c = t[target], classification || c.isNumeric else { return [] }
        let known = (0..<t.rowCount).filter { c.string($0) != nil }, rows = Diagnostics.sample(known.count, 2000).map { known[$0] }
        guard rows.count >= 30 else { return [] }
        let labels = rows.map { c.string($0)! }, levels = Array(Set(labels)).sorted()
        if classification && (levels.count < 2 || levels.count > 30) { return [] }
        let at = Dictionary(uniqueKeysWithValues: levels.enumerated().map { ($1, Double($0)) })
        let y = classification ? labels.map { at[$0]! } : rows.map { c.numbers[$0] }
        let o: Objective = classification ? .classification(classes: levels.count) : .regression
        let inputs = t.columns.filter { $0.name != target && !ignored.contains($0.name) }
        return parallelMap(inputs.count + 1) { j -> (name: String?, score: Double) in
            if j == inputs.count { return (nil, strength(rows.map(Double.init), y, o)) }
            return (inputs[j].name, strength(encoded(inputs[j], rows), y, o))
        }
    }
    /// Numbers keep their value. Categories become their share of the rows' rank order, which a small tree can split.
    private static func encoded(_ c: Column, _ rows: [Int]) -> [Double] {
        if c.isNumeric {
            let v = rows.map { c.numbers[$0] }, ok = v.filter { !$0.isNaN }
            let low = (ok.min() ?? 0) - 1      // missing values form their own group
            return v.map { $0.isNaN ? low : $0 }
        }
        let s = rows.map { c.string($0) ?? "" }, order = Dictionary(uniqueKeysWithValues: Array(Set(s)).sorted().enumerated().map { ($1, Double($0)) })
        return s.map { order[$0]! }
    }
    /// Cross-validated score of a small tree on one column: R² for numbers, kappa for classes.
    private static func strength(_ x: [Double], _ y: [Double], _ o: Objective) -> Double {
        let X = Matrix(rows: x.count, cols: 1, data: x), leaf = Double(max(5, x.count / 60))
        guard let tree = Catalog.find("dt", o) else { return 0 }
        let runs = (0..<3).map { r -> Double in
            let folds = Folds.make(y, o, count: 5, strategy: o.isClassification ? .stratified : .kfold, groups: nil, seed: 11 + r)
            var P = Matrix(rows: x.count, cols: o.outputs)
            for f in folds.indices {
                let tr = Folds.others(folds, f)
                guard let m = try? tree.train(X.selectRows(tr), tr.map { y[$0] }, o, params: ["max_depth": 6, "min_samples_leaf": leaf]) else { return 0 }
                let p = m.predict(X.selectRows(folds[f]))
                for (q, i) in folds[f].enumerated() { for k in 0..<p.cols { P[i, k] = p[q, k] } }
            }
            let s = Metrics.score(y, P, o)
            return s[o.isClassification ? "Kappa" : "R2"] ?? 0
        }
        let m = Stats.mean(runs)
        return m.isFinite ? min(1, max(0, m)) : 0
    }

    public static func run(_ t: Table, profile p: DataProfile, target: String?, classification: Bool, ignored: Set<String> = []) -> [DataCheck] {
        var out = [DataCheck]()
        let shown = p.columns.filter { $0.name != target && !ignored.contains($0.name) }
        for c in shown where c.isRowNumber {
            out.append(.init(kind: .rowNumber, column: c.name, title: "\(c.name) looks like a row number",
                             detail: "A model can use it to learn the order of the file, which makes scores look better than they are."))
        }
        if let target {
            let a = alone(t, target: target, classification: classification, ignored: ignored)
            let columns = a.compactMap { q in q.name.map { ($0, q.score) } }.sorted { $0.1 > $1.1 }
            let counted = Set(out.compactMap(\.column))
            for (n, s) in columns where s >= 0.97 && !counted.contains(n) {
                out.append(.init(kind: .givesAnswer, column: n, title: "\(n) almost gives the answer away",
                                 detail: "It predicts \(target) nearly perfectly alone. Make sure you would know its value before you know \(target)."))
            }
            if let best = columns.first, best.1 >= 0.4, best.1 < 0.97, columns.count > 2, columns[1].1 <= best.1 / 4, !counted.contains(best.0) {
                out.append(.init(kind: .dominates, column: best.0, title: "\(best.0) carries nearly all the signal",
                                 detail: "Alone it explains about \(percent(best.1)) of \(target), and the next best column about \(percent(columns[1].1)). Check that it is a real measurement."))
            }
            if let order = a.last, order.name == nil, order.score >= 0.15, !sorted(t[target]!, classification) {
                out.append(.init(kind: .rowOrder, column: nil, title: "The order of the rows predicts \(target)",
                                 detail: "\(target) drifts through the file, so neighboring rows are alike. If a column names the batch, choose it under “Keep rows together by” in Prepare."))
            }
        }
        if p.duplicates > 0 {
            out.append(.init(kind: .duplicates, column: nil, title: p.duplicates == 1 ? "1 row is an exact copy" : "\(p.duplicates.formatted()) rows are exact copies",
                             detail: "Copies can land in both the training and the test rows, where the model has already seen the answer."))
        }
        for c in shown where c.isNumeric {
            let v = t[c.name]!.numbers.filter { !$0.isNaN }, reach = 3 * max(c.q3 - c.q1, 1e-12)
            for code in [-1, -9, -99, -999, -9999, 99, 999, 9999, 99999] as [Double] where code < c.q1 - reach || code > c.q3 + reach {
                let n = v.reduce(0) { $0 + ($1 == code ? 1 : 0) }
                if n >= 3 && (code == c.min || code == c.max) {
                    out.append(.init(kind: .hiddenMissing, column: c.name, title: "\(c.name) may hide missing values", detail: "\(Int(code)) appears \(n) times, far from the other values. If it stands for “unknown”, leave those cells empty in the file."))
                    break
                }
            }
        }
        return out
    }
    /// A file that is simply sorted by the target says nothing about batches.
    private static func sorted(_ c: Column, _ classification: Bool) -> Bool {
        if classification {
            let v = c.strings.compactMap { $0 }, runs = 1 + zip(v, v.dropFirst()).reduce(0) { $0 + ($1.0 == $1.1 ? 0 : 1) }
            return runs <= Set(v).count
        }
        let v = c.numbers.filter { !$0.isNaN }, pairs = Array(zip(v, v.dropFirst()))
        return pairs.allSatisfy { $0.0 <= $0.1 } || pairs.allSatisfy { $0.0 >= $0.1 }
    }
    private static func percent(_ v: Double) -> String { "\(Int((100 * v).rounded()))%" }
}

/// One line of the answer to "Can I trust this model?".
public struct TrustPoint: Sendable, Identifiable {
    public enum Level: Int, Sendable { case good, check, bad }
    public let level: Level
    public let title: String, detail: String
    public var id: String { title }
}

public enum Trust {
    public static func review(_ m: TrainedModel, cv: CVResult?, in e: Experiment, checks: [DataCheck]) -> [TrustPoint] {
        var out = [TrustPoint]()
        func n(_ v: Double) -> String { String(format: "%.3g", v) }
        // One holdout split can be lucky on a small file, so cross validation decides when there is one.
        let across = cv.flatMap { $0.folds.count > 1 ? $0.mean : nil }, guess = across == nil ? nil : try? e.baseline().mean
        let mine = guess == nil ? m.testScores : across!, base = guess ?? e.baselineHoldout, place = guess == nil ? "on test rows" : "across the folds"
        let cls = e.objective.isClassification, main = Metric.all(for: e.objective)[0]
        if cls {
            let a = mine["LogLoss"] ?? .nan, b = base["LogLoss"] ?? .nan, x = mine["Accuracy"] ?? .nan, y = base["Accuracy"] ?? .nan
            let detail = "It is right on \(Int((100 * x).rounded()))% of rows \(place). Always guessing the most common class is right on \(Int((100 * y).rounded()))%."
                // With one very common class, being right says little. AUC shows whether the classes are told apart.
                + (y >= 0.75 && mine["AUC"]?.isFinite == true ? " Its AUC is \(n(mine["AUC"]!)), where guessing gives 0.5 and perfect is 1." : "")
            out.append(x > y && a < b ? .init(level: .good, title: "Better than guessing", detail: detail) : .init(level: x > y ? .check : .bad, title: x > y ? "Right more often than guessing, but too sure of itself" : "No better than guessing", detail: detail))
        } else {
            let a = mine["MAE"] ?? .nan, b = base["MAE"] ?? .nan, ahead = (mine["R2"] ?? .nan) > (base["R2"] ?? .nan), gain = ahead ? 1 - a / max(b, 1e-300) : 0
            let detail = "Its typical error \(place) is \(n(a)). Always guessing the average gives \(n(b))." + (ahead ? "" : " Its large errors are worse than guessing.")
            out.append(gain > 0.1 ? .init(level: .good, title: "Better than guessing", detail: detail) : .init(level: gain > 0.02 ? .check : .bad, title: gain > 0.02 ? "Only slightly better than guessing" : "No better than guessing", detail: detail))
        }
        if let cv, cv.folds.count > 1, let mean = cv.mean[main.id], let sd = cv.std[main.id], let test = m.testScores[main.id] {
            let worse = main.higherIsBetter ? mean - test : test - mean
            out.append(worse <= 2 * max(sd, 1e-12) ? .init(level: .good, title: "Holds up on new rows", detail: "On the test rows \(main.id) is \(n(test)). Cross validation gave \(n(mean)) ± \(n(sd)).")
                       : .init(level: .check, title: "Weaker on new rows than expected", detail: "On the test rows \(main.id) is \(n(test)), worse than the \(n(mean)) ± \(n(sd)) from cross validation."))
        } else { out.append(.init(level: .check, title: "Not cross-validated", detail: "Its score rests on one split. Train it with cross validation to see how much luck is involved.")) }
        let leaks = checks.filter { $0.kind != .hiddenMissing }
        out.append(leaks.isEmpty ? .init(level: .good, title: "No warning signs in the data", detail: "No column gives the answer away, and there are no copied rows.")
                   : .init(level: leaks.contains { $0.kind == .rowNumber || $0.kind == .givesAnswer } ? .bad : .check, title: "The data has warning signs", detail: leaks.map(\.title).joined(separator: ". ") + "."))
        let rows = e.trainRows.count
        if rows < 200 { out.append(.init(level: .check, title: "Few training rows", detail: "With \(rows) rows, scores can change noticeably with other data. See the learning curve.")) }
        return out
    }
}
