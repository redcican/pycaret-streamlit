import XCTest
@testable import EidoCore

/// Uses the sample files that ship with the original app.
enum Samples {
    static let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("test")
    static func table(_ n: String) throws -> Table { try Table.load(folder.appendingPathComponent(n)) }
}

final class EngineTests: XCTestCase {
    func elongation(_ edit: (inout PrepConfig) -> Void = { _ in }) throws -> Experiment {
        var c = PrepConfig(); c.folds = 5; edit(&c)
        return try Experiment(table: try Samples.table("Elongation_tiny_regression.csv"), target: "Elong", classification: false, config: c)
    }
    func iris(_ edit: (inout PrepConfig) -> Void = { _ in }) throws -> Experiment {
        var c = PrepConfig(); c.folds = 5; c.foldStrategy = .stratified; c.stratifySplit = true; edit(&c)
        return try Experiment(table: try Samples.table("iris.csv"), target: "variety", classification: true, config: c)
    }
    func mixed(_ n: Int = 300) -> Table {
        var r = SeededRandom(1)
        let a = (0..<n).map { _ in r.normal() }, b = (0..<n).map { _ in r.normal() }, k = (0..<n).map { _ in ["red", "green", "blue"][r.int(3)] }
        let y = (0..<n).map { 3 * a[$0] - 2 * b[$0] + (k[$0] == "red" ? 4 : 0) + 0.1 * r.normal() }
        return Table(columns: [Column(name: "a", values: .numeric(a.enumerated().map { $0.offset % 17 == 0 ? .nan : $0.element })), Column(name: "b", values: .numeric(b)),
                               Column(name: "color", values: .text(k.enumerated().map { $0.offset % 23 == 0 ? nil : $0.element })), Column(name: "y", values: .numeric(y))])
    }

    // MARK: Files

    func testCSVQuotingAndTypes() throws {
        let t = try Table.parse(Data("\u{FEFF}a,b,b\r\n1,\"x, \"\"y\"\"\",NA\r\n2.5,,3\r\n".utf8))
        XCTAssertEqual(t.names, ["a", "b", "b.1"])
        XCTAssertEqual(t.columns[0].numbers, [1, 2.5])
        XCTAssertEqual(t.columns[1].strings, ["x, \"y\"", nil])
        XCTAssertEqual(t.columns[2].missing, 1)
        XCTAssertEqual(try Table.parse(t.csv()), try Table.parse(try Table.parse(t.csv()).csv()))
    }
    func testExcelReadAndRoundTrip() throws {
        XCTAssertGreaterThan(try Samples.table("ML.xlsx").rowCount, 0)
        let t = Table(columns: [Column(name: "n", values: .numeric([1, .nan, 2.25])), Column(name: "s", values: .text(["a & b", "<c>", nil]))])
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("eido-\(UUID().uuidString).xlsx")
        defer { try? FileManager.default.removeItem(at: url) }
        try t.write(to: url)
        let back = try Table.load(url)
        XCTAssertEqual(back.columns[1].strings, ["a & b", "<c>", nil])
        XCTAssertEqual(back.columns[0].missing, 1)
        XCTAssertEqual(back.columns[0].numbers[2], 2.25)
    }

    // MARK: Numerics

    func testLinearAlgebra() {
        let A = Matrix(rows: 3, cols: 3, data: [4, 1, 0.5, 1, 3, 0.2, 0.5, 0.2, 2]), b = Matrix(rows: 3, cols: 1, data: [1, 2, 3])
        for (x, y) in zip(A.times(LinAlg.solveSPD(A, b)).data, b.data) { XCTAssertEqual(x, y, accuracy: 1e-10) }
        let e = LinAlg.eigenSymmetric(A)
        let L = Matrix(rows: 3, cols: 3, data: [e.values[0], 0, 0, 0, e.values[1], 0, 0, 0, e.values[2]])
        for (x, y) in zip(e.vectors.times(L).times(e.vectors.transposed).data, A.data) { XCTAssertEqual(x, y, accuracy: 1e-9) }
        XCTAssertEqual(Stats.normalCDF(Stats.normalQuantile(0.975)), 0.975, accuracy: 1e-6)
    }
    func testMetricsAgainstHandValues() {
        XCTAssertEqual(Metrics.auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75, accuracy: 1e-12)
        XCTAssertEqual(Metrics.auc([0, 1], [0.5, 0.5]), 0.5, accuracy: 1e-12)
        let r = Metrics.regression([3, -0.5, 2, 7], [2.5, 0, 2, 8])
        XCTAssertEqual(r["R2"]!, 0.9486081370449679, accuracy: 1e-12)
        XCTAssertEqual(r["MAE"]!, 0.5, accuracy: 1e-12)
        let p = Matrix(rows: 4, cols: 2, data: [0.9, 0.1, 0.4, 0.6, 0.2, 0.8, 0.7, 0.3])
        let c = Metrics.classification([0, 0, 1, 1], p)
        XCTAssertEqual(c["Accuracy"]!, 0.5); XCTAssertEqual(c["Kappa"]!, 0, accuracy: 1e-12); XCTAssertEqual(c["MCC"]!, 0, accuracy: 1e-12)
    }
    func testPowerTransformsInvert() {
        for l in [-1.0, 0, 0.5, 2, 3] {
            for x in [-2.0, -0.3, 0, 0.7, 5] {
                let z = Power.yeoJohnson(x, l)
                XCTAssertEqual(Power.inverseYeoJohnson(z, l), x, accuracy: 1e-8)
                if x > 0 { XCTAssertEqual(Power.inverseBoxCox(Power.boxCox(x, l), l), x, accuracy: 1e-8) }
            }
        }
    }

    // MARK: Models

    func testEveryRegressorLearns() throws {
        let e = try elongation()
        var seen = 0
        try e.compare { row in
            seen += 1
            XCTAssertNil(row.failure, "\(row.name): \(row.failure ?? "")")
            let r2 = row.result?.mean["R2"] ?? .nan
            print("REG", row.id, String(format: "R2 %.4f RMSE %.4f  %.2fs", r2, row.result?.mean["RMSE"] ?? .nan, row.result?.seconds ?? 0))
            // A few extreme rows dominate this small file. On single splits scikit-learn's own tree and RANSAC also fall below zero,
            // so testAccuracyMatchesReference judges those two over ten splits instead.
            if !["dt", "ransac"].contains(row.id) { XCTAssertGreaterThan(r2, 0.2, row.name) }
        }
        XCTAssertEqual(seen, Catalog.regressors.count)
    }
    /// Mean R2 of scikit-learn 1.x with matching settings, over ten 70% splits with 5-fold cross validation each.
    /// The random splits differ, so the comparison allows for that noise and only fails when this engine is worse.
    func testAccuracyMatchesReference() throws {
        let reference = ["lr": 0.499, "ridge": 0.500, "br": 0.490, "huber": 0.509, "knn": 0.333, "rf": 0.559, "et": 0.566, "gbr": 0.520, "ada": 0.577, "svm": 0.433, "dt": 0.182, "ransac": -0.425]
        var total = [String: Double]()
        for seed in 0..<10 {
            let e = try elongation { $0.seed = seed }
            for id in reference.keys { total[id, default: 0] += try e.crossValidate(.single(id, [:])).mean["R2"]! / 10 }
        }
        for (id, r) in reference.sorted(by: { $0.key < $1.key }) {
            print("REF", id, String(format: "Eido %.3f scikit-learn %.3f", total[id]!, r))
            XCTAssertGreaterThan(total[id]!, r - (id == "dt" ? 0.12 : 0.06), id)
        }
    }
    func testRowNumberColumnsAreFlagged() throws {
        let p = DataProfile(try Samples.table("Elongation_tiny_regression.csv"))
        XCTAssertEqual(p.columns.filter(\.isRowNumber).map(\.name), ["PB"])
    }
    func testEveryClassifierLearns() throws {
        let e = try iris()
        try e.compare { row in
            XCTAssertNil(row.failure, "\(row.name): \(row.failure ?? "")")
            let a = row.result?.mean["Accuracy"] ?? 0
            print("CLS", row.id, String(format: "Acc %.4f AUC %.4f  %.2fs", a, row.result?.mean["AUC"] ?? .nan, row.result?.seconds ?? 0))
            XCTAssertGreaterThan(a, 0.8, row.name)
        }
    }
    func testBinaryClassifiers() throws {
        var t = mixed(400)
        let y = t["y"]!.numbers
        t.columns[3] = Column(name: "y", values: .text(y.map { $0 > 1 ? "yes" : "no" }))
        var c = PrepConfig(); c.folds = 4; c.fixImbalance = true
        let e = try Experiment(table: t, target: "y", classification: true, config: c)
        try e.compare { XCTAssertNil($0.failure, $0.name); XCTAssertGreaterThan($0.result?.mean["AUC"] ?? 0, 0.8, $0.name) }
    }
    func testLeastSquaresIsExact() throws {
        var r = SeededRandom(4)
        let X = Matrix(rows: 60, cols: 3, data: (0..<180).map { _ in r.normal() * 5 + 2 })
        let y = (0..<60).map { 1.5 * X[$0, 0] - 0.5 * X[$0, 1] + 7 }
        for id in ["lr", "lar", "omp", "br"] {
            let m = try Catalog.find(id, .regression)!.train(X, y, .regression, params: ["features": 1])
            for (a, b) in zip(m.predict(X).data, y) { XCTAssertEqual(a, b, accuracy: 1e-3, id) }
        }
        let lasso = try Catalog.find("lasso", .regression)!.train(X, y, .regression, params: ["alpha": 0.05]).predict(X).data
        let lars = try Catalog.find("llar", .regression)!.train(X, y, .regression, params: ["alpha": 0.05]).predict(X).data
        for (a, b) in zip(lasso, lars) { XCTAssertEqual(a, b, accuracy: 1e-3) }
    }
    func testNetworkGradient() {
        var r = SeededRandom(2)
        var n = DenseNetwork(sizes: [3, 5, 2], leak: 0.1, rng: &r)
        let X = Matrix(rows: 4, cols: 3, data: (0..<12).map { _ in r.normal() })
        func loss(_ n: DenseNetwork) -> Double { n.predict(X).data.reduce(0) { $0 + 0.5 * $1 * $1 } }
        let a = n.forward(X), g = n.backward(a, a.last!)
        for l in 0..<2 { for i in 0..<n.weights[l].data.count {
            let w = n.weights[l].data[i]
            n.weights[l].data[i] = w + 1e-5; let up = loss(n)
            n.weights[l].data[i] = w - 1e-5; let down = loss(n)
            n.weights[l].data[i] = w
            XCTAssertEqual(g.w[l].data[i], (up - down) / 2e-5, accuracy: 1e-5)
        } }
    }

    // MARK: Preprocessing

    func testEveryPreprocessingOptionTogether() throws {
        var c = PrepConfig()
        c.folds = 3; c.missingIndicators = true; c.combineRare = true; c.normalization = .robust; c.transformation = .yeoJohnson; c.targetTransform = .yeoJohnson
        c.interactions = true; c.ratios = true; c.polynomial = true; c.polynomialDegree = 3; c.trigonometry = true; c.groupFeatures = ["a", "b"]; c.binFeatures = ["a"]
        c.selectFeatures = true; c.removeMulticollinear = true; c.ignoreLowVariance = true; c.clusterFeature = true; c.removeOutliers = true
        for p in PCAMethod.allCases {
            c.pca = p
            let e = try Experiment(table: mixed(), target: "y", classification: false, config: c)
            XCTAssertEqual(e.prep.featureNames.count, e.Xtrain.cols)
            XCTAssertTrue(e.Xtest.data.allSatisfy(\.isFinite))
            XCTAssertGreaterThan(try e.crossValidate(.single("lightgbm", [:])).mean["R2"]!, 0.3, "\(p)")
        }
        for t in [PowerTransform.quantile] { for n in Normalization.allCases {
            var d = PrepConfig(); d.transformation = t; d.normalization = n
            XCTAssertTrue(try Experiment(table: mixed(), target: "y", classification: false, config: d).Xtest.data.allSatisfy(\.isFinite))
        } }
    }
    func testPreprocessingDoesNotSeeHoldout() throws {
        var t = mixed()
        let e = try Experiment(table: t, target: "y", classification: false, config: PrepConfig())
        // Changing only holdout rows must not change anything learned.
        var b = t["b"]!.numbers
        for i in e.testRows { b[i] = 1e6 }
        t.columns[1] = Column(name: "b", values: .numeric(b))
        var c = PrepConfig(); c.normalization = .zscore
        let x = try Experiment(table: mixed(), target: "y", classification: false, config: c), z = try Experiment(table: t, target: "y", classification: false, config: c)
        XCTAssertEqual(x.Xtrain, z.Xtrain)
    }
    func testGroupFoldsNeverSplitAGroup() throws {
        let g = (0..<100).map { "g\($0 % 13)" }, f = Folds.make([Double](repeating: 0, count: 100), .regression, count: 5, strategy: .group, groups: g, seed: 1)
        for a in f.indices { for b in f.indices where a != b { XCTAssertTrue(Set(f[a].map { g[$0] }).isDisjoint(with: f[b].map { g[$0] })) } }
        XCTAssertEqual(f.joined().sorted(), Array(0..<100))
    }

    // MARK: Ensembles, tuning, persistence

    func testEnsemblesAndSaving() throws {
        for (e, k) in [(try elongation(), "R2"), (try iris(), "Accuracy")] {
            let a = Recipe.single("dt", ["max_depth": 4]), b = Recipe.single("ridge", [:])
            for r in [Recipe.bagging(a, count: 10), .boosting(a, count: 10), .blend([a, b], weights: [2, 1]), .stack([a, b], meta: b, passthrough: true)] {
                let cv = try e.crossValidate(r)
                // One split of a small file can be a hard one, so three different splits are averaged.
                let more = try [1, 2].map { seed in try (k == "R2" ? elongation { $0.seed = seed } : iris { $0.seed = seed }).crossValidate(r).mean[k]! }
                XCTAssertGreaterThan((cv.mean[k]! + more[0] + more[1]) / 3, k == "R2" ? 0.3 : 0.8, r.title(e.objective))
                let m = try e.train(r, cv: cv)
                let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
                defer { try? FileManager.default.removeItem(at: url) }
                try m.save(to: url)
                let back = try TrainedModel.load(url)
                XCTAssertEqual(try m.predict(e.features).map(\.value), try back.predict(e.features).map(\.value))
            }
        }
    }
    func testTuningNeverReturnsWorse() throws {
        let e = try elongation(), m = Metric.regression.first { $0.id == "RMSE" }!
        for s in TuneOptions.Search.allCases {
            var o = TuneOptions(metric: m); o.search = s; o.iterations = 15
            var trials = [TrialRecord]()
            let (_, cv) = try e.tune("gbr", options: o) { trials.append($0) }
            // Both sides on the new folds, where the winner is chosen.
            XCTAssertLessThanOrEqual(cv.mean["RMSE"]!, try e.crossValidate(.single("gbr", [:]), fresh: true).mean["RMSE"]! + 1e-9)
            print("TUNE", s.rawValue, trials[0].score, "->", cv.mean["RMSE"]!)
        }
    }
    func testBlendSelectionImproves() throws {
        let e = try elongation(), m = Metric.regression.first { $0.id == "RMSE" }!
        var rows = [LeaderboardRow]()
        try e.compare(["et", "catboost", "svm", "kr", "ridge"]) { rows.append($0) }
        let b = try XCTUnwrap(e.bestBlend(rows, metric: m))
        let best = rows.compactMap { $0.result?.mean["RMSE"] }.min()!, v = try e.crossValidate(b).mean["RMSE"]!
        print("BLEND best single", best, "blend", v)
        XCTAssertLessThanOrEqual(v, best * 1.01)
    }
    func testIntervalsCover() throws {
        let e = try elongation(), r = Recipe.single("et", [:]), m = try e.train(r, cv: try e.crossValidate(r))
        let p = try m.predict(e.features.select(rows: e.testRows), coverage: 0.9)
        let hit = zip(p, e.yTest).filter { $0.interval!.contains($1) }.count
        print("COVERAGE", Double(hit) / Double(p.count))
        XCTAssertGreaterThan(Double(hit) / Double(p.count), 0.8)
        XCTAssertGreaterThan(try e.finalize(m).predict(e.features).count, 0)
    }

    // MARK: Explanations

    func testTreeShapMatchesBruteForce() throws {
        var r = SeededRandom(9)
        let X = Matrix(rows: 80, cols: 4, data: (0..<320).map { _ in r.normal() }), y = (0..<80).map { X[$0, 0] * X[$0, 1] + X[$0, 2] }
        var o = GrowOptions(); o.maxDepth = 4
        let t = TreeLearners.forest(X, y, .regression, w: nil, count: 3, bootstrap: true, options: o, seed: 1)
        let s = Explainer.trees(t, X, 0, ["a", "b", "c", "d"], .regression)
        // Exact Shapley values from every coalition.
        func value(_ tr: Tree, _ n: Int, _ x: [Double], _ on: Int) -> Double {
            if tr.feature[n] < 0 { return tr.values[n] }
            let f = Int(tr.feature[n]), l = Int(tr.left[n]), q = Int(tr.right[n])
            if on & (1 << f) != 0 { return value(tr, x[f] <= tr.threshold[n] ? l : q, x, on) }
            return (tr.cover[l] * value(tr, l, x, on) + tr.cover[q] * value(tr, q, x, on)) / (tr.cover[l] + tr.cover[q])
        }
        let fact = [1.0, 1, 2, 6, 24]
        for i in 0..<10 {
            let x = X.row(i), v = (0..<16).map { m in t.trees.reduce(0) { $0 + value($1, 0, x, m) } / 3 }
            for j in 0..<4 {
                var phi = 0.0
                for m in 0..<16 where m & (1 << j) == 0 { let c = m.nonzeroBitCount; phi += fact[c] * fact[3 - c] / 24 * (v[m | (1 << j)] - v[m]) }
                XCTAssertEqual(s.values[i, j], phi, accuracy: 1e-9)
            }
        }
    }
    func testExplanationsAddUp() throws {
        for (e, ids) in [(try elongation(), ["et", "catboost", "lr", "svm"]), (try iris(), ["rf", "lr", "knn"])] {
            for id in ids {
                let m = try e.train(.single(id, [:])), X = e.Xtest.selectRows([0, 1, 2])
                let s = Explainer.shap(m, X, background: e.Xtrain)
                XCTAssertEqual(s.features.count, X.cols)
                for i in 0..<3 { XCTAssertEqual(s.base + s.values.row(i).reduce(0, +), m.output(X)[i, 0], accuracy: 1e-6, id) }
            }
        }
    }
    func testDiagnosticsProduceData() throws {
        let c = try iris(), r = Recipe.single("rf", ["n_estimators": 20]), m = try c.train(r), P = m.output(c.Xtest), acc = Metric.classification[0]
        XCTAssertFalse(Diagnostics.roc(c.yTest, P, c.classes).isEmpty)
        XCTAssertFalse(Diagnostics.precisionRecall(c.yTest, P, c.classes).isEmpty)
        XCTAssertFalse(Diagnostics.threshold(c.yTest, P, positive: 1).isEmpty)
        XCTAssertFalse(Diagnostics.calibration(c.yTest, P, positive: 1).isEmpty)
        XCTAssertEqual(try Diagnostics.boundary(c, r).cells.count, 3600)
        XCTAssertEqual(try Diagnostics.learningCurve(c, r, acc).count, 14)
        XCTAssertFalse(try Diagnostics.validationCurve(c, "rf", [:], Catalog.find("rf", c.objective)!.space[1], acc).isEmpty)
        XCTAssertEqual(try Diagnostics.featureElimination(c, r, acc).order.count, 4)
        XCTAssertEqual(Diagnostics.tsneMap(c.Xtrain, c.yTrain.map { "\($0)" }).count, c.Xtrain.rows)
        XCTAssertEqual(Diagnostics.radViz(c.Xtrain, c.yTrain.map { "\($0)" }, c.prep.featureNames).anchors.count, 4)
        XCTAssertFalse(Diagnostics.cooks(try elongation()).isEmpty)
        XCTAssertEqual(DataProfile(try Samples.table("generation.csv")).rows, 2000)
    }

    // MARK: Clustering, generation, inverse design

    func testEveryClusteringMethod() throws {
        let t = try Samples.table("iris.csv").dropping(["variety"]), s = try ClusterStudy(table: t, config: PrepConfig())
        for a in ClusterAlgorithm.all {
            let m = try s.fit(a.id, k: 3)
            print("CLU", a.id, m.model.clusterCount, m.scores["Silhouette"] ?? .nan)
            XCTAssertEqual(m.model.labels.count, 150, a.name)
            XCTAssertGreaterThanOrEqual(m.model.clusterCount, a.id == "meanshift" || a.id == "dbscan" || a.id == "optics" ? 1 : 2, a.name)
            XCTAssertEqual(try m.score(t).columns.last!.count, 150)
        }
        XCTAssertEqual(try s.tune("kmeans", range: 2...5, supervised: nil, folds: 3) { _, _ in }, 2)
    }
    func testGeneratorsKeepShape() throws {
        let t = mixed().dropping(["y"])
        var o = GeneratorOptions(); o.epochs = 60; o.hidden = [32]
        for g in Generator.allCases {
            let s = try Synthesizer.generate(t, g, count: 500, options: o)
            XCTAssertEqual(s.rowCount, 500); XCTAssertEqual(s.names, t.names)
            XCTAssertTrue(Set(s["color"]!.strings.compactMap { $0 }).isSubset(of: ["red", "green", "blue"]))
            XCTAssertTrue(s["b"]!.numbers.allSatisfy { $0 >= t["b"]!.numbers.min()! - 1e-9 && $0 <= t["b"]!.numbers.max()! + 1e-9 })
            print("GEN", g.rawValue, "mean", Stats.mean(s["b"]!.numbers), "std", Stats.std(s["b"]!.numbers))
        }
        let e = try Samples.table("Elongation_tiny_regression.csv"), s = try Synthesizer.generate(e, .copula, count: 3000)
        XCTAssertEqual(Stats.correlation(s["C"]!.numbers, s["SI"]!.numbers), Stats.correlation(e["C"]!.numbers, e["SI"]!.numbers), accuracy: 0.15)
    }
    func testInverseDesignReachesTarget() throws {
        let t = mixed(), e = try Experiment(table: t, target: "y", classification: false, config: PrepConfig())
        let m = try e.train(.single("lr", [:]))
        var q = DesignRequest(goal: .reach(5)); q.fixed = ["color": "blue"]; q.bounds = ["b": 0...1]; q.plausibility = 0.05
        let r = try InverseDesigner.optimize(m, reference: t, q)
        XCTAssertEqual(r.predictions[0], 5, accuracy: 0.6)
        XCTAssertTrue(r.suggestions["color"]!.strings.allSatisfy { $0 == "blue" })
        XCTAssertTrue(r.suggestions["b"]!.numbers.allSatisfy { (0...1).contains($0) })
    }

    // MARK: Honest scores and safe inputs

    func testSeparatorIsFoundOutsideQuotes() throws {
        XCTAssertEqual(try Table.parse(Data("\"a;b;c\",value\n1,2\n".utf8)).names, ["a;b;c", "value"])
        XCTAssertEqual(try Table.parse(Data("\"one\ntwo, three\";value\n1,5;2\n".utf8)).names, ["one\ntwo, three", "value"])
    }
    func testMetricEdgeCases() {
        XCTAssertTrue(Metrics.auc([0, 1, 1], [0.1, .nan, 0.3]).isNaN)
        XCTAssertEqual(Metrics.regression([2, 2], [2, 2])["R2"], 1)
        XCTAssertEqual(Metrics.regression([2, 2], [2, 3])["R2"], 0)
    }
    func testUnlimitedDepthIsPartOfTheSearch() {
        let d = Catalog.find("rf", .regression)!.space.first { $0.id == "max_depth" }!
        XCTAssertEqual(d.toUnit(0), 1); XCTAssertEqual(d.fromUnit(1), 0)
        XCTAssertEqual(d.fromUnit(0), 2); XCTAssertEqual(d.fromUnit(d.toUnit(9)), 9)
    }
    /// The judge is pure noise, so no cluster count may predict it.
    func testClusterJudgeIsNotAnInput() throws {
        var r = SeededRandom(8)
        let t = Table(columns: ["a", "b", "judge"].map { n in Column(name: n, values: .numeric((0..<200).map { _ in r.normal() })) })
        let s = try ClusterStudy(table: t, config: PrepConfig()), r2 = Metric.regression.first { $0.id == "R2" }!
        _ = try s.tune("kmeans", range: 2...4, supervised: ("judge", false, "lr", r2), folds: 5) { _, v in XCTAssertLessThan(v, 0.3) }
        XCTAssertFalse(try s.excluding("judge").prep.featureNames.contains("judge"))
    }
    /// Every group has its own random level. A model that sees a row's group in training can look good without learning anything.
    func testGroupsStayWhole() throws {
        var r = SeededRandom(4)
        let level = (0..<40).map { _ in r.normal() }, mark = (0..<40).map { _ in r.normal() }, g = (0..<400).map { $0 / 10 }
        let t = Table(columns: [Column(name: "batch", values: .text(g.map { "b\($0)" })), Column(name: "mark", values: .numeric(g.map { mark[$0] })),
                                Column(name: "y", values: .numeric(g.map { level[$0] + 0.1 * r.normal() }))])
        func r2(_ s: FoldStrategy, _ recipe: Recipe) throws -> Double {
            var c = PrepConfig(); c.folds = 5; c.foldStrategy = s; c.groupColumn = s == .group ? "batch" : nil
            let e = try Experiment(table: t, target: "y", classification: false, config: c)
            if s == .group {
                XCTAssertEqual(e.prep.featureNames, ["mark"])
                for f in try e.folds(5) { XCTAssertTrue(Set(f.groups!).isDisjoint(with: f.rows.map { "b\(g[e.trainRows[$0]])" })) }
            }
            return try e.crossValidate(recipe).mean["R2"]!
        }
        let stack = Recipe.stack([.single("rf", [:]), .single("knn", [:])], meta: .single("ridge", [:]), passthrough: false)
        XCTAssertGreaterThan(try r2(.kfold, .single("rf", [:])), 0.8)
        XCTAssertLessThan(try r2(.group, .single("rf", [:])), 0.3)
        XCTAssertLessThan(try r2(.group, stack), 0.3)
    }
    func testFoldsFitTheirOwnTargetTransform() throws {
        let e = try elongation { $0.targetTransform = .yeoJohnson }, fs = try e.folds(5)
        XCTAssertGreaterThan(Set(fs.map(\.scaler.lambda)).count, 1)
        let cv = try e.crossValidate(.single("ridge", [:]))
        let pooled = Metrics.score(e.yTrain, e.restore(cv.outOfFold), e.objective)["R2"]!
        XCTAssertEqual(pooled, cv.mean["R2"]!, accuracy: 0.1)
    }
    func testPredictionRejectsBadInput() throws {
        let t = mixed(), e = try Experiment(table: t, target: "y", classification: false, config: PrepConfig())
        let r = Recipe.single("lr", [:]), m = try e.train(r, cv: try e.crossValidate(r)), row = t.select(rows: [1])
        XCTAssertNoThrow(try m.predict(row, coverage: 0.9))
        for q in [0, 1, .nan, .infinity] { XCTAssertThrowsError(try m.predict(row, coverage: q)) }
        let bad = Table(columns: row.columns.map { $0.name == "b" ? Column(name: "b", values: .numeric([.infinity])) : $0 })
        XCTAssertThrowsError(try m.predict(bad))
    }
    func testBatchedWorkMatchesDirectWork() throws {
        var r = SeededRandom(6)
        let X = Matrix(rows: 5000, cols: 3, data: (0..<15000).map { _ in r.normal() }), y = (0..<5000).map { X[$0, 0] }
        let m = try Catalog.find("svm", .regression)!.train(X.selectRows(Array(0..<300)), Array(y[..<300]), .regression)
        let all = m.predict(X), tail = m.predict(X.selectRows([4999, 2048, 2047]))
        for (i, k) in [4999, 2048, 2047].enumerated() { XCTAssertEqual(all[k, 0], tail[i, 0], accuracy: 1e-9) }
        let S = X.selectRows(Array(0..<400)), D = pairwiseSquared(S, S)
        for (i, n) in Smote.nearest(S, 5).enumerated() { XCTAssertEqual(n, Array((0..<400).filter { $0 != i }.sorted { D[i, $0] < D[i, $1] }.prefix(5))) }
    }
    func testGeneratorKeepsEmptyColumns() throws {
        var t = mixed().dropping(["y"])
        t.columns.insert(Column(name: "empty", values: .numeric([Double](repeating: .nan, count: t.rowCount))), at: 1)
        let s = try Synthesizer.generate(t, .copula, count: 50)
        XCTAssertEqual(s.names, t.names); XCTAssertEqual(s["empty"]!.missing, 50)
    }
    func testDesignRespectsWholeNumbersAndGaps() throws {
        var r = SeededRandom(2)
        let n = (0..<200).map { _ in Double(r.int(10)) }, a = (0..<200).map { _ in r.normal() }
        let t = Table(columns: [Column(name: "n", values: .numeric(n)), Column(name: "a", values: .numeric(a.enumerated().map { $0.offset == 0 ? .nan : $0.element })),
                                Column(name: "y", values: .numeric((0..<200).map { n[$0] + a[$0] }))])
        let m = try Experiment(table: t, target: "y", classification: false, config: PrepConfig()).train(.single("lr", [:]))
        var q = DesignRequest(goal: .maximize); q.bounds = ["n": 2.2...4.8]; q.fixed = ["a": ""]; q.generations = 20
        let d = try InverseDesigner.optimize(m, reference: t, q)
        XCTAssertTrue(d.suggestions["n"]!.numbers.allSatisfy { $0 == 3 || $0 == 4 })
        XCTAssertEqual(d.suggestions["a"]!.missing, d.suggestions.rowCount)
        q.bounds = ["n": 2.2...2.8]
        XCTAssertThrowsError(try InverseDesigner.optimize(m, reference: t, q))
    }

    // MARK: Correlation

    func testCorrelationAgainstSciPy() {
        let a: [Double] = [1, 2, 2, 3, 5, 8, 13, 4], b: [Double] = [2, 1, 4, 4, 6, 5, 30, 3]
        XCTAssertEqual(CorrelationMap.pearson(a, b), 0.8865148239113613, accuracy: 1e-9)
        XCTAssertEqual(CorrelationMap.pearson(CorrelationMap.ranks(a), CorrelationMap.ranks(b)), 0.8373493975903614, accuracy: 1e-9)
        XCTAssertEqual(CorrelationMap.kendall(a, b), 0.6666666666666666, accuracy: 1e-9)
        XCTAssertEqual(CorrelationMap.cramer([0, 0, 0, 0, 1, 1, 1, 1, 2, 2], [0, 0, 0, 1, 1, 1, 1, 0, 1, 1]), 0.41457809879442503, accuracy: 1e-9)
        XCTAssertTrue(CorrelationMap.pearson([1, 2, 3, 4], [0.1, 0.1, 0.1, 0.1]).isNaN)
    }
    func testCorrelationMap() {
        var r = SeededRandom(4)
        let n = 600, x = (0..<n).map { _ in r.normal() }, e = (0..<n).map { _ in r.normal() }, k = x.map { $0 > 0.5 ? "high" : ($0 < -0.5 ? "low" : "middle") }
        let t = Table(columns: [Column(name: "x", values: .numeric(x)), Column(name: "noise", values: .numeric(e)), Column(name: "curve", values: .numeric(x.map { $0 * $0 })),
                                Column(name: "gaps", values: .numeric(x.enumerated().map { $0.offset % 7 == 0 ? .nan : -exp($0.element) })), Column(name: "class", values: .text(k)),
                                Column(name: "id", values: .text((0..<n).map { "r\($0)" }))])
        for m in CorrelationMethod.allCases {
            let c = CorrelationMap(t, m), at = Dictionary(uniqueKeysWithValues: c.names.enumerated().map { ($1, $0) })
            XCTAssertEqual(c.names, ["x", "noise", "curve", "gaps"] + (m == .association ? ["class"] : []))
            for i in c.names.indices { XCTAssertEqual(c.values[i, i], 1); for j in c.names.indices { XCTAssertEqual(c.values[i, j], c.values[j, i]); XCTAssertLessThanOrEqual(abs(c.values[i, j]), 1) } }
            XCTAssertLessThan(abs(c.values[at["x"]!, at["noise"]!]), 0.2)
            let gaps = c.values[at["x"]!, at["gaps"]!], curve = c.values[at["x"]!, at["curve"]!]
            if m == .spearman || m == .kendall { XCTAssertEqual(gaps, -1, accuracy: 1e-9) }     // falls steadily, in every row where both are known
            if m == .distance { XCTAssertGreaterThan(curve, 0.35) } else { XCTAssertLessThan(abs(curve), 0.3) }
            if m == .association { XCTAssertGreaterThan(c.values[at["x"]!, at["class"]!], 0.8) }
            XCTAssertEqual(c.similarOrder().sorted(), Array(c.names.indices)); XCTAssertEqual(c.order(by: "x")?.first, at["x"])
        }
    }

    func testCorrelationKeepsTheTarget() {
        var r = SeededRandom(6)
        let t = Table(columns: (0..<120).map { j in Column(name: "c\(j)", values: .numeric((0..<50).map { _ in r.uniform() })) })
        let c = CorrelationMap(t, .pearson, keeping: "c119")
        XCTAssertEqual(c.names, (0..<99).map { "c\($0)" } + ["c119"]); XCTAssertEqual(c.leftOut, 20)
        XCTAssertEqual(CorrelationMap(t, .pearson, keeping: "c5").names, (0..<100).map { "c\($0)" })
    }

    // MARK: Trust

    func testRepeatedFoldsAndBaseline() throws {
        let e = try elongation { $0.repeatBelow = 500 }, r = Recipe.single("ridge", [:])
        XCTAssertEqual(e.scheme.repeats, 5)
        let cv = try e.crossValidate(r), b = try e.baseline()
        XCTAssertEqual(cv.folds.count, 25); XCTAssertEqual(b.folds.count, 25); XCTAssertEqual(cv.repeats, 5)
        XCTAssertEqual(cv.evaluated, Array(0..<e.trainRows.count))        // each row once, from the first repeat
        XCTAssertEqual(b.mean["R2"]!, 0, accuracy: 0.15); XCTAssertLessThanOrEqual(b.mean["R2"]!, 0)
        XCTAssertEqual(try e.crossValidate(r).mean, cv.mean)
        XCTAssertNotEqual(try e.crossValidate(r, fresh: true).mean["R2"], cv.mean["R2"])
        let c = try iris().baseline()
        XCTAssertEqual(c.mean["Accuracy"]!, 1.0 / 3, accuracy: 0.05); XCTAssertEqual(c.mean["LogLoss"]!, log(3), accuracy: 0.05)
    }
    func testTies() throws {
        let e = try Experiment(table: mixed(), target: "y", classification: false, config: PrepConfig()), m = Metric.regression[0]
        let good = try e.crossValidate(.single("lr", [:])), same = try e.crossValidate(.single("ridge", [:])), bad = try e.baseline()
        XCTAssertEqual(good.tied(with: good, on: m), true)
        XCTAssertEqual(good.tied(with: bad, on: m), false)
        XCTAssertNil(good.tied(with: try e.crossValidate(.single("ridge", [:]), folds: 5), on: m))
        print("TIE lr/ridge", good.mean["R2"]!, same.mean["R2"]!, same.tied(with: good, on: m) as Any)
        for (v, t) in [(9.0, 2.262), (24.0, 2.064)] { XCTAssertEqual(Stats.tCritical(v), t, accuracy: 0.01) }
    }
    func testGroupFoldsChangeWithTheSeed() {
        let g = (0..<120).map { "g\($0 % 24)" }, y = [Double](repeating: 0, count: 120)
        let a = Folds.make(y, .regression, count: 5, strategy: .group, groups: g, seed: 1), b = Folds.make(y, .regression, count: 5, strategy: .group, groups: g, seed: 2)
        XCTAssertNotEqual(a, b); XCTAssertEqual(a, Folds.make(y, .regression, count: 5, strategy: .group, groups: g, seed: 1))
        for f in [a, b] {
            XCTAssertEqual(f.joined().sorted(), Array(0..<120))
            for i in f.indices { XCTAssertTrue(Set(f[i].map { g[$0] }).isDisjoint(with: Folds.others(f, i).map { g[$0] })) }
        }
    }
    func testDataChecks() throws {
        func kinds(_ t: Table, _ target: String, _ c: Bool) -> [DataCheck] { DataChecks.run(t, profile: DataProfile(t), target: target, classification: c) }
        let el = kinds(try Samples.table("Elongation_tiny_regression.csv"), "Elong", false)
        XCTAssertTrue(el.contains { $0.kind == .rowNumber && $0.column == "PB" }, "\(el)")
        // Sorted by class and easy to predict, but nothing is wrong with it.
        let ir = kinds(try Samples.table("iris.csv"), "variety", true)
        XCTAssertFalse(ir.contains { $0.kind == .rowOrder || $0.kind == .givesAnswer || $0.kind == .rowNumber }, "\(ir)")
        var t = mixed()
        XCTAssertFalse(kinds(t, "y", false).contains { $0.kind == .givesAnswer || $0.kind == .rowOrder || $0.kind == .hiddenMissing })
        t.columns.insert(Column(name: "copy", values: .numeric(t["y"]!.numbers.map { 2 * $0 + 1 })), at: 0)
        t.columns[2] = Column(name: "b", values: .numeric(t["b"]!.numbers.enumerated().map { $0.offset % 20 == 0 ? -999 : $0.element }))
        let k = kinds(t, "y", false)
        XCTAssertTrue(k.contains { $0.kind == .givesAnswer && $0.column == "copy" }, "\(k)")
        XCTAssertTrue(k.contains { $0.kind == .hiddenMissing && $0.column == "b" }, "\(k)")
    }
    func testTrustReview() throws {
        let e = try elongation { $0.ignored = ["PB"] }, r = Recipe.single("lr", [:]), cv = try e.crossValidate(r)
        let p = Trust.review(try e.train(r, cv: cv), cv: cv, in: e, checks: [])
        XCTAssertNotEqual(p.first?.level, .good, "Without the row number this sample cannot be predicted: \(p)")
        let i = try iris(), c = try i.crossValidate(.single("lr", [:])), q = Trust.review(try i.train(.single("lr", [:]), cv: c), cv: c, in: i, checks: [])
        XCTAssertEqual(q.first?.level, .good)
    }
    func testBlendTakesTunedModels() throws {
        let e = try elongation(), m = Metric.regression[0]
        let rows = try [Recipe.single("et", [:]), .single("et", ["max_depth": 5]), .single("ridge", ["alpha": 3])].enumerated().map { i, r in LeaderboardRow(id: "\(i)", name: "\(i)", recipe: r, result: try e.crossValidate(r, fresh: i > 0), failure: nil) }
        XCTAssertNotNil(e.bestBlend(rows, metric: m))
    }

    // MARK: Speed

    func testSpeedOnLargerData() throws {
        var r = SeededRandom(3)
        let n = 100_000, p = 30
        let X = Matrix(rows: n, cols: p, data: (0..<(n * p)).map { _ in r.normal() })
        let y = (0..<n).map { X[$0, 0] * X[$0, 1] + sin(X[$0, 2]) + 0.3 * r.normal() > 0 ? 1.0 : 0.0 }
        let o = Objective.classification(classes: 2)
        for id in ["lightgbm", "xgboost", "catboost", "rf", "lr"] {
            let s = Date(), m = try Catalog.find(id, o)!.train(X, y, o)
            print("SPEED 100k x 30", id, String(format: "%.2fs", Date().timeIntervalSince(s)), "AUC", Metrics.auc(y, m.predict(X).column(1)))
        }
    }
}
