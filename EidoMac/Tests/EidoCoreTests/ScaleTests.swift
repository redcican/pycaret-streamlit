import XCTest
@testable import EidoCore

/// Problems found by running real files of up to 2 million rows.
final class ScaleTests: XCTestCase {
    private func data(_ n: Int, _ p: Int, classes: Int = 0, seed: Int = 1) -> (Matrix, [Double]) {
        var r = SeededRandom(seed)
        let X = Matrix(rows: n, cols: p, data: (0..<(n * p)).map { _ in r.normal() })
        let y = (0..<n).map { i -> Double in
            let v = X[i, 0] * X[i, 1] + sin(X[i, 2]) + 0.2 * r.normal()
            return classes == 0 ? v : Double(min(classes - 1, max(0, Int((v + 2) / 4 * Double(classes)))))
        }
        return (X, y)
    }

    /// Stop used to wait for the running fit to finish.
    func testStopEndsAFitEarly() async throws {
        let (X, y) = data(60_000, 20, classes: 5), o = Objective.classification(classes: 5)
        for id in ["catboost", "rf", "gbr", "mlp", "ada", "rbfsvm", "lr"] {
            let a = Catalog.find(id, o)!, params: Params = ["n_estimators": 3000, "epochs": 3000, "max_depth": id == "rf" ? 0 : 6]
            let job = Task.detached { try a.train(X, y, o, params: params.filter { a.defaults[$0.key] != nil }) }
            try await Task.sleep(for: .milliseconds(id == "lr" ? 5 : 400))
            let t = Date(); job.cancel()
            let r = await job.result
            XCTAssertLessThan(Date().timeIntervalSince(t), 1.5, id)
            if case .failure(let e) = r { XCTAssertTrue(e is CancellationError, id) } else { XCTFail("\(id) finished") }
        }
        let job = Task.detached { try Clusterers.fit("ap", X, k: 3) }
        try await Task.sleep(for: .milliseconds(300))
        let t = Date(); job.cancel(); _ = await job.result
        XCTAssertLessThan(Date().timeIntervalSince(t), 1.5)
    }

    /// Stopping a comparison must not list the unfinished model as failed.
    func testStoppedComparisonAddsNoRow() async throws {
        let (X, y) = data(60_000, 10)
        let t = Table(columns: (0..<10).map { Column(name: "x\($0)", values: .numeric(X.column($0))) } + [Column(name: "y", values: .numeric(y))])
        let e = try Experiment(table: t, target: "y", classification: false, config: PrepConfig())
        final class Box: @unchecked Sendable { var rows = [LeaderboardRow]() }
        let box = Box()
        let job = Task.detached { try e.compare(["catboost"]) { box.rows.append($0) } }
        try await Task.sleep(for: .milliseconds(200)); job.cancel(); _ = await job.result
        XCTAssertTrue(box.rows.isEmpty)
    }

    /// Stop during the k-means start of a mixture left rows without a label, which crashed the app.
    func testStoppedMixtureDoesNotCrash() async {
        let (X, _) = data(500, 3)
        let labels = await Task.detached { () -> [Int] in
            withUnsafeCurrentTask { $0?.cancel() }
            XCTAssertTrue(Stop.requested)
            XCTAssertTrue(Clusterers.kMeans(X, k: 3, seed: 1).labels.allSatisfy { (0..<3).contains($0) })
            return Clusterers.mixture(X, k: 3, seed: 1)
        }.value
        XCTAssertEqual(labels.count, 500)
    }

    /// Folds are cached. Ones that were being prepared when Stop was pressed must not be used by the next model.
    func testStoppedFoldsAreNotKept() async throws {
        let (X, y) = data(3000, 3)
        let t = Table(columns: (0..<3).map { Column(name: "x\($0)", values: .numeric(X.column($0))) } + [Column(name: "y", values: .numeric(y))])
        var c = PrepConfig(); c.binFeatures = ["x0"]; c.clusterFeature = true
        let e = try Experiment(table: t, target: "y", classification: false, config: c), fresh = try Experiment(table: t, target: "y", classification: false, config: c)
        let r = await Task.detached { () -> Result<Int, Error> in
            withUnsafeCurrentTask { $0?.cancel() }
            return Result { try e.folds(3).count }
        }.result
        if case .success(.failure(let error)) = r { XCTAssertTrue(error is CancellationError) } else { XCTFail("The folds were kept") }
        XCTAssertEqual(try e.folds(3).map(\.X.data), try fresh.folds(3).map(\.X.data))
    }

    /// Nodes with few rows take a shortcut. It has to pick the split that a full search picks.
    func testSmallNodesSplitLikeAFullSearch() {
        for classes in [0, 4] {
            let (X, y) = data(100, 6, classes: classes, seed: 5), o: Objective = classes == 0 ? .regression : .classification(classes: classes)
            var opt = GrowOptions(); opt.maxDepth = 1
            let K = max(1, classes), g = TreeGrower(binned: BinnedMatrix(X), options: opt, classes: classes), stats = RowStats.of(y, o, nil)
            func t(_ i: Int, _ k: Int) -> Double { classes == 0 ? y[i] : (Int(y[i]) == k ? 1 : 0) }
            for size in [4, 9, 20, 40] {
                let rows = (0..<size).map { Int32($0 * 2) }, tree = g.grow(rows: rows, stats: stats, seed: 1)
                var best = -Double.infinity
                for j in 0..<6 { for cut in rows.map({ X[Int($0), j] }) {
                    var s = 0.0
                    for side in [rows.filter { X[Int($0), j] <= cut }, rows.filter { X[Int($0), j] > cut }] where !side.isEmpty {
                        for k in 0..<K { let v = side.reduce(0) { $0 + t(Int($1), k) }; s += v * v / Double(side.count) }
                    }
                    best = max(best, s)
                } }
                var got = 0.0
                for leaf in 1...2 { for k in 0..<K { let v = tree.values[leaf * K + k]; got += v * v * tree.cover[leaf] } }
                XCTAssertEqual(got, best, accuracy: 1e-6 * max(1, abs(best)), "\(classes) classes, \(size) rows")
            }
        }
    }

    /// Sums are kept as whole numbers and large nodes are had by subtraction. Every leaf must still hold the weighted average of its rows.
    func testLeavesHoldWeightedAverages() {
        let (X, y) = data(3000, 6, seed: 8), (Z, c) = data(3000, 6, classes: 4, seed: 8)
        var r = SeededRandom(4)
        let w = (0..<3000).map { _ in Foundation.pow(10, -3 * r.uniform()) }, all = (0..<3000).map { Int32($0) }
        for leaves in [31, Int.max] {
            var o = GrowOptions(); o.maxLeaves = leaves; o.minSamplesLeaf = 5; o.maxDepth = 12
            let g = TreeGrower(binned: BinnedMatrix(X), options: o), t = g.grow(rows: all, stats: RowStats.of(y, .regression, w), seed: 1)
            var seen = 0
            g.eachLeaf { k, rows in
                seen += rows.count
                XCTAssertGreaterThanOrEqual(rows.count, 5); XCTAssertEqual(t.cover[k], Double(rows.count))
                for i in rows.prefix(3) { XCTAssertEqual(X.row(Int(i)).withUnsafeBufferPointer { t.leaf($0.baseAddress!) }, k) }
                let s = rows.reduce(0) { $0 + w[Int($1)] }
                XCTAssertEqual(t.values[k], rows.reduce(0) { $0 + w[Int($1)] * y[Int($1)] } / s, accuracy: 1e-5)
            }
            XCTAssertEqual(seen, 3000)
            let h = TreeGrower(binned: BinnedMatrix(Z), options: o, classes: 4), q = h.grow(rows: all, stats: RowStats.of(c, .classification(classes: 4), w), seed: 1)
            h.eachLeaf { k, rows in
                let s = rows.reduce(0) { $0 + w[Int($1)] }
                for m in 0..<4 { XCTAssertEqual(q.values[k * 4 + m], rows.reduce(0) { $0 + (Int(c[Int($1)]) == m ? w[Int($1)] : 0) } / s, accuracy: 1e-5) }
            }
        }
    }

    /// Two copies of a column split equally well. Which one comes first in the file must not decide.
    func testTiesDoNotFavorTheFirstColumn() {
        let (X, y) = data(300, 5), Z = Matrix(rows: 300, cols: 2, data: (0..<300).flatMap { [X[$0, 0], X[$0, 0]] })
        let g = TreeGrower(binned: BinnedMatrix(Z), options: GrowOptions()), rows = (0..<300).map { Int32($0) }, s = RowStats.of(y, .regression, nil)
        let used = g.grow(rows: rows, stats: s, seed: 3).feature.filter { $0 >= 0 }, share = Double(used.filter { $0 == 0 }.count) / Double(used.count)
        XCTAssertEqual(share, 0.5, accuracy: 0.15)
        XCTAssertEqual(g.grow(rows: rows, stats: s, seed: 3).feature.filter { $0 >= 0 }, used)
    }

    func testPairwiseDistancesAndLanes() {
        let (X, _) = data(700, 3), D = pairwiseSquared(X, X.selectRows(Array(0..<333)))
        for (i, j) in [(0, 0), (699, 332), (255, 256), (412, 7)] { XCTAssertEqual(D[i, j], (0..<3).reduce(0) { $0 + pow(X[i, $1] - X[j, $1], 2) }, accuracy: 1e-12) }
        XCTAssertEqual(pairwiseSquared(X, Matrix(rows: 0, cols: 3)).data.count, 0)
        for lanes in [1, 2, 3, 100] { XCTAssertEqual(parallelMap(10, lanes: lanes) { $0 * $0 }, (0..<10).map { $0 * $0 }) }
    }

    func testDuplicatesAreCountedByValue() {
        let t = Table(columns: [Column(name: "a", values: .numeric([1, 1, .nan, .nan, 0, -0.0, 2])), Column(name: "b", values: .text(["x", "x", nil, nil, "y", "y", "x"]))])
        XCTAssertEqual(DataProfile(t).duplicates, 3)
        // The same values in other columns are another row.
        XCTAssertEqual(DataProfile(Table(columns: [Column(name: "a", values: .numeric([1, 2])), Column(name: "b", values: .numeric([2, 1]))])).duplicates, 0)
    }

    /// The nearest rows come from matrix products. They have to be the ones that measuring every distance finds, ties included.
    func testNearestNeighborsAreExact() {
        for step in [0.0, 1.0] {        // whole numbers give many equal distances
            var (X, y) = data(9000, 4, classes: 3)
            if step > 0 { X.data = X.data.map { $0.rounded() } }
            let Q = X.selectRows(Array(stride(from: 5, to: 9000, by: 90))), T = X.selectRows(Array(0..<8500))
            y = Array(y.prefix(8500))
            let P = NeighborModel(X: T, y: y, k: 7, distanceWeighted: false, objective: .classification(classes: 3)).predict(Q)
            for i in 0..<Q.rows {
                let d = (0..<T.rows).map { r in (0..<4).reduce(0) { $0 + (Q[i, $1] - T[r, $1]) * (Q[i, $1] - T[r, $1]) } }
                let near = d.indices.sorted { (d[$0], $0) < (d[$1], $1) }.prefix(7)
                for c in 0..<3 { XCTAssertEqual(P[i, c], Double(near.filter { Int(y[$0]) == c }.count) / 7, accuracy: 1e-12) }
            }
        }
    }

    /// With a rare class the linear SVM gave probabilities that ranked worse than guessing.
    func testLinearSVMRanksARareClass() throws {
        var r = SeededRandom(4)
        let n = 20_000, X = Matrix(rows: n, cols: 6, data: (0..<(n * 6)).map { _ in r.normal() })
        let y = (0..<n).map { i in r.uniform() < sigmoid(-3 + 0.5 * X[i, 0] - 0.4 * X[i, 1]) ? 1.0 : 0.0 }, o = Objective.classification(classes: 2)
        let best = Metrics.auc(y, try Catalog.find("lr", o)!.train(X, y, o).predict(X).column(1))
        let svm = try Catalog.find("svm", o)!.train(X, y, o).predict(X).column(1)
        XCTAssertGreaterThan(Metrics.auc(y, svm), best - 0.1)
        XCTAssertEqual(Stats.mean(svm), Stats.mean(y), accuracy: 0.02)
    }

    /// Forests draw rows with repeats. As many draws as rows must not be taken for every row once.
    func testRepeatedRowsCountTwice() {
        let (X, y) = data(600, 5), b = BinnedMatrix(X), o = GrowOptions()
        var r = SeededRandom(9)
        let rows = (0..<600).map { _ in r.int(600) }.sorted()
        let tree = TreeGrower(binned: b, options: o).grow(rows: rows.map(Int32.init), stats: RowStats.of(y, .regression, nil), seed: 1)
        for leaf in tree.feature.indices where tree.feature[leaf] < 0 {
            let mine = rows.filter { i in X.row(i).withUnsafeBufferPointer { tree.leaf($0.baseAddress!) } == leaf }
            XCTAssertEqual(tree.cover[leaf], Double(mine.count))
            XCTAssertEqual(tree.values[leaf], Stats.mean(mine.map { y[$0] }), accuracy: 1e-9)
        }
        let whole = rows.reduce(0) { $0 + pow(y[$1] - Stats.mean(rows.map { y[$0] }), 2) }
        let left = rows.reduce(0) { s, i in s + pow(y[i] - tree.values[X.row(i).withUnsafeBufferPointer { tree.leaf($0.baseAddress!) }], 2) }
        XCTAssertLessThan(left, 0.35 * whole)
    }

    /// Scoring once rebuilt the whole target for every row, so ten times the rows took a hundred times as long.
    func testCrossValidationGrowsInStepWithRows() throws {
        let n = 150_000
        let a = (0..<n).map { Double($0 % 1000) }
        let t = Table(columns: [Column(name: "a", values: .numeric(a)), Column(name: "y", values: .numeric(a.map { 2 * $0 + 1 }))])
        let e = try Experiment(table: t, target: "y", classification: false, config: PrepConfig())
        XCTAssertEqual(e.yTrain, e.trainRows.map { e.y[$0] })
        XCTAssertEqual(e.yTest, e.testRows.map { e.y[$0] })
        let start = ProcessInfo.processInfo.systemUptime
        XCTAssertEqual(try e.baseline(folds: 3).mean["R2"]!, 0, accuracy: 0.01)
        XCTAssertGreaterThan(try e.crossValidate(.single("lr", [:]), folds: 3).mean["R2"]!, 0.999)
        XCTAssertLessThan(ProcessInfo.processInfo.systemUptime - start, 5)
    }

    /// A curve with a point per row froze the window. The shorter one must keep its shape and its ends.
    func testCurvesStayShortAndExact() {
        var r = SeededRandom(4)
        let n = 60_000, y = (0..<n).map { _ in Double(r.int(2)) }
        let p = y.map { min(1, max(0, 0.3 * $0 + 0.7 * r.uniform())) }
        let P = Matrix(rows: n, cols: 2, data: p.flatMap { [1 - $0, $0] })
        let c = Diagnostics.roc(y, P, ["a", "b"]), pr = Diagnostics.precisionRecall(y, P, ["a", "b"])
        XCTAssertLessThan(c.count, 1000); XCTAssertLessThan(pr.count, 2000)
        XCTAssertEqual([c.first!.x, c.first!.y, c.last!.x, c.last!.y], [0, 0, 1, 1])
        XCTAssertEqual(pr.last!.x, 1)
        let area = zip(c, c.dropFirst()).reduce(0) { $0 + ($1.1.x - $1.0.x) * ($1.0.y + $1.1.y) / 2 }
        XCTAssertEqual(area, Metrics.score(y, P, .classification(classes: 2))["AUC"]!, accuracy: 0.002)
    }
}
