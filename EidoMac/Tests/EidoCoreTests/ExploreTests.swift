import XCTest
@testable import EidoCore

/// Reference values come from scikit-learn 1.10 and SciPy 1.18 on the same numbers.
final class ExploreTests: XCTestCase {
    /// The same 300 rows as in the reference script, from a generator that is easy to repeat in Python.
    private static let rows: [[Double]] = {
        var s = 1
        func u() -> Double { s = (s * 1_103_515_245 + 12_345) % 2_147_483_648; return Double(s) / 2_147_483_648 }
        return (0..<300).map { _ in let a = u(), b = u(), c = u(), e = u(); return [a, b, a + 0.3 * c, e] }
    }()
    private func x(_ j: Int) -> [Double] { Self.rows.map { $0[j] } }
    private var y: [Double] {
        Self.rows.map { r -> Double in
            let bend: Double = r[1] - 0.5, a: Double = 3 * r[0], b: Double = 4 * bend * bend
            return a + b + 0.3 * r[3]
        }
    }
    private func table(classes: Bool) -> Table {
        let k = y.map { $0 > 2.4 ? "high" : ($0 > 1.5 ? "middle" : "low") }
        return Table(columns: (0..<4).map { Column(name: "x\($0)", values: .numeric(x($0))) } + [
            Column(name: "g", values: .text(x(0).map { "g\(Int($0 * 4))" })),
            Column(name: "y", values: classes ? .text(k) : .numeric(y))])
    }
    private func close(_ a: Double, _ b: Double, _ tolerance: Double = 1e-6, line: UInt = #line) { XCTAssertEqual(a, b, accuracy: abs(b) * tolerance + 1e-300, line: line) }

    func testTailsAgainstSciPy() {
        close(Significance.fTail(2.5, 3, 40), 0.07325435201794983); close(Significance.fTail(300, 1, 298), 5.528128283874153e-47)
        close(Significance.fTail(0.2, 5, 7), 0.9524164502214273); close(Significance.chiTail(3, 4), 0.5578254003710748)
        close(Significance.chiTail(40, 6), 4.5551495055892125e-07); close(Significance.chiTail(200, 3), 4.218541107192018e-43)
    }
    func testNumberTargetAgainstScikitLearn() throws {
        let s = try TargetStudy(table(classes: false), target: "y", classification: false), r = Dictionary(uniqueKeysWithValues: s.relations.map { ($0.name, $0) })
        let f = [2071.65556744, 2.45327624, 1369.02406203, 4.00920049], p = [3.33862936e-136, 0.118341096, 1.97607475e-113, 0.0461584741]
        let mi = [1.12495632, 0.0821856, 0.80149469, 0.02909097], vif = [13.10926929, 1.01348556, 13.12099267, 1.00862773]
        for j in 0..<4 {
            let q = r["x\(j)"]!
            close(q.statistic, f[j]); close(q.p, p[j]); XCTAssertEqual(q.mutual, mi[j], accuracy: 1e-5); close(q.inflation, vif[j], 1e-5); XCTAssertTrue(q.hasDirection)
        }
        close(r["g"]!.statistic, 458.7751453495628); close(r["g"]!.p, 6.257381422593228e-111); XCTAssertTrue(r["g"]!.inflation.isNaN)
        close(r["x1"]!.spearman, 0.08375204168935209)
        // x1 bends, so its correlation is near zero while other measures see it.
        XCTAssertLessThan(abs(r["x1"]!.correlation), 0.1); XCTAssertGreaterThan(r["x0"]!.alone, 0.7)
        XCTAssertEqual(RelationMeasure.correlation.sorted(s.relations).first?.name, "x0")
        XCTAssertEqual(RelationMeasure.rank.sorted(s.relations).last?.name, "g")          // no answer, so last
    }
    func testClassTargetAgainstScikitLearn() throws {
        let s = try TargetStudy(table(classes: true), target: "y", classification: true), r = Dictionary(uniqueKeysWithValues: s.relations.map { ($0.name, $0) })
        let f = [633.20518546, 1.95877249, 482.16820092, 0.86375927], p = [7.66467821e-108, 0.142849094, 5.38195035e-94, 0.422630539], mi = [0.72893691, 0.03649545, 0.68669816, 0.01153037]
        for j in 0..<4 { let q = r["x\(j)"]!; close(q.statistic, f[j]); close(q.p, p[j]); XCTAssertEqual(q.mutual, mi[j], accuracy: 1e-5); XCTAssertFalse(q.hasDirection) }
        let g = r["g"]!
        XCTAssertEqual(g.test, "Chi²"); close(g.statistic, 327.6149926050391); close(g.p, 9.823091249956712e-68); close(g.mutual, 0.64782322)
    }
    func testStudyOfAwkwardColumns() throws {
        let n = 60
        let t = Table(columns: [
            Column(name: "same", values: .numeric([Double](repeating: 0.1, count: n))), Column(name: "empty", values: .numeric([Double](repeating: .nan, count: n))),
            Column(name: "none", values: .text([String?](repeating: nil, count: n))), Column(name: "id", values: .text((0..<n).map { "r\($0)" })),
            Column(name: "a", values: .numeric((0..<n).map { $0 % 7 == 0 ? .nan : Double($0) })), Column(name: "b", values: .numeric((0..<n).map { 2 * Double($0) })),
            Column(name: "c", values: .numeric((0..<n).map { 4 * Double($0) + 1 })), Column(name: "y", values: .numeric((0..<n).map { Double($0 % 2) }))])
        for classes in [false, true] {
            let s = try TargetStudy(t, target: "y", classification: classes), r = Dictionary(uniqueKeysWithValues: s.relations.map { ($0.name, $0) })
            XCTAssertEqual(r.count, 7)
            for q in ["same", "empty", "none", "id"] { XCTAssertTrue(r[q]!.correlation.isNaN, q) }
            XCTAssertEqual(r["b"]!.inflation, .infinity); XCTAssertEqual(r["c"]!.inflation, .infinity)      // copies of each other
            XCTAssertTrue(r["b"]!.hasDirection); XCTAssertEqual(r["a"]!.rows, 51)
            for m in RelationMeasure.allCases { XCTAssertEqual(m.sorted(s.relations).count, 7) }
        }
        XCTAssertThrowsError(try TargetStudy(t, target: "id", classification: true))
        for a in t.columns { for b in t.columns where a.name != b.name { _ = PairStudy(a, b); _ = PairStudy(a, b, groupY: true) } }
    }
    func testPairPictures() {
        let t = table(classes: false), c = table(classes: true)
        guard case .scatter(let dots, let trend) = PairStudy(t["x0"]!, t["y"]!).picture else { return XCTFail() }
        XCTAssertEqual(dots.count, 300); XCTAssertEqual(trend.count, 20); XCTAssertEqual(trend.map(\.x), trend.map(\.x).sorted())
        XCTAssertEqual(PairStudy(t["x0"]!, t["x0"]!).slope, 1, accuracy: 1e-9)
        guard case .boxes(let boxes, let shares) = PairStudy(c["x0"]!, c["y"]!).picture else { return XCTFail() }
        XCTAssertEqual(boxes.map(\.rows).reduce(0, +), 300); XCTAssertEqual(boxes.count, 3)
        for b in boxes { XCTAssertTrue(b.low <= b.q1 && b.q1 <= b.median && b.median <= b.q3 && b.q3 <= b.high) }
        for (_, s) in Dictionary(grouping: shares, by: \.x) { XCTAssertEqual(s.reduce(0) { $0 + $1.y }, 1, accuracy: 1e-9) }
        guard case .shares(let parts) = PairStudy(c["g"]!, c["y"]!).picture else { return XCTFail() }
        for (_, s) in Dictionary(grouping: parts, by: \.group) { XCTAssertEqual(s.reduce(0) { $0 + $1.share }, 1, accuracy: 1e-9) }
        let x = [1.0, 1, 1, 1, 1, 1, 2, 2, 3, 4, 5, 6]
        XCTAssertEqual(PairStudy.bins(Array(x.indices), x, 4).flatMap { $0 }.count, 12)
    }
    func testDataMapAgainstScikitLearn() throws {
        let t = table(classes: true), m = try DataMap(t, .pca, without: ["y"])
        for (a, b) in zip(m.explained, [0.49241744, 0.27192628, 0.22593576, 0.00972052]) { XCTAssertEqual(a, b, accuracy: 1e-7) }
        XCTAssertEqual(m.spots.count, 300); XCTAssertEqual(m.names.count, 4)
        XCTAssertEqual(Set(m.points(t["y"]).map(\.series)), ["low", "middle", "high"])
        XCTAssertEqual(Set(m.points(t["x0"]).map(\.series)).count, 5)
        XCTAssertEqual(try DataMap(t, .tsne, without: ["y"]).spots.count, 300)
        XCTAssertThrowsError(try DataMap(t, .pca, without: ["x0", "x1", "x2"]))
    }
    func testUnusualRowsAgainstScikitLearn() throws {
        var t = table(classes: false).dropping(["y"])
        for (j, v) in [3.0, 3, -2, 3].enumerated() { var c = t.columns[j].numbers; c[7] = v; t.columns[j].values = .numeric(c) }
        let Z = try NumberBlock(t, without: [], limit: 1000).Z, l = UnusualRows.local(Z), f = UnusualRows.forest(Z)
        for (i, v) in [(0, 1.00951388), (7, 13.91868972), (50, 0.98637156), (299, 0.98151562)] { XCTAssertEqual(l[i], v, accuracy: 1e-5) }
        // The forest is random, so it is compared with the average of 20 forests.
        for (i, v) in [(0, 0.44682044), (7, 0.87152269), (50, 0.45662917), (299, 0.45550464)] { XCTAssertEqual(f[i], v, accuracy: 0.04) }
        XCTAssertEqual(Stats.mean(f), 0.47859385, accuracy: 0.015)
        for m in UnusualRows.Method.allCases {
            let u = try UnusualRows(t, m, without: [])
            XCTAssertEqual(u.entries.first?.row, 7); XCTAssertEqual(u.looked, 300); XCTAssertEqual(u.entries.count, 200)
            XCTAssertEqual(u.table(t).columns.count, 8); XCTAssertEqual(u.table(t)["Row"]!.numbers[0], 8)
        }
    }
}

/// Reading files and dates, and the settings that choose themselves.
final class FlowTests: XCTestCase {
    /// Scoring a file twice must not leave two columns with one name.
    func testScoringTwiceKeepsColumnNamesApart() throws {
        var r = SeededRandom(3)
        let t = Table(columns: ["a", "b"].map { Column(name: $0, values: .numeric((0..<60).map { Double($0 % 2) * 9 + r.normal() })) })
        let s = try ClusterStudy(table: t, config: PrepConfig())
        let c = try s.fit("kmeans", k: 2)
        let once = try c.score(t), twice = try c.score(once)
        XCTAssertEqual(once.names, ["a", "b", "Cluster"]); XCTAssertEqual(twice.names, ["a", "b", "Cluster", "Cluster_"])
        XCTAssertEqual(twice["Cluster"], once["Cluster"])
    }
    func testDatesInManyForms() {
        let want = Dates.Stamp(year: 2024, month: 3, day: 31, hour: 14, minute: 5, second: 0)
        XCTAssertEqual(Dates.parse("2024-03-31 14:05:00", .yearFirst), want)
        XCTAssertEqual(Dates.parse("2024-03-31T14:05:00.250Z", .yearFirst), want)
        XCTAssertEqual(Dates.parse("2024/3/31 14:05", .yearFirst), want)
        XCTAssertEqual(Dates.parse("31.03.2024 14:05", .dayFirst), want)
        XCTAssertEqual(Dates.parse("3/31/2024 2:05 PM", .monthFirst), want)
        XCTAssertEqual(want.weekday, 7)                                   // a Sunday
        XCTAssertEqual(Dates.parse("1970-01-02 12:00", .yearFirst)?.days, 1.5)
        XCTAssertEqual(Dates.parse("1969-12-31", .yearFirst)?.weekday, 3)
        for bad in ["2023-02-29", "2024-13-01", "31/03/2024", "12-34", "2024-03-31 25:00", "hello world"] { XCTAssertNil(Dates.parse(bad, .yearFirst), bad) }
        XCTAssertNil(Dates.parse("31/03/2024", .monthFirst))
    }
    func testDateStyleOfAColumn() {
        func style(_ v: [String?]) -> Dates.Style? { Dates.style(Column(name: "d", values: .text(v))) }
        XCTAssertEqual(style([nil, "2024-01-05", "2024-02-06"]), .yearFirst)
        XCTAssertEqual(style(["05/01/2024", "25/01/2024"]), .dayFirst)
        XCTAssertEqual(style(["01/05/2024", "01/25/2024"]), .monthFirst)
        XCTAssertEqual(style(["01.05.2024", "02.05.2024"]), .dayFirst)
        XCTAssertNil(style(["red", "blue"]))
        XCTAssertNil(style(["2024-01-05", "red", "blue"]))
    }
    /// The target depends only on the hour and the day of the week, which nothing but the date tells.
    func testModelsLearnFromDates() throws {
        var rng = SeededRandom(3), dates = [String?](), y = [Double]()
        for i in 0..<1500 {
            let day = 1 + rng.int(28), month = 1 + rng.int(12), hour = rng.int(24), s = String(format: "2024-%02d-%02d %02d:00", month, day, hour)
            dates.append(i == 7 ? nil : s)
            y.append(Double(hour >= 7 && hour < 19 ? 10 : 0) + (Dates.parse(s, .yearFirst)!.weekday > 5 ? 5 : 0) + 0.3 * rng.normal())
        }
        let t = Table(columns: [Column(name: "when", values: .text(dates)), Column(name: "noise", values: .numeric(y.map { _ in rng.normal() })), Column(name: "y", values: .numeric(y))])
        let e = try Experiment(table: t, target: "y", classification: false, config: PrepConfig())
        XCTAssertTrue(e.prep.featureNames.contains("when hour") && e.prep.featureNames.contains("when weekday"))
        XCTAssertFalse(e.prep.featureNames.contains("when year"), "a part that never changes is left out")
        let m = try e.train(.single("lightgbm", [:]))
        XCTAssertGreaterThan(m.testScores["R2"]!, 0.95)
        XCTAssertEqual(m.fields.first { $0.name == "when" }?.isDate, true)
        let p = try m.predict(Table(columns: [Column(name: "when", values: .text(["2024-05-08 03:00", "2024-05-11 12:00"])), Column(name: "noise", values: .numeric([0, 0]))]))
        XCTAssertEqual(p[0].value, 0, accuracy: 1.5); XCTAssertEqual(p[1].value, 15, accuracy: 1.5)
        XCTAssertEqual(try JSONDecoder().decode(TrainedModel.self, from: JSONEncoder().encode(m)).fields.count, m.fields.count)
    }
    func testReaderHandlesOddFiles() throws {
        func read(_ s: String) throws -> Table { try Table.parse(Data(s.utf8)) }
        // Rows that are too short or too long, blank lines, no line break at the end, a separator at the end.
        let t = try read("a,b,c\n1,2\n\n3,4,5,6\r\n\r\n7,,")
        XCTAssertEqual(t.rowCount, 3)
        XCTAssertEqual(t["a"]!.numbers, [1, 3, 7])
        XCTAssertEqual(t["b"]!.strings, ["2", "4", nil]); XCTAssertEqual(t["c"]!.strings, [nil, "5", nil])
        let q = try read("a,b\n\"x,\n\"\"1\"\"\",\"2\"\n\"\",3\n z ,\"4\"\n")
        XCTAssertEqual(q["a"]!.strings, ["x,\n\"1\"", nil, "z"]); XCTAssertEqual(q["b"]!.numbers, [2, 3, 4])
        XCTAssertEqual(try read("a;b\n1,5;x\n-0,25;y\n").columns[0].numbers, [1.5, -0.25])
        XCTAssertThrowsError(try read("a,b\n")); XCTAssertThrowsError(try read(""))
        // A text value late in the file turns the whole column into text.
        let late = try read("v\n" + (0..<40_000).map { $0 == 39_990 ? "x" : "\($0)" }.joined(separator: "\n"))
        XCTAssertFalse(late["v"]!.isNumeric); XCTAssertEqual(late["v"]!.string(5), "5"); XCTAssertEqual(late.rowCount, 40_000)
    }
    /// The quick way to read numbers must give the very same value as the standard one.
    func testNumbersAreReadExactly() throws {
        var rng = SeededRandom(9)
        var s = ["0", "-0", "+5", ".5", "1e5", "-1.5E-7", "0.1", "123456789012345", "1234567890123456789", "0.000000000000000000000001", "9007199254740993", "3.141592653589793", "0x1F"]
        for _ in 0..<5000 { s.append(String(format: "%.\(rng.int(12))f", rng.normal() * Foundation.pow(10, Double(rng.int(9) - 3)))) }
        for _ in 0..<2000 { s.append("\(rng.normal())") }
        let v = try Table.parse(Data(("v\n" + s.joined(separator: "\n")).utf8))["v"]!.numbers
        XCTAssertEqual(v.count, s.count)
        for (a, b) in zip(v, s) { XCTAssertEqual(a.bitPattern, Double(b)!.bitPattern, b) }
    }
    func testAutomaticFoldsAndPreparedRows() throws {
        func scheme(_ n: Int, _ folds: Int) throws -> Int {
            let x = (0..<n).map { Double($0 % 97) }
            var c = PrepConfig(); c.folds = folds
            let e = try Experiment(table: Table(columns: [Column(name: "x", values: .numeric(x)), Column(name: "y", values: .numeric(x.map { $0 * 2 + 1 }))]), target: "y", classification: false, config: c)
            XCTAssertEqual(e.XtrainRaw.data, try e.prep.transform(e.features.select(rows: e.trainRows)).data)
            return e.scheme.folds
        }
        XCTAssertEqual(try scheme(1000, 0), 10); XCTAssertEqual(try scheme(10_000, 0), 5); XCTAssertEqual(try scheme(150_000, 0), 3); XCTAssertEqual(try scheme(10_000, 7), 7)
    }
}
