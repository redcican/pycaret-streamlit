import SwiftUI
import Charts
import EidoCore

extension RelationMeasure {
    var icon: String {
        switch self {
        case .correlation: return "line.diagonal"
        case .rank: return "list.number"
        case .mutual: return "link"
        case .significance: return "checkmark.seal"
        case .alone: return "1.circle"
        case .overlap: return "square.on.square"
        }
    }
    func hint(_ s: TargetStudy) -> String {
        switch self {
        case .correlation: return s.classes.count > 2 ? "Strength from 0 to 1" : (s.classes.count == 2 ? "Blue: higher values go with \(s.classes[1]). Red: with \(s.classes[0])" : "Straight-line relation, from −1 to 1") + (s.relations.contains { !$0.hasDirection && !$0.correlation.isNaN } ? ". Gray: no direction" : "")
        case .rank: return s.classes.count > 2 ? "Needs a number or two classes to predict" : "Steady rises or falls, even when curved"
        case .mutual: return "Any relation, also curved. 0 means none"
        case .significance: return "p: the chance of seeing this if there were no relation"
        case .alone: return "How well a small model predicts from this column only"
        case .overlap: return "How much the other number columns already say. Above 10 is a lot"
        }
    }
    func text(_ r: Relation) -> String {
        let v = value(r)
        if v.isNaN { return "–" }
        switch self {
        case .correlation, .rank: return String(format: r.hasDirection ? "%+.3f" : "%.3f", v)
        case .mutual: return String(format: "%.3f", v)
        case .significance: return v < 0.0001 ? "p < 0.0001" : String(format: "p = %.4f", v)
        case .alone: return "\(Int((100 * v).rounded()))%"
        case .overlap: return v > 1000 ? "over 1,000" : String(format: "%.1f", v)
        }
    }
    /// Length of the bar from -1 to 1.
    func length(_ r: Relation, among all: [Relation]) -> Double {
        let v = value(r)
        if v.isNaN { return 0 }
        switch self {
        case .correlation, .rank, .alone: return v
        case .mutual: return v / max(1e-9, all.map(\.mutual).filter { !$0.isNaN }.max() ?? 1)
        // Every step of ten in p adds the same length. Beyond one in 10¹⁰ more certainty means nothing.
        case .significance: return min(1, -log10(max(v, 1e-300)) / 10)
        case .overlap: return min(1, v / 20)
        }
    }
}

/// Every column against the one to predict, strongest first.
struct TargetPanel: View {
    let open: (String) -> Void
    @Environment(Store.self) private var store
    @State private var measure = RelationMeasure.correlation
    @State private var asTable = false
    var body: some View {
        if let t = store.table {
            let target = store.target, classes = store.task == .classification, ignored = store.config.ignored
            VStack(spacing: 0) {
                TabBar(items: RelationMeasure.allCases.map { ($0, $0.rawValue, $0.icon) }, selection: $measure)
                Computed(key: "\(store.loads)|\(target)|\(classes)|\(ignored.sorted().joined(separator: "|"))", work: { try TargetStudy(t, target: target, classification: classes, ignored: ignored) }) { s in
                    VStack(spacing: 0) {
                        PaneHeader(title: "Related to \(s.target)", icon: "scope", note: measure.hint(s)) {
                            Button { asTable.toggle() } label: { Label(asTable ? "Show Bars" : "Show Table", systemImage: asTable ? "chart.bar.xaxis" : "tablecells") }.buttonStyle(IconStyle()).help(asTable ? "Show the bars" : "Show every measure as a table")
                            Button { store.export(table(s), name: "related to \(s.target)") } label: { Label("Export", systemImage: "square.and.arrow.up") }.buttonStyle(IconStyle()).help("Save every measure as CSV or Excel").disabled(store.busy != nil)
                        }
                        Divider()
                        if s.relations.isEmpty { EmptyPrompt(title: "Nothing to compare", text: "Every other column is ignored.", icon: "scope").frame(maxHeight: .infinity) }
                        else if asTable { DataGrid(table: table(s), limit: 1000, fills: true) }
                        else { bars(s) }
                        Divider()
                        HStack {
                            Text(s.sampled ? "Mutual Info and On Its Own use a random part of the rows" : "Each column is measured alone, so effects of combinations do not show here")
                            Spacer()
                            Text("Click a column to see its chart").foregroundStyle(.tertiary)
                        }.font(.caption).foregroundStyle(.secondary).lineLimit(1).padding(.horizontal, 14).frame(height: 30)
                    }
                }.frame(maxWidth: .infinity, maxHeight: .infinity)
            }.background(Color.panel)
            .onChange(of: store.demoTab, initial: true) { if (2..<8).contains(store.demoTab) { measure = RelationMeasure.allCases[store.demoTab - 2] } }
        }
    }
    private func bars(_ s: TargetStudy) -> some View {
        let rows = measure.sorted(s.relations), signed = (measure == .correlation || measure == .rank) && s.classes.count <= 2
        return GeometryReader { g in
            // A few columns share the height, many keep a readable size and scroll.
            let height = min(64, max(34, (g.size.height - 16) / CGFloat(max(1, rows.count))))
            ScrollView {
                LazyVStack(spacing: 0) {
                    ForEach(rows) { r in
                        RelationRow(relation: r, measure: measure, length: measure.length(r, among: s.relations), signed: signed, height: height) { open(r.name) }
                            .contextMenu {
                                Button("Show Column", systemImage: "chart.bar") { open(r.name) }
                                Button("Ignore Column", systemImage: "eye.slash") { store.config.ignored.insert(r.name) }
                            }
                    }
                }.padding(8)
            }
        }
    }
    private func table(_ s: TargetStudy) -> EidoCore.Table {
        let r = measure.sorted(s.relations)
        func n(_ name: String, _ f: (Relation) -> Double) -> Column { Column(name: name, values: .numeric(r.map(f))) }
        return EidoCore.Table(columns: [Column(name: "Column", values: .text(r.map(\.name))), n("Correlation", \.correlation), n("Rank", \.spearman), n("Mutual Info", \.mutual),
                                        Column(name: "Test", values: .text(r.map { $0.statistic.isNaN ? nil : $0.test })), n("Statistic", \.statistic), n("p", \.p), n("On Its Own", \.alone), n("Overlap (VIF)", \.inflation), n("Rows", { Double($0.rows) })])
    }
}
private struct RelationRow: View {
    let relation: Relation, measure: RelationMeasure
    let length: Double
    let signed: Bool
    let height: CGFloat
    let action: () -> Void
    @State private var over = false
    private var color: Color {
        if measure == .overlap && relation.inflation >= 10 { return Color.series[1] }
        // Text columns have a strength without a direction, so they must not look positive.
        if signed && !relation.hasDirection { return Color.other }
        return length < 0 ? Color.series[7] : Color.series[0]
    }
    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Label(relation.name, systemImage: relation.isNumeric ? "number" : "tag").lineLimit(1).frame(width: 170, alignment: .leading)
                GeometryReader { g in
                    let w = g.size.width, half = signed ? w / 2 : w, size = max(length == 0 ? 0 : 2, half * CGFloat(min(1, abs(length))))
                    ZStack(alignment: .leading) {
                        Capsule().fill(Color.primary.opacity(0.05)).frame(height: 12)
                        RoundedRectangle(cornerRadius: 4).fill(color).frame(width: size, height: 12).offset(x: signed ? (length < 0 ? half - size : half) : 0)
                        if signed { Rectangle().fill(Color.secondary.opacity(0.6)).frame(width: 1, height: 18).offset(x: half) }
                    }.frame(maxHeight: .infinity)
                }
                Text(measure.text(relation)).monospacedDigit().foregroundStyle(.secondary).lineLimit(1).frame(width: 92, alignment: .trailing)
                Image(systemName: "chevron.right").imageScale(.small).foregroundStyle(over ? .secondary : .quaternary)
            }
            .padding(.horizontal, 10).frame(height: height).contentShape(Rectangle())
            .background(Color.primary.opacity(over ? 0.06 : 0), in: RoundedRectangle(cornerRadius: 7))
        }
        .buttonStyle(.plain).onHover { over = $0 }
        .help(relation.correlation.isNaN && measure != .overlap ? "One value, too many different values, or too few rows" : "Show \(relation.name)")
        .accessibilityLabel("\(relation.name), \(measure.rawValue) \(measure.text(relation))")
    }
}

/// One column next to another, normally the one to predict.
struct RelationCard: View {
    let column: String
    @Environment(Store.self) private var store
    @State private var picked: String?
    private var target: String? { store.task == .clustering ? nil : store.target }
    var body: some View {
        if let t = store.table, t.columns.count > 1 {
            let others = t.names.filter { $0 != column }
            let other = picked.flatMap { others.contains($0) ? $0 : nil } ?? (others.first { $0 == target } ?? others[0])
            // The column to predict always stands on the vertical axis.
            let x = column == target ? other : column, y = column == target ? column : other
            let classes = store.task == .classification, xc = t[x], yc = t[y], groupY = classes && y == target
            Card {
                HStack {
                    Label("Compare With", systemImage: "chart.dots.scatter").font(.headline)
                    Picker("Compare With", selection: Binding(get: { other }, set: { picked = $0 })) { ForEach(others, id: \.self) { Text($0).tag($0) } }.labelsHidden().fixedSize()
                    if other == target { Tag(text: "to predict", icon: "scope", color: .target) }
                    Spacer()
                }
                if let xc, let yc {
                    Computed(key: "\(store.loads)|\(x)|\(y)|\(groupY)", work: { PairStudy(xc, yc, groupY: groupY) }) { p in
                        VStack(alignment: .leading, spacing: 14) {
                            picture(p, x, y)
                            facts(p, x, y)
                        }
                    }
                }
            }
        }
    }
    @ViewBuilder private func picture(_ p: PairStudy, _ x: String, _ y: String) -> some View {
        switch p.picture {
        case .scatter(let dots, let trend): PointChart(points: joined(p, dots, trend), style: .scatter, x: x, y: y, lines: ["Average", "Straight line"], height: 340)
        case .boxes(let boxes, let shares):
            if boxes.isEmpty { nothing }
            else {
                if !shares.isEmpty {
                    Text("How common each class is along \(x)").font(.callout).foregroundStyle(.secondary)
                    PointChart(points: shares, x: x, y: "Share of rows", height: 240)
                    Text("Spread of \(x) in each class").font(.callout).foregroundStyle(.secondary)
                }
                BoxChart(boxes: boxes, value: shares.isEmpty && p.relation.isNumeric == false ? y : x)
            }
        case .shares(let parts): if parts.isEmpty { nothing } else { ShareChart(parts: parts, group: x, part: y) }
        }
        if p.hidden > 0 { Text("Showing the \(PairStudy.groupLimit) most common values. \(p.hidden.formatted()) more are left out.").font(.caption).foregroundStyle(.secondary) }
    }
    private var nothing: some View { Label("There are no rows where both columns have a value.", systemImage: "info.circle").foregroundStyle(.secondary) }
    private func joined(_ p: PairStudy, _ dots: [CurvePoint], _ trend: [CurvePoint]) -> [CurvePoint] {
        var out = dots
        for q in trend { out.append(CurvePoint(id: out.count, x: q.x, y: q.y, band: 0, series: "Average")) }
        let xs = dots.map(\.x)
        if p.slope.isFinite, let a = xs.min(), let b = xs.max(), a < b {
            for v in [a, b] { out.append(CurvePoint(id: out.count, x: v, y: p.intercept + p.slope * v, band: 0, series: "Straight line")) }
        }
        return out
    }
    @ViewBuilder private func facts(_ p: PairStudy, _ x: String, _ y: String) -> some View {
        let r = p.relation
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 130), spacing: 10)], spacing: 10) {
            Stat(label: "Correlation", value: RelationMeasure.correlation.text(r), detail: r.hasDirection ? "From −1 to 1" : "From 0 to 1")
            if !r.spearman.isNaN { Stat(label: "Rank correlation", value: RelationMeasure.rank.text(r), detail: "From −1 to 1") }
            Stat(label: "Mutual information", value: RelationMeasure.mutual.text(r), detail: "0 means none")
            Stat(label: "Significance", value: RelationMeasure.significance.text(r), detail: r.statistic.isNaN ? nil : "\(r.test) \(number(r.statistic))")
            Stat(label: "Rows", value: r.rows.formatted(), detail: "Both values known")
        }
        if p.slope.isFinite { Label("On the straight line, one more \(x) goes with \(p.slope < 0 ? "−" : "+")\(number(abs(p.slope))) \(y).", systemImage: "line.diagonal").foregroundStyle(.secondary) }
    }
}
/// Median, middle half and usual range of a number in every group.
private struct BoxChart: View {
    let boxes: [PairStudy.Box], value: String
    @State private var hover: String?
    var body: some View {
        let low = boxes.map(\.low).min() ?? 0, high = boxes.map(\.high).max() ?? 1, pad = high > low ? (high - low) * 0.06 : max(abs(low) * 0.05, 0.5)
        Chart(boxes) { b in
            RuleMark(x: .value("Group", b.name), yStart: .value(value, b.low), yEnd: .value(value, b.high)).foregroundStyle(Color.secondary)
            BarMark(x: .value("Group", b.name), yStart: .value(value, b.q1), yEnd: .value(value, b.q3), width: .ratio(0.5)).foregroundStyle(Color.series[0].opacity(hover == nil || hover == b.name ? 1 : 0.5)).cornerRadius(3)
            RectangleMark(x: .value("Group", b.name), y: .value(value, b.median), width: .ratio(0.5), height: .fixed(2)).foregroundStyle(Color.panel)
            if hover == b.name {
                PointMark(x: .value("Group", b.name), y: .value(value, b.high)).symbolSize(0)
                    .annotation(position: .automatic, overflowResolution: .init(x: .fit(to: .chart), y: .fit(to: .chart))) { Readout(title: b.name, lines: ["Median: \(number(b.median))", "Middle half: \(number(b.q1)) to \(number(b.q3))", "Average: \(number(b.mean))", "Rows: \(b.rows.formatted())"]) }
            }
        }
        .chartYScale(domain: (low - pad)...(high + pad)).chartYAxisLabel(value).modifier(GroupHover(hover: $hover)).frame(height: 280)
    }
}
/// How the values of one column are divided within each value of another.
private struct ShareChart: View {
    let parts: [PairStudy.Share], group: String, part: String
    @State private var hover: String?
    var body: some View {
        let names = parts.reduce(into: [String]()) { if !$0.contains($1.part) { $0.append($1.part) } }
        let colors = names.enumerated().map { $0.element == "Other" && $0.offset == 7 ? Color.other : Color.series[$0.offset % Color.series.count] }
        Chart {
            ForEach(parts) { s in
                BarMark(x: .value(group, s.group), y: .value("Share", s.share)).foregroundStyle(by: .value(part, s.part)).opacity(hover == nil || hover == s.group ? 1 : 0.5)
            }
            if let h = hover {
                PointMark(x: .value(group, h), y: .value("Share", 1)).symbolSize(0)
                    .annotation(position: .automatic, overflowResolution: .init(x: .fit(to: .chart), y: .fit(to: .chart))) { Readout(title: h, lines: parts.filter { $0.group == h }.map { "\($0.part): \(Int((100 * $0.share).rounded()))% (\($0.rows.formatted()) rows)" }) }
            }
        }
        .chartForegroundStyleScale(domain: names, range: colors).chartYScale(domain: 0...1).chartXAxisLabel(group).chartYAxisLabel("Share of rows").modifier(GroupHover(hover: $hover)).frame(height: 300)
    }
}
private struct GroupHover: ViewModifier {
    @Binding var hover: String?
    func body(content: Content) -> some View {
        content.chartOverlay { proxy in
            GeometryReader { g in
                Rectangle().fill(.clear).contentShape(Rectangle()).onContinuousHover { phase in
                    guard case .active(let at) = phase, let frame = proxy.plotFrame else { hover = nil; return }
                    hover = proxy.value(atX: at.x - g[frame].origin.x, as: String.self)
                }
            }
        }
    }
}

/// Rows on a flat map, before any model exists.
struct DataMapPanel: View {
    @Environment(Store.self) private var store
    @State private var kind = DataMap.Kind.pca
    @State private var color: String?
    private var target: String? { store.task == .clustering ? nil : store.target }
    var body: some View {
        if let t = store.table {
            let without = store.config.ignored.union(target.map { [$0] } ?? []), shade = color.flatMap { $0.isEmpty || t[$0] != nil ? $0 : nil } ?? target ?? ""
            VStack(spacing: 0) {
                TabBar(items: [(.pca, DataMap.Kind.pca.rawValue, "arrow.up.right"), (.tsne, DataMap.Kind.tsne.rawValue, "circle.hexagongrid")], selection: $kind)
                PaneHeader(title: "Data Map", icon: "map", note: kind == .pca ? "Rows with similar numbers lie close together" : "Keeps neighbors together. Distances between groups mean little") {
                    Picker("Color", selection: Binding(get: { shade }, set: { color = $0 })) { Text("One Color").tag(""); ForEach(t.names, id: \.self) { Text($0).tag($0) } }.fixedSize().help("The column that colors the points")
                }
                Divider()
                GeometryReader { g in Screen {
                    Computed(key: "\(kind.rawValue)|\(store.loads)|\(without.sorted().joined(separator: "|"))", work: { [kind] in try DataMap(t, kind, without: without) }) { m in
                        let c = t[shade], groups = c.map { !$0.isNumeric || (store.task == .classification && shade == target) } ?? true
                        let part = m.explained.prefix(2).map { " (\(Int((100 * $0).rounded()))%)" }
                        Card {
                            PointChart(points: m.points(c, grouped: groups), style: .scatter, x: part.isEmpty ? "Dimension 1" : "Component 1" + part[0], y: part.isEmpty ? "Dimension 2" : "Component 2" + part[1], ramp: !groups, height: m.explained.isEmpty ? max(430, g.size.height - 145) : 430)
                            Text("Made from \(m.names.count) number columns\(target.map { ", without \($0)" } ?? ""). Showing \(m.spots.count.formatted()) of \(t.rowCount.formatted()) rows.").font(.caption).foregroundStyle(.secondary)
                        }
                        if !m.explained.isEmpty {
                            Card("How Much Each Component Carries", note: "Percent of all spread in the data. A few large bars mean that the columns repeat each other.") {
                                BarList(items: m.explained.enumerated().map { .init(id: $0.offset, name: "Component \($0.offset + 1)", value: 100 * $0.element) })
                            }
                            ForEach(0..<2, id: \.self) { k in
                                Card("What Moves Rows Along Component \(k + 1)", note: "The columns with the largest weight.") { BarList(items: weights(m, k), signed: true) }
                            }
                        }
                    }
                } }
            }.background(Color.surface)
            .onChange(of: store.demoTab, initial: true) { if store.demoTab == 8 { kind = .pca } else if store.demoTab == 9 { kind = .tsne } }
        }
    }
    private func weights(_ m: DataMap, _ k: Int) -> [BarList.Item] {
        let w = m.loadings[k]
        return w.indices.sorted { abs(w[$0]) > abs(w[$1]) }.prefix(10).enumerated().map { .init(id: $0.offset, name: m.names[$0.element], value: w[$0.element]) }
    }
}

/// Rows that differ from the rest, with the reason.
struct UnusualPanel: View {
    @Environment(Store.self) private var store
    @State private var method = UnusualRows.Method.forest
    var body: some View {
        if let t = store.table {
            let without = store.config.ignored
            VStack(spacing: 0) {
                TabBar(items: [(.forest, UnusualRows.Method.forest.rawValue, "tree"), (.local, UnusualRows.Method.local.rawValue, "circle.dotted.circle")], selection: $method)
                Computed(key: "\(method.rawValue)|\(store.loads)|\(without.sorted().joined(separator: "|"))", work: { [method] in try UnusualRows(t, method, without: without) }) { u in
                    let found = u.table(t)
                    VStack(spacing: 0) {
                        PaneHeader(title: "Unusual Rows", icon: "exclamationmark.magnifyingglass", note: method == .forest ? "Rows that random cuts separate quickly. Ordinary rows score below 0.5" : "Rows in a thinner area than their neighbors. Ordinary rows score about 1") {
                            Button { store.export(found, name: "unusual rows") } label: { Label("Export", systemImage: "square.and.arrow.up") }.buttonStyle(IconStyle()).help("Save these rows as CSV or Excel").disabled(store.busy != nil)
                        }
                        Divider()
                        let goal = store.task == .clustering ? nil : store.target
                        DataGrid(table: found.leading(Array(found.names.prefix(3)) + (goal.map { [$0] } ?? [])), fills: true, target: goal, wide: found.names[2])
                        Divider()
                        HStack {
                            Text("The \(u.entries.count.formatted()) most unusual of \(u.looked.formatted())\(u.looked < t.rowCount ? " random" : "") rows, from \(u.columns) number columns")
                            Spacer()
                            Text("Unusual is not wrong. Check a row before you remove it").foregroundStyle(.tertiary)
                        }.font(.caption).foregroundStyle(.secondary).lineLimit(1).padding(.horizontal, 14).frame(height: 30)
                    }
                }.frame(maxWidth: .infinity, maxHeight: .infinity)
            }.background(Color.panel)
            .onChange(of: store.demoTab, initial: true) { if store.demoTab == 10 { method = .forest } else if store.demoTab == 11 { method = .local } }
        }
    }
}
