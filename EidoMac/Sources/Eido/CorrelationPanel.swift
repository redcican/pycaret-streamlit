import SwiftUI
import EidoCore

extension CorrelationMethod {
    var icon: String {
        switch self {
        case .pearson: return "line.diagonal"
        case .spearman: return "list.number"
        case .kendall: return "arrow.up.arrow.down"
        case .distance: return "point.topleft.down.to.point.bottomright.curvepath"
        case .association: return "textformat.123"
        }
    }
    var hint: String {
        switch self {
        case .pearson: return "Straight-line relations between numbers"
        case .spearman: return "Steady rises or falls, even when curved"
        case .kendall: return "Like Spearman, steadier on small files"
        case .distance: return "Any relation, also curved, without a direction"
        case .association: return "Numbers and text categories together, without a direction"
        }
    }
}

/// The correlation map with its methods. It fills the whole pane.
struct CorrelationPanel: View {
    enum Order: String, CaseIterable { case file = "File Order", similar = "Related Together", target = "By Target"
        var icon: String { switch self { case .file: return "tablecells"; case .similar: return "square.grid.3x3.topleft.filled"; case .target: return "scope" } }
    }
    private var target: String? { store.task == .clustering ? nil : store.target }
    private struct Result { let map: CorrelationMap; let similar: [Int] }
    @Environment(Store.self) private var store
    @State private var method = CorrelationMethod.pearson
    @State private var order = Order.file
    @State private var asTable = false
    var body: some View {
        if let t = store.table {
            VStack(spacing: 0) {
                TabBar(items: CorrelationMethod.allCases.map { ($0, $0.rawValue, $0.icon) }, selection: $method)
                Computed(key: "\(method.rawValue)|\(store.fileName ?? "")|\(t.rowCount)|\(target ?? "")", work: { [method, target] () -> Result in let m = CorrelationMap(t, method, keeping: target); return Result(map: m, similar: m.similarOrder()) }) { r in
                    let m = r.map, o = arranged(r)
                    VStack(spacing: 0) {
                        PaneHeader(title: "Correlation", icon: "square.grid.3x3.fill", note: note(m, t)) {
                            Menu {
                                ForEach(Order.allCases, id: \.self) { q in
                                    if q != .target || m.names.contains(store.target) && store.task != .clustering { Toggle(isOn: Binding(get: { order == q }, set: { _ in order = q })) { Label(q.rawValue, systemImage: q.icon) } }
                                }
                            } label: { Label(order.rawValue, systemImage: order.icon) }.fixedSize().help("The order of the columns")
                            Button { asTable.toggle() } label: { Label(asTable ? "Show Map" : "Show Table", systemImage: asTable ? "square.grid.3x3.fill" : "tablecells") }.buttonStyle(IconStyle()).help(asTable ? "Show the map" : "Show the numbers as a table")
                            Button { store.export(table(m, o), name: "correlation \(m.method.rawValue.lowercased())") } label: { Label("Export", systemImage: "square.and.arrow.up") }.buttonStyle(IconStyle()).help("Save the numbers as CSV or Excel").disabled(store.busy != nil)
                        }
                        Divider()
                        if o.count < 2 { EmptyPrompt(title: "Nothing to compare", text: "\(m.method.rawValue) needs at least two numeric columns. Mixed also uses text columns.", icon: "square.grid.3x3").frame(maxHeight: .infinity) }
                        else if asTable { DataGrid(table: table(m, o), fills: true) }
                        else {
                            CorrelationPlot(map: m, order: o, target: target)
                            Divider()
                            legend(m.method.signed)
                        }
                    }
                }.frame(maxWidth: .infinity, maxHeight: .infinity)
            }.background(Color.panel)
        }
    }
    private func arranged(_ r: Result) -> [Int] {
        switch order {
        case .file: return Array(r.map.names.indices)
        case .similar: return r.similar
        case .target: return (store.task == .clustering ? nil : r.map.order(by: store.target)) ?? Array(r.map.names.indices)
        }
    }
    private func note(_ m: CorrelationMap, _ t: EidoCore.Table) -> String {
        var s = m.method.hint
        if m.rows < t.rowCount { s += ". From \(m.rows.formatted()) random rows" }
        if m.leftOut > 0 { s += ". \(m.names.count) of \(m.names.count + m.leftOut) columns" }
        return s
    }
    private func table(_ m: CorrelationMap, _ o: [Int]) -> EidoCore.Table {
        // A data column may itself be called "Column", and names must differ.
        var first = "Column"
        while m.names.contains(first) { first += " " }
        return EidoCore.Table(columns: [Column(name: first, values: .text(o.map { m.names[$0] }))] + o.map { j in Column(name: m.names[j], values: .numeric(o.map { m.values[$0, j] })) })
    }
    private func legend(_ signed: Bool) -> some View {
        HStack(spacing: 8) {
            Text(signed ? "−1  opposite" : "0  unrelated")
            LinearGradient(colors: stride(from: signed ? -1.0 : 0, through: 1, by: 0.25).map { Color.diverging($0) }, startPoint: .leading, endPoint: .trailing).frame(width: 180, height: 9).clipShape(Capsule())
            Text(signed ? "together  1" : "strongly related  1")
            Spacer()
            Text("Point at a cell for the exact value").foregroundStyle(.tertiary)
        }.font(.caption).foregroundStyle(.secondary).padding(.horizontal, 14).frame(height: 30)
    }
}

/// Cells stretch to fill the space. With very many columns they keep a readable size and the plot scrolls.
private struct CorrelationPlot: View {
    let map: CorrelationMap, order: [Int]
    let target: String?
    private struct Spot: Equatable { let row: Int, col: Int, at: CGPoint }
    @State private var hover: Spot?
    var body: some View {
        GeometryReader { g in
            let n = CGFloat(order.count), longest = CGFloat(order.map { map.names[$0].count }.max() ?? 0)
            let left = min(150, max(40, longest * 6.2 + 14)), inner = CGSize(width: g.size.width - 28, height: g.size.height - 24)
            let across = max(14, (inner.width - left) / n), flat = across >= longest * 6.2 + 8 || across >= 90
            let top: CGFloat = flat ? 22 : min(110, longest * 6.2 + 12)
            let cell = CGSize(width: across, height: max(14, (inner.height - top) / n))
            let size = CGSize(width: left + cell.width * n, height: top + cell.height * n)
            ScrollView([.horizontal, .vertical]) {
                Canvas { c, _ in draw(c, cell, left, top, flat) }
                    .frame(width: size.width, height: size.height)
                    .overlay(alignment: .topLeading) { GeometryReader { q in if let h = hover { readout(h, q.frame(in: .named("pane")).origin, g.size) } } }
                    .contentShape(Rectangle())
                    .onContinuousHover { phase in
                        guard case .active(let p) = phase, p.x >= left, p.y >= top else { hover = nil; return }
                        let i = Int((p.y - top) / cell.height), j = Int((p.x - left) / cell.width)
                        hover = order.indices.contains(i) && order.indices.contains(j) ? Spot(row: i, col: j, at: p) : nil
                    }
                    .padding(.horizontal, 14).padding(.vertical, 12)
            }.scrollBounceBehavior(.basedOnSize, axes: [.horizontal, .vertical]).coordinateSpace(.named("pane"))
        }
        .accessibilityElement().accessibilityLabel("\(map.method.rawValue) correlation of \(order.count) columns. Show Table lists the numbers.")
    }
    private func draw(_ c: GraphicsContext, _ cell: CGSize, _ left: CGFloat, _ top: CGFloat, _ flat: Bool) {
        let gap: CGFloat = min(cell.width, cell.height) > 24 ? 2 : 1, font = Font.system(size: min(13, max(9, min(cell.height * 0.45, cell.width * 0.27)))).monospacedDigit(), shows = cell.width >= 30 && cell.height >= 14
        func label(_ i: Int, _ width: CGFloat) -> GraphicsContext.ResolvedText {
            let s = map.names[order[i]], room = max(3, Int(width / 6.2)), on = hover?.row == i || hover?.col == i
            return c.resolve(Text(s.count > room ? s.prefix(room - 1) + "…" : s).font(.system(size: 11, weight: s == target || on ? .semibold : .regular)).foregroundStyle(s == target ? Color.accentColor : (on ? Color.primary : Color.secondary)))
        }
        for i in order.indices {
            let y = top + cell.height * CGFloat(i), x = left + cell.width * CGFloat(i)
            c.draw(label(i, left - 8), at: CGPoint(x: left - 8, y: y + cell.height / 2), anchor: .trailing)
            if flat { c.draw(label(i, cell.width - 4), at: CGPoint(x: x + cell.width / 2, y: top - 6), anchor: .bottom) }
            else { var r = c; r.translateBy(x: x + cell.width / 2, y: top - 6); r.rotate(by: .degrees(-90)); r.draw(label(i, top - 8), at: .zero, anchor: .leading) }
            for j in order.indices {
                let v = map.values[order[i], order[j]], box = CGRect(x: left + cell.width * CGFloat(j), y: y, width: cell.width - gap, height: cell.height - gap), path = Path(roundedRect: box, cornerRadius: min(4, cell.height / 6))
                c.fill(path, with: .color(v.isNaN ? Color.primary.opacity(0.05) : Color.diverging(v)))
                if shows { c.draw(Text(v.isNaN ? "–" : String(format: "%.2f", abs(v) < 0.005 ? 0 : v)).font(font).foregroundStyle(Color.primary), at: CGPoint(x: box.midX, y: box.midY)) }
                if hover?.row == i && hover?.col == j { c.stroke(path, with: .color(.primary), lineWidth: 1.5) }
            }
        }
    }
    /// Stays inside the visible part of the plot, also when it is scrolled.
    private func readout(_ h: Spot, _ origin: CGPoint, _ pane: CGSize) -> some View {
        let a = order[h.row], b = order[h.col], v = map.values[a, b]
        let words = a == b ? "The same column" : (v.isNaN ? "Cannot be calculated" : strength(v))
        return Readout(title: "\(map.names[a]) and \(map.names[b])", lines: ["\(map.method.rawValue): \(v.isNaN ? "–" : String(format: "%.4f", v))", words]).lineLimit(1).frame(width: 230, alignment: .leading)
            .offset(x: h.at.x + origin.x + 260 > pane.width ? h.at.x - 240 : h.at.x + 14, y: h.at.y + origin.y + 80 > pane.height ? h.at.y - 74 : h.at.y + 14).allowsHitTesting(false)
    }
    private func strength(_ v: Double) -> String {
        let a = abs(v), s = a < 0.1 ? "Hardly related" : (a < 0.3 ? "Weak" : (a < 0.6 ? "Moderate" : (a < 0.9 ? "Strong" : "Very strong")))
        return map.method.signed && a >= 0.1 ? s + (v > 0 ? ", rise together" : ", one rises as the other falls") : s
    }
}
