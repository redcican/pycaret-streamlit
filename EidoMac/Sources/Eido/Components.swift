import AppKit
import SwiftUI
import Charts
import EidoCore

extension Color {
    init(light: UInt32, dark: UInt32) {
        func ns(_ h: UInt32) -> NSColor { NSColor(srgbRed: CGFloat((h >> 16) & 255) / 255, green: CGFloat((h >> 8) & 255) / 255, blue: CGFloat(h & 255) / 255, alpha: 1) }
        self.init(nsColor: NSColor(name: nil) { $0.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua ? ns(dark) : ns(light) })
    }
    static let surface = Color(light: 0xf6f6f7, dark: 0x111112)
    static let panel = Color(light: 0xffffff, dark: 0x191919)
    /// The column to predict and what a model predicts for it. Blue already means selected.
    static let target = Color(light: 0x8a35d6, dark: 0xc08cff)
    static let good = Color(light: 0x0aac23, dark: 0x0aac23)
    static let warning = Color(light: 0xfbb315, dark: 0xfbb315)
    /// Validated color-vision-safe order. Never cycled: later series fold into "Other".
    static let series: [Color] = [.init(light: 0x257de0, dark: 0x338ced), .init(light: 0xf47230, dark: 0xe76624), .init(light: 0x00b894, dark: 0x00a888), .init(light: 0xf2a600, dark: 0xd28e05),
                                  .init(light: 0xee7fac, dark: 0xe24d8b), .init(light: 0x008a17, dark: 0x0aac23), .init(light: 0x6a4ce2, dark: 0x9887ef), .init(light: 0xec4647, dark: 0xeb6263)]
    static let other = Color(light: 0x9a9a9a, dark: 0x7a7a7a)
    /// One hue from low to high, for groups with an order. The strongest step stands out most from the background.
    private static let ramp: [Color] = [.init(light: 0x9cc7f7, dark: 0x1d4f87), .init(light: 0x62a4ee, dark: 0x2a6fbd), .init(light: 0x257de0, dark: 0x4a9bf0), .init(light: 0x1a5aa6, dark: 0x8bc0f7), .init(light: 0x0f3666, dark: 0xcfe4fc)]
    static func steps(_ names: [String]) -> [Color] {
        let n = names.filter { $0 != "Missing" }.count
        return names.enumerated().map { $0.element == "Missing" ? other : ramp[n < 2 ? 2 : min(4, $0.offset * 4 / (n - 1))] }
    }
    /// Blue for positive, red for negative, neutral at zero.
    static func diverging(_ v: Double) -> Color {
        let pole = v >= 0 ? Color(light: 0x257de0, dark: 0x338ced) : Color(light: 0xec4647, dark: 0xeb6263)
        return pole.opacity(min(1, abs(v)) * 0.9 + 0.04)
    }
}

func number(_ v: Double?) -> String {
    guard let v, v.isFinite else { return "–" }
    if v != 0 && (abs(v) < 0.001 || abs(v) >= 1e7) { return String(format: "%.3g", v) }
    return v.formatted(.number.precision(.significantDigits(1...5)))
}

/// Four digits are enough to compare scores, and they fit a narrow column.
func short(_ v: Double?, _ digits: Int = 4) -> String { guard let v, v.isFinite else { return "–" }; return String(format: v != 0 && abs(v) < 0.001 ? "%.1e" : "%.\(abs(v) < 0.01 ? digits - 1 : digits)g", v) }
/// Holds content to the space there is, so wide tables scroll instead of pushing the sidebar out of the window.
struct Fit<Content: View>: View {
    @ViewBuilder var content: Content
    var body: some View { GeometryReader { g in content.frame(width: g.size.width, height: g.size.height) }.clipped() }
}
struct Screen<Content: View>: View {
    @ViewBuilder var content: Content
    var body: some View {
        ScrollView { VStack(alignment: .leading, spacing: 16) { content }.padding(22).frame(maxWidth: 1180, alignment: .leading).frame(maxWidth: .infinity) }
    }
}
struct Card<Content: View>: View {
    var title: String?
    var note: String?
    @ViewBuilder var content: Content
    init(_ title: String? = nil, note: String? = nil, @ViewBuilder content: () -> Content) { self.title = title; self.note = note; self.content = content() }
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let title {
                VStack(alignment: .leading, spacing: 3) {
                    Text(title).font(.headline)
                    if let note { Text(note).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
                }
            }
            content
        }
        .padding(16).frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.panel, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(.quaternary))
    }
}
struct Stat: View {
    let label: String, value: String
    var detail: String?
    var icon: String?
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 5) { if let icon { Image(systemName: icon) }; Text(label) }.font(.caption).foregroundStyle(.secondary)
            Text(value).font(.title2.weight(.semibold)).lineLimit(1).minimumScaleFactor(0.6)
            if let detail { Text(detail).font(.caption).foregroundStyle(.secondary).lineLimit(1) }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading).padding(14)
        .background(Color.panel, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(.quaternary))
    }
}
struct EmptyPrompt: View {
    let title: String, text: String, icon: String
    var action: String?
    var run: () -> Void = {}
    var body: some View {
        ContentUnavailableView { Label(title, systemImage: icon) } description: { Text(text) } actions: { if let action { Button(action, action: run).buttonStyle(.borderedProminent) } }
    }
}
/// A number field with a stepper-free, right-aligned layout.
struct NumberRow: View {
    let label: String
    @Binding var value: Double
    var body: some View { LabeledContent(label) { TextField("", value: $value, format: .number.precision(.fractionLength(0...6)).grouping(.never)).frame(width: 90).multilineTextAlignment(.trailing) } }
}
/// A share as a percentage on a slider.
struct ShareRow: View {
    let label: String
    @Binding var value: Double
    var range = 0.05...1.0
    var step = 0.05
    var body: some View {
        LabeledContent(label) { HStack { Slider(value: $value, in: range, step: step).labelsHidden().frame(width: 180); Text(value.formatted(.percent.precision(.fractionLength(0)))).monospacedDigit().frame(width: 44, alignment: .trailing) } }
    }
}
struct IntRow: View {
    let label: String
    @Binding var value: Int
    let range: ClosedRange<Int>
    var body: some View { LabeledContent(label) { HStack(spacing: 6) { Text("\(value)").monospacedDigit(); Stepper(label, value: $value, in: range).labelsHidden() } } }
}
struct EnumPicker<E: RawRepresentable & CaseIterable & Hashable>: View where E.RawValue == String, E.AllCases: RandomAccessCollection {
    let label: String
    @Binding var selection: E
    var body: some View { Picker(label, selection: $selection) { ForEach(E.allCases, id: \.self) { Text($0.rawValue).tag($0) } } }
}
/// Pick several items from a searchable popover.
struct MultiPicker: View {
    let label: String
    let options: [String]
    @Binding var selection: Set<String>
    var names: (String) -> String = { $0 }
    var none = "Choose…"
    @State private var open = false
    @State private var search = ""
    var body: some View {
        LabeledContent(label) {
            Button { open = true } label: { HStack(spacing: 5) { Text(selection.isEmpty ? none : (selection.count == 1 ? names(selection.first!) : "\(selection.count) selected")).lineLimit(1); Image(systemName: "chevron.up.chevron.down").imageScale(.small) } }
                .popover(isPresented: $open) {
                    VStack(spacing: 0) {
                        TextField("Search", text: $search).textFieldStyle(.roundedBorder).padding(10)
                        List(options.filter { search.isEmpty || names($0).localizedCaseInsensitiveContains(search) }, id: \.self) { o in
                            Toggle(names(o), isOn: Binding(get: { selection.contains(o) }, set: { if $0 { selection.insert(o) } else { selection.remove(o) } }))
                        }
                        HStack { Button("Clear") { selection = [] }; Spacer(); Button("Done") { open = false }.keyboardShortcut(.defaultAction) }.padding(10)
                    }
                    .frame(width: 300, height: 340)
                }
        }
    }
}

/// Native data table: columns resize, and cells can be selected and copied row by row.
extension EidoCore.Table {
    /// The same table with some columns moved to the front, where they are seen without scrolling.
    func leading(_ first: [String]) -> EidoCore.Table { EidoCore.Table(columns: first.compactMap { self[$0] } + columns.filter { !first.contains($0.name) }) }
}
struct DataGrid: View {
    let table: EidoCore.Table
    var limit = 200
    var fills = false           // take all the space there is instead of a preview's height
    var target: String?         // the column to predict
    var predicted: String?      // what a model says it is
    var extra: Set<String> = [] // ranges and probabilities of that prediction
    var wide: String?           // a column with longer texts
    var body: some View {
        let rows = min(limit, table.rowCount)
        VStack(alignment: .leading, spacing: 6) {
            GridView(table: table, rows: rows, target: target, predicted: predicted, extra: extra, wide: wide)
                .frame(minHeight: fills ? 200 : nil, maxHeight: fills ? .infinity : nil).frame(height: fills ? nil : min(320, CGFloat(rows) * 24 + 40))
            if table.rowCount > rows { Text("Showing the first \(rows) of \(table.rowCount.formatted()) rows").font(.caption).foregroundStyle(.secondary).padding(.horizontal, fills ? 14 : 0).padding(.bottom, fills ? 6 : 0) }
        }
    }
}
/// The rows of a DataGrid. SwiftUI's own table lays out every cell by itself, which stops the window for seconds on wide files.
private struct GridView: NSViewRepresentable {
    let table: EidoCore.Table, rows: Int
    let target: String?, predicted: String?, extra: Set<String>, wide: String?
    /// How strongly a column is tinted. The prediction stands out most.
    func tint(_ name: String) -> CGFloat? { name == predicted ? 0.24 : name == target ? 0.16 : extra.contains(name) ? 0.07 : nil }
    func makeCoordinator() -> Source { Source(self) }
    func makeNSView(context: Context) -> NSScrollView {
        let t = CopyTable(), scroll = NSScrollView()
        t.style = .fullWidth; t.rowHeight = 24; t.usesAutomaticRowHeights = false; t.usesAlternatingRowBackgroundColors = true
        t.allowsMultipleSelection = true; t.allowsColumnReordering = false; t.columnAutoresizingStyle = .noColumnAutoresizing
        t.dataSource = context.coordinator; t.delegate = context.coordinator
        t.text = { [weak c = context.coordinator] in c?.text($0) ?? "" }
        scroll.documentView = t; scroll.hasVerticalScroller = true; scroll.hasHorizontalScroller = true; scroll.autohidesScrollers = true
        context.coordinator.fill(t)
        return scroll
    }
    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let t = scroll.documentView as? NSTableView else { return }
        let old = context.coordinator.grid
        context.coordinator.grid = self
        if old.table.names != table.names || old.target != target || old.predicted != predicted || old.extra != extra || old.wide != wide { context.coordinator.fill(t) }
        t.reloadData()
        // A newly chosen target comes into view, as it is often the last of many columns.
        if old.target != target || old.predicted != predicted, let i = context.coordinator.marks.first?.column { t.scrollColumnToVisible(i) }
    }
    @MainActor final class Source: NSObject, NSTableViewDataSource, NSTableViewDelegate {
        var grid: GridView
        init(_ g: GridView) { grid = g }
        func fill(_ t: NSTableView) {
            for c in t.tableColumns { t.removeTableColumn(c) }
            marks = grid.table.columns.enumerated().compactMap { i, c in grid.tint(c.name).map { (i + 1, $0) } }
            for i in -1..<grid.table.columns.count {
                let c = NSTableColumn(identifier: .init("\(i)"))
                c.minWidth = i < 0 ? 40 : 50; c.width = i < 0 ? 44 : 96
                if i >= 0 {
                    let name = grid.table.columns[i].name
                    c.title = name == grid.predicted ? "✦ \(name)" : name == grid.target ? "◎ \(name)" : name
                    c.headerToolTip = name == grid.predicted ? "\(name), from the model" : name == grid.target ? "\(name), the column to predict" : name
                    if grid.tint(name) != nil {
                        c.headerCell.attributedStringValue = NSAttributedString(string: c.title, attributes: [.foregroundColor: NSColor(Color.target), .font: NSFont.systemFont(ofSize: NSFont.smallSystemFontSize, weight: grid.extra.contains(name) ? .regular : .bold)])
                    }
                    c.width = name == grid.wide ? 190 : min(190, max(96, ceil(c.headerCell.cellSize.width) + 12))
                } else { c.title = "" }
                t.addTableColumn(c)
            }
        }
        func text(_ rows: IndexSet) -> String { rows.map { i in grid.table.columns.map { $0.string(i) ?? "" }.joined(separator: "\t") }.joined(separator: "\n") }
        func numberOfRows(in tableView: NSTableView) -> Int { grid.rows }
        /// The places of the tinted columns, after the row numbers.
        private(set) var marks: [(column: Int, tint: CGFloat)] = []
        func tableView(_ t: NSTableView, rowViewForRow row: Int) -> NSTableRowView? { let v = BandRow(); v.marks = marks; return v }
        func tableViewColumnDidResize(_ n: Notification) { (n.object as? NSTableView)?.enumerateAvailableRowViews { v, _ in v.needsDisplay = true } }
        func tableView(_ t: NSTableView, viewFor column: NSTableColumn?, row: Int) -> NSView? {
            guard let column, let j = Int(column.identifier.rawValue), j < grid.table.columns.count, row < grid.rows else { return nil }
            let strong = j >= 0 && grid.table.columns[j].name == grid.predicted, id = NSUserInterfaceItemIdentifier(strong ? "strong" : "cell"), cell = t.makeView(withIdentifier: id, owner: nil) as? NSTableCellView ?? {
                let v = NSTableCellView(), f = NSTextField(labelWithString: "")
                f.font = .monospacedDigitSystemFont(ofSize: NSFont.systemFontSize, weight: strong ? .semibold : .regular); f.lineBreakMode = .byTruncatingTail
                f.translatesAutoresizingMaskIntoConstraints = false; v.addSubview(f); v.textField = f; v.identifier = id
                NSLayoutConstraint.activate([f.leadingAnchor.constraint(equalTo: v.leadingAnchor, constant: 2), f.trailingAnchor.constraint(equalTo: v.trailingAnchor, constant: -2), f.centerYAnchor.constraint(equalTo: v.centerYAnchor)])
                return v
            }()
            let c = j < 0 ? nil : grid.table.columns[j], s = c?.string(row)
            // Whole numbers such as row numbers are shown in full, not rounded.
            // Tiny probabilities such as 6.2e-10 read as 0.000. Copying and exporting keep every digit.
            let share = c.map { grid.extra.contains($0.name) && $0.name.hasPrefix("P(") } ?? false
            func text(_ v: Double) -> String { share ? v.formatted(.number.precision(.fractionLength(3))) : v == v.rounded() && abs(v) < 1e15 ? Int(v).formatted() : number(v) }
            cell.textField?.stringValue = j < 0 ? "\(row + 1)" : s.map { c!.isNumeric ? Double($0).map(text) ?? $0 : $0 } ?? "–"
            cell.textField?.textColor = s == nil ? .tertiaryLabelColor : .labelColor
            cell.toolTip = c?.isNumeric == false ? s : nil
            return cell
        }
    }
    /// A row that tints its part of the marked columns, so that each reads as one band.
    final class BandRow: NSTableRowView {
        var marks: [(column: Int, tint: CGFloat)] = []
        override func drawBackground(in dirty: NSRect) {
            super.drawBackground(in: dirty)
            guard let t = superview as? NSTableView else { return }
            for m in marks where m.column < t.numberOfColumns {
                let r = t.rect(ofColumn: m.column)
                NSColor(Color.target).withAlphaComponent(m.tint).setFill()
                NSRect(x: r.minX, y: 0, width: r.width, height: bounds.height).intersection(dirty).fill(using: .sourceOver)
            }
        }
    }
    final class CopyTable: NSTableView, NSMenuItemValidation {
        var text: (IndexSet) -> String = { _ in "" }
        @objc func copy(_ sender: Any?) { NSPasteboard.general.clearContents(); NSPasteboard.general.setString(text(selectedRowIndexes), forType: .string) }
        func validateMenuItem(_ item: NSMenuItem) -> Bool { item.action != #selector(copy(_:)) || !selectedRowIndexes.isEmpty }
    }
}

// MARK: - Charts

/// Line or scatter chart with a legend, hover readout and table view.
struct PointChart: View {
    enum Style { case line, scatter }
    let points: [CurvePoint]
    var style = Style.line
    let x: String, y: String
    var logX = false
    var unit = false            // both axes run from 0 to 1
    var diagonal: String?       // dashed y = x reference with its meaning
    var sizes = false           // marker area follows `band`
    var lines: Set<String> = []     // series of a scatter chart that are drawn as lines
    var ramp = false            // series are steps from low to high
    var height: CGFloat = 300
    @State private var hover: CurvePoint?
    @State private var asTable = false

    private var order: [String] {
        var seen = Set<String>(), out = [String]()
        for p in points where seen.insert(p.series).inserted { out.append(p.series) }
        return out
    }
    var body: some View {
        // Scatter groups beyond eight fold into one neutral group.
        let names = order, kept = Array(names.prefix(names.count > 8 ? 7 : 8)), folded = names.count > 8
        let domain = kept + (folded ? ["Other"] : []), colors = (ramp ? Color.steps(kept) : Array(Color.series.prefix(kept.count))) + (folded ? [Color.other] : [])
        let keptSet = Set(kept)
        VStack(alignment: .trailing, spacing: 6) {
            if asTable { DataGrid(table: tableView) } else {
                chart(keptSet).chartForegroundStyleScale(domain: domain, range: colors)
                    .chartLegend(names.count > 1 ? .visible : .hidden).chartXAxis { AxisMarks(preset: logX ? .automatic : .aligned) }.chartXAxisLabel(x).chartYAxisLabel(y).frame(height: height)
            }
            Button { asTable.toggle() } label: { Label(asTable ? "Show Chart" : "Show Table", systemImage: asTable ? "chart.xyaxis.line" : "tablecells") }.buttonStyle(IconStyle()).help(asTable ? "Show the chart" : "Show the numbers as a table")
        }
    }
    private var tableView: EidoCore.Table {
        EidoCore.Table(columns: [Column(name: x, values: .numeric(points.map(\.x))), Column(name: y, values: .numeric(points.map(\.y))), Column(name: "Series", values: .text(points.map(\.series)))])
    }
    private var reference: ClosedRange<Double> {
        let v = points.flatMap { [$0.x, $0.y] }
        return unit || v.isEmpty ? 0...1 : v.min()!...max(v.max()!, v.min()! + 1e-9)
    }
    private func domain(_ v: [Double]) -> ClosedRange<Double> {
        guard let a = v.min(), let b = v.max() else { return 0...1 }
        let pad = b > a ? (b - a) * (sizes ? 0.15 : 0.05) : max(abs(a) * 0.05, 0.5)
        return (a - pad)...(b + pad)
    }
    @ViewBuilder private func chart(_ kept: Set<String>) -> some View {
        let base = Chart {
            if let diagonal {
                LineMark(x: .value(x, reference.lowerBound), y: .value(y, reference.lowerBound), series: .value("s", "reference")).foregroundStyle(Color.secondary).lineStyle(StrokeStyle(lineWidth: 1.5, dash: [6, 4]))
                LineMark(x: .value(x, reference.upperBound), y: .value(y, reference.upperBound), series: .value("s", "reference")).foregroundStyle(Color.secondary).lineStyle(StrokeStyle(lineWidth: 1.5, dash: [6, 4]))
                PointMark(x: .value(x, (reference.lowerBound + reference.upperBound) / 2), y: .value(y, (reference.lowerBound + reference.upperBound) / 2)).symbolSize(0)
                    .annotation(position: .bottomTrailing, spacing: 10) { Text(diagonal).font(.caption).foregroundStyle(.secondary) }
            }
            ForEach(points) { p in
                let s = kept.contains(p.series) ? p.series : "Other"
                if style == .line || lines.contains(p.series) {
                    LineMark(x: .value(x, p.x), y: .value(y, p.y), series: .value("Series", p.series)).foregroundStyle(by: .value("Series", s)).lineStyle(StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
                    if points.count <= 40 { PointMark(x: .value(x, p.x), y: .value(y, p.y)).foregroundStyle(by: .value("Series", s)).symbolSize(50) }
                } else {
                    PointMark(x: .value(x, p.x), y: .value(y, p.y)).foregroundStyle(by: .value("Series", s)).symbolSize(sizes ? 200 + 1800 * p.band / (points.map(\.band).max() ?? 1) : (points.count > 800 ? 18 : 42)).opacity(sizes ? 0.8 : 0.65)
                }
            }
            if let h = hover {
                PointMark(x: .value(x, h.x), y: .value(y, h.y)).foregroundStyle(Color.primary).symbolSize(70)
                    .annotation(position: .automatic, overflowResolution: .init(x: .fit(to: .chart), y: .fit(to: .chart))) { Readout(title: h.series, lines: ["\(x): \(number(h.x))", "\(y): \(number(h.y))"] + (h.band > 0 ? [sizes ? "Rows: \(number(h.band))" : "± \(number(h.band))"] : [])) }
            }
        }
        .chartOverlay { proxy in
            GeometryReader { g in
                Rectangle().fill(.clear).contentShape(Rectangle()).onContinuousHover { phase in
                    guard case .active(let at) = phase, let frame = proxy.plotFrame else { hover = nil; return }
                    hover = nearest(CGPoint(x: at.x - g[frame].origin.x, y: at.y - g[frame].origin.y), proxy)
                }
            }
        }
        if unit { base.chartXScale(domain: 0...1).chartYScale(domain: 0...1) }
        else if logX { base.chartXScale(type: .log).chartYScale(domain: domain(points.map(\.y))) }
        else { base.chartXScale(domain: domain(points.map(\.x))).chartYScale(domain: domain(points.map(\.y))) }
    }
    private func nearest(_ at: CGPoint, _ proxy: ChartProxy) -> CurvePoint? {
        var best: CurvePoint?, d = CGFloat(40 * 40)
        for p in points {
            guard let a = proxy.position(forX: p.x), let b = proxy.position(forY: p.y) else { continue }
            let q = (a - at.x) * (a - at.x) + (b - at.y) * (b - at.y)
            if q < d { d = q; best = p }
        }
        return best
    }
}
struct Readout: View {
    let title: String, lines: [String]
    var body: some View {
        VStack(alignment: .leading, spacing: 2) { Text(title).font(.caption.weight(.semibold)); ForEach(lines, id: \.self) { Text($0).font(.caption.monospacedDigit()) } }
            .padding(8).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 7))
    }
}
/// Horizontal bars with the value at the tip.
struct BarList: View {
    struct Item: Identifiable { let id: Int; let name: String; let value: Double; var detail = "" }
    let items: [Item]
    var signed = false
    var body: some View {
        Chart(items) { i in
            BarMark(x: .value("Value", i.value), y: .value("Name", "\(i.id)"), height: .fixed(14))
                .foregroundStyle(signed && i.value < 0 ? Color.series[7] : Color.series[0]).cornerRadius(4)
                .annotation(position: i.value < 0 ? .leading : .trailing) { Text(number(i.value)).font(.caption.monospacedDigit()).foregroundStyle(.secondary) }
        }
        .chartYScale(domain: items.map { "\($0.id)" })
        .chartYAxis { AxisMarks(preset: .extended, position: .leading) { v in AxisValueLabel(centered: true) { if let s = v.as(String.self), let i = items.first(where: { "\($0.id)" == s }) { Text(i.name).font(.caption).lineLimit(1) } } } }
        .frame(height: CGFloat(items.count) * 26 + 40)
    }
}
struct Histogram: View {
    let values: [Double]
    let label: String
    var height: CGFloat = 220
    var color = Color.series[0]
    var body: some View {
        let p = DataProfile(EidoCore.Table(columns: [Column(name: label, values: .numeric(values))])).columns[0]
        ColumnBars(profile: p, color: color).frame(height: height)
    }
}
struct ColumnBars: View {
    let profile: ColumnProfile
    var axes = true
    var color = Color.series[0]
    var body: some View {
        // Even an empty axis label takes up room, so small tiles leave the labels out.
        if axes { bars.chartXAxisLabel(profile.name).chartYAxisLabel("Rows") } else { bars.chartXAxis(.hidden).chartYAxis(.hidden) }
    }
    private var bars: some View {
        Chart(profile.bins) { b in
            if profile.isNumeric {
                RectangleMark(xStart: .value("From", b.low), xEnd: .value("To", b.high), yStart: .value("Rows", 0), yEnd: .value("Rows", b.count)).foregroundStyle(color).cornerRadius(2)
            } else { BarMark(x: .value("Value", b.label), y: .value("Rows", b.count), width: .automatic).foregroundStyle(color).cornerRadius(3) }
        }
        .modifier(BinScale(profile: profile))
    }
}
/// Bars fill the plot from edge to edge.
private struct BinScale: ViewModifier {
    let profile: ColumnProfile
    func body(content: Content) -> some View {
        let top = Double(max(1, profile.bins.map(\.count).max() ?? 1)) * 1.05
        if profile.isNumeric, let a = profile.bins.first?.low, let b = profile.bins.last?.high, a < b { content.chartXAxis { AxisMarks(preset: .aligned) }.chartXScale(domain: a...b).chartYScale(domain: 0...top) }
        else { content.chartYScale(domain: 0...top) }
    }
}
