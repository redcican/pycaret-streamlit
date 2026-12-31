import SwiftUI
import EidoCore

/// The main action of a screen. It lives in the toolbar, runs with ⌘R and turns into Stop while work is going on.
struct RunButton: View {
    @Environment(Store.self) private var store
    let title: String
    var icon = "play.fill"
    var disabled = false
    let action: () -> Void
    var body: some View {
        if store.busy != nil {
            Button { store.cancel() } label: { Label("Stop", systemImage: "stop.fill").labelStyle(.titleAndIcon) }.help("Stop (⌘.)")
        } else {
            Button(action: action) { Label(title, systemImage: icon).labelStyle(.titleAndIcon) }
                .buttonStyle(.borderedProminent).keyboardShortcut("r").disabled(disabled).help("\(title) (⌘R)")
        }
    }
}
struct InspectorButton: View {
    @Environment(Store.self) private var store
    var body: some View { Button { store.inspector.toggle() } label: { Label("Inspector", systemImage: "sidebar.trailing") }.help("Show or hide the options (⌥⌘I)") }
}

/// Small icon button that lights up under the pointer and sinks when pressed.
struct IconStyle: ButtonStyle {
    var tint: Color?
    func makeBody(configuration c: Configuration) -> some View { Face(c: c, tint: tint) }
    private struct Face: View {
        let c: Configuration, tint: Color?
        @Environment(\.isEnabled) private var enabled
        @Environment(\.accessibilityReduceMotion) private var still
        @State private var over = false
        var body: some View {
            c.label.labelStyle(.iconOnly).foregroundStyle(tint ?? (over ? Color.primary : Color.secondary)).frame(width: 26, height: 24)
                .background(Color.primary.opacity(!enabled ? 0 : (c.isPressed ? 0.16 : (over ? 0.09 : 0))), in: RoundedRectangle(cornerRadius: 6))
                .scaleEffect(c.isPressed && !still ? 0.9 : 1).opacity(enabled ? 1 : 0.35).contentShape(Rectangle())
                .onHover { over = $0 }.animation(.easeOut(duration: 0.12), value: over).animation(.easeOut(duration: 0.08), value: c.isPressed)
        }
    }
}
/// Larger selectable tile with hover, press and selected states.
struct TileStyle: ButtonStyle {
    var selected = false
    func makeBody(configuration c: Configuration) -> some View { Face(c: c, selected: selected) }
    private struct Face: View {
        let c: Configuration, selected: Bool
        @Environment(\.accessibilityReduceMotion) private var still
        @State private var over = false
        var body: some View {
            c.label
                .background(selected ? Color.accentColor.opacity(0.14) : Color.primary.opacity(over ? 0.07 : 0.03), in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(selected ? Color.accentColor : Color.primary.opacity(over ? 0.18 : 0.08), lineWidth: selected ? 1.5 : 1))
                .scaleEffect(c.isPressed && !still ? 0.98 : 1).contentShape(RoundedRectangle(cornerRadius: 10))
                .onHover { over = $0 }.animation(.easeOut(duration: 0.12), value: over).animation(.snappy(duration: 0.15), value: selected).animation(.easeOut(duration: 0.08), value: c.isPressed)
        }
    }
}
/// A task or option shown as an icon, a name and one line of explanation.
struct ChoiceTile: View {
    let title: String, text: String, icon: String, selected: Bool
    var disabled = false
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack(spacing: 11) {
                Image(systemName: icon).font(.title2).foregroundStyle(selected ? Color.accentColor : .secondary).frame(width: 30)
                VStack(alignment: .leading, spacing: 2) { Text(title).font(.callout.weight(.semibold)); Text(text).font(.caption).foregroundStyle(.secondary).lineLimit(2) }
                Spacer(minLength: 0)
            }.padding(11).frame(maxWidth: .infinity, minHeight: 58, maxHeight: .infinity, alignment: .leading)
        }.buttonStyle(TileStyle(selected: selected)).disabled(disabled).opacity(disabled ? 0.45 : 1).accessibilityAddTraits(selected ? .isSelected : [])
    }
}
/// Segmented control with an icon and a name on every segment. The system one shows only one of the two.
struct IconTabs<T: Hashable>: View {
    let items: [(T, String, String)]     // value, name, symbol
    @Binding var selection: T
    var icons = true
    var body: some View {
        HStack(spacing: 2) {
            ForEach(items.indices, id: \.self) { i in
                Button { selection = items[i].0 } label: { HStack(spacing: 6) { if icons { Image(systemName: items[i].2) }; Text(items[i].1) }.font(.callout).lineLimit(1).fixedSize().padding(.horizontal, 10).padding(.vertical, 5) }
                    .buttonStyle(SegmentStyle(selected: selection == items[i].0)).accessibilityAddTraits(selection == items[i].0 ? .isSelected : [])
            }
        }.padding(2).background(Color.primary.opacity(0.05), in: Capsule())
    }
}
private struct SegmentStyle: ButtonStyle {
    let selected: Bool
    func makeBody(configuration c: Configuration) -> some View { Face(c: c, selected: selected) }
    private struct Face: View {
        let c: Configuration, selected: Bool
        @State private var over = false
        var body: some View {
            c.label.foregroundStyle(selected ? Color.white : Color.primary)
                .background(selected ? Color.accentColor : Color.primary.opacity(c.isPressed ? 0.14 : (over ? 0.08 : 0)), in: Capsule())
                .contentShape(Capsule()).onHover { over = $0 }.animation(.easeOut(duration: 0.12), value: over).animation(.snappy(duration: 0.18), value: selected)
        }
    }
}
/// Tabs in a bar under the toolbar, where they never fall into the overflow menu.
struct TabBar<T: Hashable>: View {
    let items: [(T, String, String)]
    @Binding var selection: T
    var body: some View {
        VStack(spacing: 0) {
            // In a narrow pane the names matter more than the icons.
            ViewThatFits(in: .horizontal) { IconTabs(items: items, selection: $selection); IconTabs(items: items, selection: $selection, icons: false) }
                .padding(.vertical, 6).frame(maxWidth: .infinity).background(.bar)
            Divider()
        }
    }
}
/// Two panes with a divider that can be dragged. VSplitView next to an inspector sends AppKit into an endless
/// layout loop on narrow windows and ends the app, so this one does its own layout.
struct StackedPanes<Top: View, Bottom: View>: View {
    @Binding var lower: CGFloat
    @ViewBuilder var top: Top
    @ViewBuilder var bottom: Bottom
    @State private var start: CGFloat?
    @State private var over = false
    var body: some View {
        GeometryReader { g in
            let most = max(130, g.size.height - 200), h = min(max(130, lower), most)
            VStack(spacing: 0) {
                top.frame(maxWidth: .infinity, maxHeight: .infinity)
                Divider().overlay(over || start != nil ? Color.accentColor : .clear)
                    .overlay {
                        Color.clear.frame(height: 9).contentShape(Rectangle())
                            .onHover { over = $0; if $0 { NSCursor.resizeUpDown.push() } else { NSCursor.pop() } }
                            .gesture(DragGesture(minimumDistance: 1, coordinateSpace: .global).onChanged { d in
                                let s = start ?? h
                                start = s; lower = min(max(130, s - d.translation.height), most)
                            }.onEnded { _ in start = nil })
                    }.zIndex(1)
                bottom.frame(maxWidth: .infinity).frame(height: h)
            }
        }
    }
}
/// One entry of the list at the left of Analyze and Explore.
struct SideRow: View {
    let title: String, icon: String
    var detail: String?
    var color: Color?
    var body: some View {
        Label { VStack(alignment: .leading, spacing: 1) { name.lineLimit(1); if let detail { Text(detail).font(.caption).foregroundStyle(.secondary).lineLimit(1) } } } icon: { if let color { Image(systemName: icon).foregroundStyle(color) } else { Image(systemName: icon) } }.help(title)
    }
    private var name: Text { color.map { Text(title).fontWeight(.semibold).foregroundStyle($0) } ?? Text(title) }
}
/// Title row above a table or chart that fills the window.
struct PaneHeader<Trailing: View>: View {
    let title: String, icon: String
    var note: String?
    @ViewBuilder var trailing: Trailing
    var body: some View {
        HStack(spacing: 8) {
            Label(title, systemImage: icon).font(.headline)
            if let note { Text(note).font(.callout).foregroundStyle(.secondary).lineLimit(1) }
            Spacer()
            trailing
        }.padding(.horizontal, 14).frame(height: 38).background(.bar)
    }
}
struct Tag: View {
    let text: String
    var icon: String?
    var color = Color.secondary
    var body: some View {
        HStack(spacing: 3) { if let icon { Image(systemName: icon) }; Text(text) }.font(.caption2.weight(.medium)).lineLimit(1).fixedSize().foregroundStyle(color)
            .padding(.horizontal, 6).padding(.vertical, 2).background(color.opacity(0.13), in: Capsule())
    }
}
/// Warnings about the data, each with the action that settles it.
struct ChecksPanel: View {
    @Environment(Store.self) private var store
    @State private var open = true
    var body: some View {
        if !store.checks.isEmpty {
            DisclosureGroup(isExpanded: $open) {
                // Up to three warnings show in full. A longer list scrolls, so the table below keeps its room.
                let list = VStack(spacing: 0) {
                    ForEach(store.checks) { c in
                        Divider()
                        HStack(spacing: 12) {
                            Image(systemName: icon(c)).foregroundStyle(Color.warning).frame(width: 22)
                            VStack(alignment: .leading, spacing: 2) { Text(c.title).font(.callout.weight(.medium)); Text(c.detail).font(.caption).foregroundStyle(.secondary).lineLimit(3) }
                            Spacer()
                            if let n = c.column, c.kind != .hiddenMissing { Button("Ignore Column", systemImage: "eye.slash") { store.config.ignored.insert(n) }.help("Leave \(n) out of every model") }
                            if c.kind == .rowOrder { Button("Choose a Group Column…", systemImage: "rectangle.3.group") { store.section = .prepare }.help("In Prepare, choose the column that names the batch or group") }
                        }.padding(.vertical, 8)
                    }
                }
                if store.checks.count > 3 { ScrollView { list }.frame(height: 180) } else { list }
            } label: { Label(store.checks.count == 1 ? "1 thing to check in this data" : "\(store.checks.count) things to check in this data", systemImage: "exclamationmark.triangle.fill").font(.callout.weight(.semibold)).symbolRenderingMode(.multicolor) }
            .padding(12).background(Color.warning.opacity(0.09), in: RoundedRectangle(cornerRadius: 10))
        }
    }
    private func icon(_ c: DataCheck) -> String {
        switch c.kind {
        case .rowNumber: return "number"
        case .givesAnswer: return "lock.open"
        case .dominates: return "scalemass"
        case .rowOrder: return "arrow.up.arrow.down"
        case .duplicates: return "doc.on.doc"
        case .hiddenMissing: return "questionmark.square.dashed"
        }
    }
}
struct TrustPanel: View {
    @Environment(Store.self) private var store
    let e: Experiment, m: ModelEntry
    /// Being no better than guessing matters more than anything else on the list.
    private func headline(_ p: [TrustPoint], _ worst: Int) -> String {
        if let first = p.first, first.level != .good { return first.title }
        return worst == 0 ? "This model looks trustworthy" : (worst == 1 ? "Usable, with points to check" : "Do not rely on this model yet")
    }
    /// Columns that make the scores look better than they are and are still in use.
    private var leaks: [String] {
        (m.checks ?? store.checks).filter { $0.kind == .rowNumber || $0.kind == .givesAnswer }.compactMap(\.column).filter { !store.config.ignored.contains($0) }
    }
    var body: some View {
        let points = Trust.review(m.model, cv: m.cv, in: e, checks: m.checks ?? store.checks)
        let worst = points.map(\.level.rawValue).max() ?? 0
        Card {
            HStack(spacing: 14) {
                Image(systemName: worst == 0 ? "checkmark.seal.fill" : (worst == 1 ? "exclamationmark.triangle.fill" : "xmark.octagon.fill")).font(.system(size: 34)).foregroundStyle(color(worst)).symbolEffect(.bounce, value: m.id)
                VStack(alignment: .leading, spacing: 3) {
                    Text(headline(points, worst)).font(.title3.weight(.semibold))
                    HStack(spacing: 8) { Text(m.model.name).foregroundStyle(.secondary); Tag(text: "predicts \(m.model.target)", icon: "scope", color: .target) }
                }
            }
            ForEach(points) { p in
                Divider()
                HStack(alignment: .firstTextBaseline, spacing: 12) {
                    Image(systemName: p.level == .good ? "checkmark.circle.fill" : (p.level == .check ? "exclamationmark.triangle.fill" : "xmark.circle.fill")).foregroundStyle(color(p.level.rawValue)).frame(width: 20)
                    VStack(alignment: .leading, spacing: 2) { Text(p.title).font(.callout.weight(.semibold)); Text(p.detail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
                }
            }
            if !leaks.isEmpty {
                Button(leaks.count == 1 ? "Ignore \(leaks[0]) and Train Again" : "Ignore \(leaks.count) Columns and Train Again", systemImage: "eye.slash") {
                    store.config.ignored.formUnion(leaks); store.options.mode = .compare; store.section = .train; store.runTraining()
                }.disabled(store.busy != nil || store.task == .clustering).help("Trains without " + leaks.joined(separator: ", "))
            }
        }
    }
    private func color(_ l: Int) -> Color { l == 0 ? .good : (l == 1 ? .warning : Color.series[7]) }
}
