import SwiftUI
import EidoCore

@main
struct EidoApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var store = Store()
    var body: some Scene {
        Window("Eido", id: "main") {
            RootView()
                .environment(store)
                .frame(minWidth: 980, minHeight: 640)
                .task { await DemoMode.runIfRequested(store) }
        }
        .defaultSize(width: 1240, height: 820)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Data…") { store.openData() }.keyboardShortcut("o")
                Button("Open Model…") { store.openModel() }.keyboardShortcut("o", modifiers: [.command, .shift])
                Button("Save Model…") { store.saveModel(finalize: false) }.keyboardShortcut("s").disabled(store.current == nil && store.clusters == nil)
            }
            CommandMenu("Go") {
                ForEach(Array(Store.Section.allCases.enumerated()), id: \.element) { i, s in
                    Button(s.rawValue) { store.section = s }.keyboardShortcut(KeyEquivalent(Character("\(i + 1)")))
                }
            }
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ n: Notification) { NSApp.setActivationPolicy(.regular); NSApp.activate(ignoringOtherApps: true) }
    func applicationShouldTerminateAfterLastWindowClosed(_ s: NSApplication) -> Bool { true }
}

struct RootView: View {
    @Environment(Store.self) private var store
    var body: some View {
        @Bindable var store = store
        NavigationSplitView {
            List(selection: Binding<Store.Section?>(get: { store.section }, set: { if let s = $0 { store.section = s } })) {
                ForEach(Store.Section.allCases, id: \.self) { s in
                    Label(s.rawValue, systemImage: s.icon).badge(store.badge(s)).tag(s)
                }
            }
            .navigationSplitViewColumnWidth(min: 190, ideal: 210)
            .safeAreaInset(edge: .bottom) { ProjectFooter() }
        } detail: {
            detail
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color.surface)
                .safeAreaInset(edge: .bottom) { if store.busy != nil { BusyBar() } }
                .navigationTitle(store.section.rawValue)
                .navigationSubtitle(store.fileName ?? "")
        }
        .alert("Something went wrong", isPresented: Binding(get: { store.error != nil }, set: { if !$0 { store.error = nil } })) {
            Button("OK") { store.error = nil }
        } message: { Text(store.error ?? "") }
    }
    @ViewBuilder private var detail: some View {
        switch store.section {
        case .data: DataScreen()
        case .explore: ExploreScreen()
        case .prepare: PrepareScreen()
        case .train: if store.task == .clustering { ClusterTrainScreen() } else { TrainScreen() }
        case .analyze: if store.task == .clustering { ClusterAnalyzeScreen() } else { AnalyzeScreen() }
        case .predict: PredictScreen()
        case .design: DesignScreen()
        }
    }
}

private struct ProjectFooter: View {
    @Environment(Store.self) private var store
    var body: some View {
        if let t = store.table {
            VStack(alignment: .leading, spacing: 3) {
                Text(store.task.rawValue).font(.caption.weight(.semibold))
                Text("\(t.rowCount.formatted()) rows, \(t.columns.count) columns").font(.caption).foregroundStyle(.secondary)
                if let m = store.current { Text(m.model.name).font(.caption).foregroundStyle(.secondary).lineLimit(2) }
            }
            .frame(maxWidth: .infinity, alignment: .leading).padding(12)
        }
    }
}

private struct BusyBar: View {
    @Environment(Store.self) private var store
    var body: some View {
        HStack(spacing: 12) {
            if let p = store.progress { ProgressView(value: p).frame(width: 140) } else { ProgressView().controlSize(.small) }
            Text(store.busy ?? "").lineLimit(1)
            Spacer()
            Button("Stop") { store.cancel() }
        }
        .padding(.horizontal, 18).padding(.vertical, 10).background(.bar)
    }
}
