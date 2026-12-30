import SwiftUI
import EidoCore

@main
struct EidoApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var store = Store.shared
    var body: some Scene {
        Window("Eido", id: "main") {
            RootView()
                .environment(store)
                .frame(minWidth: 1100, minHeight: 660)
                .task { await DemoMode.runIfRequested(store) }
        }
        .defaultSize(width: 1320, height: 840)
        .windowToolbarStyle(.unified)
        .commands {
            SidebarCommands()
            CommandGroup(replacing: .newItem) {
                Button("Open Data…") { store.openData() }.keyboardShortcut("o")
                Button("Open Model…") { store.openModel() }.keyboardShortcut("o", modifiers: [.command, .shift])
                Button("Examples…") { store.showExamples = true }.keyboardShortcut("e", modifiers: [.command, .shift])
                Divider()
                Button("Save Model…") { store.saveModel(finalize: false) }.keyboardShortcut("s").disabled(store.current == nil && store.clusters == nil)
            }
            CommandGroup(after: .sidebar) {
                Button(store.inspector ? "Hide Inspector" : "Show Inspector") { store.inspector.toggle() }.keyboardShortcut("i", modifiers: [.command, .option])
            }
            CommandMenu("Go") {
                ForEach(Array(Store.Section.allCases.enumerated()), id: \.element) { i, s in
                    Button(s.rawValue) { store.section = s }.keyboardShortcut(KeyEquivalent(Character("\(i + 1)")))
                }
                Divider()
                Button("Previous Step") { store.step(-1) }.keyboardShortcut("[").disabled(store.section == Store.Section.allCases.first)
                Button("Next Step") { store.step(1) }.keyboardShortcut("]").disabled(store.section == Store.Section.allCases.last)
            }
            CommandMenu("Model") {
                Button("Prepare Data") { store.section = .prepare; store.prepare() }.disabled(store.table == nil || store.busy != nil)
                Button("Build Best Blend") { store.section = .train; store.autoBlend(store.rankMetric) }.disabled(!store.canBlend)
                Divider()
                ForEach(store.models.prefix(9)) { m in
                    Toggle(m.model.name, isOn: Binding(get: { store.currentID == m.id }, set: { _ in store.currentID = m.id }))
                }
                if !store.models.isEmpty { Divider() }
                Button("Stop") { store.cancel() }.keyboardShortcut(".").disabled(store.busy == nil)
            }
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ n: Notification) { NSApp.setActivationPolicy(.regular); NSApp.activate(ignoringOtherApps: true) }
    func applicationShouldTerminateAfterLastWindowClosed(_ s: NSApplication) -> Bool { true }
    /// Files dropped on the Dock icon or opened with Eido from Finder.
    func application(_ a: NSApplication, open urls: [URL]) { if let u = urls.first { Store.shared.open(u) } }
}

struct RootView: View {
    @Environment(Store.self) private var store
    var body: some View {
        @Bindable var store = store
        NavigationSplitView {
            List(selection: Binding<Store.Section?>(get: { store.section }, set: { if let s = $0 { store.section = s } })) {
                ForEach(Store.Section.groups, id: \.0) { name, items in
                    SwiftUI.Section(name) { ForEach(items, id: \.self) { StepRow(step: $0).tag($0) } }
                }
            }
            .navigationSplitViewColumnWidth(min: 200, ideal: 220, max: 280)
            .safeAreaInset(edge: .bottom) { ProjectFooter() }
        } detail: {
            detail
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color.surface)
                .overlay(alignment: .bottom) { if store.busy != nil { BusyBar().transition(.move(edge: .bottom).combined(with: .opacity)) } }
                .animation(.snappy(duration: 0.25), value: store.busy != nil)
                .navigationTitle(store.section.rawValue)
                .navigationSubtitle(store.fileName ?? "")
                .toolbar {
                    ToolbarItemGroup(placement: .navigation) {
                        Button { store.step(-1) } label: { Label("Previous Step", systemImage: "chevron.left") }.help("Previous step (⌘[)").disabled(store.section == Store.Section.allCases.first)
                        Button { store.step(1) } label: { Label("Next Step", systemImage: "chevron.right") }.help("Next step (⌘])").disabled(store.section == Store.Section.allCases.last)
                    }
                    ToolbarItemGroup(placement: .secondaryAction) {
                        Menu { Button("Open Data…", systemImage: "tablecells") { store.openData() }; Button("Open Model…", systemImage: "shippingbox") { store.openModel() }; Button("Examples…", systemImage: "books.vertical") { store.showExamples = true } } label: { Label("Open", systemImage: "folder") }.help("Open data or a saved model")
                        Button { store.saveModel(finalize: false) } label: { Label("Save Model", systemImage: "square.and.arrow.down") }.help("Save the selected model (⌘S)").disabled(store.current == nil && store.clusters == nil)
                    }
                }
        }
        .sheet(isPresented: $store.showExamples) { ExamplesSheet() }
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

private struct StepRow: View {
    @Environment(Store.self) private var store
    let step: Store.Section
    var body: some View {
        HStack {
            Label(step.rawValue, systemImage: step.icon)
            Spacer()
            if store.busy != nil && store.busyIn == step { ProgressView().controlSize(.mini) }
            else if step == .train && store.models.count > 0 { Text("\(store.models.count)").font(.caption.monospacedDigit()).foregroundStyle(.secondary) }
            else if store.isDone(step) { Image(systemName: "checkmark.circle.fill").foregroundStyle(Color.good).imageScale(.small).help("Done") }
        }
    }
}

/// The open file and a quick way to switch the model in use.
private struct ProjectFooter: View {
    @Environment(Store.self) private var store
    var body: some View {
        if let t = store.table {
            VStack(alignment: .leading, spacing: 8) {
                Divider()
                Label("\(t.rowCount.formatted()) rows, \(t.columns.count) columns", systemImage: "tablecells").font(.caption).foregroundStyle(.secondary)
                if !store.models.isEmpty {
                    Menu {
                        ForEach(store.models) { m in Button { store.currentID = m.id } label: { if store.currentID == m.id { Label(m.model.name, systemImage: "checkmark") } else { Text(m.model.name) } } }
                    } label: { Label(store.current?.model.name ?? "Choose a model", systemImage: "cube").lineLimit(1) }.help("The model used in Analyze, Predict and Inverse Design")
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 12).padding(.bottom, 12)
        }
    }
}

private struct BusyBar: View {
    @Environment(Store.self) private var store
    var body: some View {
        HStack(spacing: 12) {
            if let p = store.progress { ProgressView(value: p).frame(width: 130); Text(p.formatted(.percent.precision(.fractionLength(0)))).font(.caption.monospacedDigit()).foregroundStyle(.secondary) } else { ProgressView().controlSize(.small) }
            Text(store.busy ?? "").lineLimit(1)
            Button { store.cancel() } label: { Image(systemName: "stop.fill") }.buttonStyle(IconStyle()).help("Stop (⌘.)")
        }
        .padding(.leading, 16).padding(.trailing, 8).padding(.vertical, 7)
        .background(.regularMaterial, in: Capsule()).overlay(Capsule().strokeBorder(.quaternary)).shadow(color: .black.opacity(0.18), radius: 12, y: 4)
        .frame(maxWidth: 560).padding(.bottom, 18)
    }
}
