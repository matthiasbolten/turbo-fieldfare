import Foundation
import Synchronization
import Testing
@testable import TurboFieldfareAppCore

@Suite struct AppModelDescriptorRegistryTests {
    @Test func shippedDescriptorsHaveUniqueStableIDs() {
        let ids = AppModelInstallDescriptor.all.map(\.id)
        #expect(ids == ["gemma4", "qwen36", "inkling2", "qwen4"])
        #expect(AppModelInstallDescriptor.descriptor(id: "qwen4") == .qwen4)
        #expect(AppModelInstallDescriptor.descriptor(id: "inkling2") == .inkling2)
        #expect(Set(ids).count == ids.count)
        #expect(AppModelInstallDescriptor.descriptor(id: "qwen36") == .qwen36)
        #expect(AppModelInstallDescriptor.descriptor(id: "unknown") == nil)
    }

    @Test func installDirectoryFollowsID() {
        #expect(AppModelInstallDescriptor.default.installDirectoryName == "gemma4.gturbo")
        #expect(AppModelInstallDescriptor.qwen36.installDirectoryName == "qwen36.gturbo")
    }

    @Test func adHocDescriptorDerivesFilesystemSafeID() {
        let descriptor = AppModelInstallDescriptor(
            displayName: "Test",
            repoID: "owner/model",
            revision: "main",
            sourceIndexSHA256: String(repeating: "a", count: 64),
            approximateDownloadBytes: 1,
            installedBytes: 1,
            rangeStagingBytes: 0,
            reserveBytes: 0)
        #expect(descriptor.id == "owner--model")
        #expect(!descriptor.installDirectoryName.contains("/"))
    }
}

@Suite struct AppModelSelectionStoreTests {
    @Test func environmentWinsOverStoredPreference() {
        let store = SelectionStoreFixture(environment: "qwen36", stored: "gemma4").store
        #expect(store.load() == .qwen36)
    }

    @Test func storedPreferenceAppliesWithoutEnvironment() {
        let store = SelectionStoreFixture(environment: nil, stored: "qwen36").store
        #expect(store.load() == .qwen36)
    }

    @Test func unknownValuesFallThroughToDefault() {
        let fixture = SelectionStoreFixture(environment: "nope", stored: "also-nope")
        #expect(fixture.store.load() == .default)
        let stored = SelectionStoreFixture(environment: "nope", stored: "qwen36")
        #expect(stored.store.load() == .qwen36)
    }

    @Test func saveWritesTheDescriptorID() {
        let fixture = SelectionStoreFixture(environment: nil, stored: nil)
        fixture.store.save(.qwen36)
        #expect(fixture.stored == "qwen36")
        #expect(fixture.store.load() == .qwen36)
    }
}

@Suite struct AppModelSelectionTests {
    @MainActor
    @Test func selectingAModelRetargetsInstallerDirectoryAndPersists() async {
        let fixture = SelectionStoreFixture(environment: nil, stored: nil)
        let client = MockLifecycleInferenceClient()
        let model = makeModel(client: client, store: fixture.store)
        let gemmaDirectory = directory(for: .default)
        model.loadState = .ready(modelDirectory: gemmaDirectory, loadSeconds: 1)

        await model.selectModel(.qwen36)

        #expect(model.installDescriptor == .qwen36)
        #expect(model.modelPathText == directory(for: .qwen36).path)
        #expect(model.loadState == .notLoaded)
        #expect(model.requiresModelInstallation)
        #expect(fixture.stored == "qwen36")
        await client.waitForUnloadStart()
    }

    @MainActor
    @Test func selectingTheActiveModelIsANoOp() async {
        let fixture = SelectionStoreFixture(environment: nil, stored: nil)
        let model = makeModel(client: MockInferenceClient(), store: fixture.store)
        let directory = model.modelPathText

        await model.selectModel(.default)

        #expect(model.installDescriptor == .default)
        #expect(model.modelPathText == directory)
        #expect(fixture.stored == nil)
    }

    @MainActor
    @Test func switchingIsBlockedWhileBusy() async {
        let busyStates: [(AppModel) -> Void] = [
            { $0.runState = .running },
            { $0.loadState = .loading(.tokenizer) },
            { $0.loadState = .unloading },
            { $0.installState = .copyingPayload(
                reusedBytes: 0, downloadedThisRunBytes: 1, totalBytes: 2) },
            { $0.installState = .discarding },
        ]
        for makeBusy in busyStates {
            let model = makeModel(client: MockInferenceClient(),
                                  store: SelectionStoreFixture(environment: nil, stored: nil).store)
            makeBusy(model)
            #expect(!model.canChangeModel)
            await model.selectModel(.qwen36)
            #expect(model.installDescriptor == .default)
        }
    }

    @MainActor
    @Test func switchingWaitsForThePendingUnload() async {
        let client = MockLifecycleInferenceClient()
        client.suspendUnloads = true
        let model = makeModel(client: client,
                              store: SelectionStoreFixture(environment: nil, stored: nil).store)
        model.loadState = .ready(modelDirectory: directory(for: .default), loadSeconds: 1)

        let first = Task { await model.selectModel(.qwen36) }
        await client.waitForUnloadStart()
        // The first switch still awaits its unload: a second one must not
        // start a concurrent unload on the decode-service pipe.
        #expect(!model.canChangeModel)
        await model.selectModel(.default)
        client.releaseUnloads()
        await first.value
        #expect(model.installDescriptor == .qwen36)
        #expect(model.canChangeModel)
        await model.selectModel(.default)
        #expect(model.installDescriptor == .default)
    }

    @MainActor
    @Test func installedModelsReflectCompleteInstallsPerDescriptor() async throws {
        let gemma = try makeCompleteModelInstall("selection-gemma")
        defer { try? FileManager.default.removeItem(at: gemma) }
        let missing = FileManager.default.temporaryDirectory
            .appendingPathComponent("selection-missing-\(UUID().uuidString).gturbo")
        let model = AppModel(
            client: MockInferenceClient(),
            installer: MockModelInstallerClient(descriptor: .default),
            makeInstaller: { MockModelInstallerClient(descriptor: $0) },
            modelDirectoryForDescriptor: { $0 == .default ? gemma : missing })

        #expect(model.installedModelIDs == ["gemma4"])
        #expect(model.isModelInstalled(.default))
        #expect(!model.isModelInstalled(.qwen36))
        #expect(!model.requiresModelInstallation)

        await model.selectModel(.qwen36)
        #expect(model.requiresModelInstallation)
        await model.selectModel(.default)
        #expect(!model.requiresModelInstallation)
        #expect(model.modelPathText == gemma.standardizedFileURL.path)
    }

    /// The picked model's directory must hold that model: a Gemma install
    /// where Qwen is expected does not count as installed, so the picker
    /// cannot show Qwen while Gemma loads. A directory chosen explicitly
    /// accepts any supported model.
    @MainActor
    @Test func pickedDirectoryMustHoldThePickedModel() async throws {
        let gemma = try makeCompleteModelInstall("picked-gemma")
        defer { try? FileManager.default.removeItem(at: gemma) }
        let custom = try makeCompleteModelInstall("picked-custom")
        defer { try? FileManager.default.removeItem(at: custom) }
        let model = AppModel(
            client: MockInferenceClient(),
            installer: MockModelInstallerClient(descriptor: .default),
            makeInstaller: { MockModelInstallerClient(descriptor: $0) },
            modelDirectoryForDescriptor: { _ in gemma })
        #expect(model.isModelInstalled)

        await model.selectModel(.qwen36)
        #expect(model.installDescriptor == .qwen36)
        #expect(model.modelPathText == gemma.standardizedFileURL.path)
        #expect(!model.isModelInstalled)
        #expect(!model.canLoadModel)

        await model.setModelURL(custom)
        #expect(model.isModelInstalled)
    }

    /// The picked model and a location chosen for it survive a relaunch, also
    /// after switching to another model and back.
    @MainActor
    @Test func pickedModelAndItsLocationSurviveARelaunch() async throws {
        let root = AppModelLocation.canonicalURL(FileManager.default.temporaryDirectory
            .appendingPathComponent("selection-relaunch-\(UUID().uuidString)", isDirectory: true))
        let parent = root.appendingPathComponent("models", isDirectory: true)
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let data = root.appendingPathComponent("app-data", isDirectory: true)
        let fixture = SelectionStoreFixture(environment: nil, stored: nil)
        func launch(_ store: AppModelSelectionStore) -> AppModel {
            AppModel(appDataDirectory: data,
                     environment: ["TURBO_FIELDFARE_APP_DATA_PATH": data.path],
                     client: MockLifecycleInferenceClient(),
                     installer: MockModelInstallerClient(descriptor: .default),
                     settingsPersistenceEnabled: true,
                     makeInstaller: { MockModelInstallerClient(descriptor: $0) },
                     selectionStore: store)
        }
        let model = launch(fixture.store)
        await model.selectModel(.qwen36)
        await model.selectModelLocation(parent, intent: .download)
        let custom = parent.appendingPathComponent("qwen36.gturbo").path
        #expect(model.modelPathText == custom)
        #expect(model.visionRuntimeEnabled)

        let relaunched = launch(fixture.store)
        #expect(relaunched.installDescriptor == .qwen36)
        #expect(relaunched.modelPathText == custom)

        await relaunched.selectModel(.default)
        #expect(relaunched.modelPathText == data.appendingPathComponent("gemma4.gturbo").path)
        #expect(relaunched.visionRuntimeEnabled)
        await relaunched.selectModel(.qwen36)
        #expect(relaunched.modelPathText == custom)

        // The environment names another model than the one last used.
        let overridden = launch(SelectionStoreFixture(environment: "inkling2", stored: "qwen36").store)
        #expect(overridden.installDescriptor == .inkling2)
        #expect(!overridden.supportsExpertPrefetch)
    }

    /// Running the tests once switched the user's own app to another model.
    @MainActor
    @Test func anotherDataDirectoryLeavesTheStoredChoiceAlone() async throws {
        let defaults = try #require(UserDefaults(suiteName: AppModelSelectionStore.defaultsSuiteName))
        let key = AppModelSelectionStore.defaultsKey
        let before = defaults.string(forKey: key)
        defer { if defaults.string(forKey: key) != before { defaults.set(before, forKey: key) } }
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("selection-isolated-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let model = AppModel(appDataDirectory: root, client: MockLifecycleInferenceClient(),
                             settingsPersistenceEnabled: true,
                             modelDirectoryForDescriptor: {
                                 root.appendingPathComponent($0.installDirectoryName)
                             })
        #expect(model.installDescriptor == .default)
        let other = try #require(AppModelInstallDescriptor.all.first {
            $0.id != before && $0 != .default
        })
        await model.selectModel(other)
        #expect(model.installDescriptor == other)
        #expect(defaults.string(forKey: key) == before)
    }

    @MainActor
    private func makeModel(client: any AppInferenceClient,
                           store: AppModelSelectionStore) -> AppModel {
        AppModel(
            client: client,
            installer: MockModelInstallerClient(descriptor: .default),
            makeInstaller: { MockModelInstallerClient(descriptor: $0) },
            modelDirectoryForDescriptor: { directory(for: $0) },
            selectionStore: store)
    }
}

private func directory(for descriptor: AppModelInstallDescriptor) -> URL {
    FileManager.default.temporaryDirectory
        .appendingPathComponent("turbofieldfare-selection-tests", isDirectory: true)
        .appendingPathComponent(descriptor.installDirectoryName, isDirectory: true)
        .standardizedFileURL
}

private final class SelectionStoreFixture: Sendable {
    private let value: Mutex<String?>
    private let environment: String?

    init(environment: String?, stored: String?) {
        self.environment = environment
        self.value = Mutex(stored)
    }

    var stored: String? { value.withLock { $0 } }

    var store: AppModelSelectionStore {
        let environment = self.environment
        return AppModelSelectionStore(
            environment: {
                environment.map { [AppModelSelectionStore.environmentKey: $0] } ?? [:]
            },
            read: { [self] in stored },
            write: { [self] id in value.withLock { $0 = id } })
    }
}
