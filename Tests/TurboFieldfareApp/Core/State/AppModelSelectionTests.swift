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

        model.selectModel(.qwen36)

        #expect(model.installDescriptor == .qwen36)
        #expect(model.modelPathText == directory(for: .qwen36).path)
        #expect(model.loadState == .notLoaded)
        #expect(model.requiresModelInstallation)
        #expect(fixture.stored == "qwen36")
        await client.waitForUnloadStart()
    }

    @MainActor
    @Test func selectingTheActiveModelIsANoOp() {
        let fixture = SelectionStoreFixture(environment: nil, stored: nil)
        let model = makeModel(client: MockInferenceClient(), store: fixture.store)
        let directory = model.modelPathText

        model.selectModel(.default)

        #expect(model.installDescriptor == .default)
        #expect(model.modelPathText == directory)
        #expect(fixture.stored == nil)
    }

    @MainActor
    @Test func switchingIsBlockedWhileBusy() {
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
            model.selectModel(.qwen36)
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

        model.selectModel(.qwen36)
        await client.waitForUnloadStart()
        // The first unload still awaits its reply: a second switch must not
        // start a concurrent unload on the decode-service pipe.
        #expect(!model.canChangeModel)
        model.selectModel(.default)
        #expect(model.installDescriptor == .qwen36)

        client.releaseUnloads()
        for _ in 0..<200 where !model.canChangeModel {
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        #expect(model.canChangeModel)
        model.selectModel(.default)
        #expect(model.installDescriptor == .default)
    }

    @MainActor
    @Test func installedModelsReflectCompleteInstallsPerDescriptor() throws {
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

        model.selectModel(.qwen36)
        #expect(model.requiresModelInstallation)
        model.selectModel(.default)
        #expect(!model.requiresModelInstallation)
        #expect(model.modelPathText == gemma.standardizedFileURL.path)
    }

    /// The picked model's directory must hold that model: a Gemma install
    /// where Qwen is expected does not count as installed, so the picker
    /// cannot show Qwen while Gemma loads. A directory chosen explicitly
    /// accepts any supported model.
    @MainActor
    @Test func pickedDirectoryMustHoldThePickedModel() throws {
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

        model.selectModel(.qwen36)
        #expect(model.installDescriptor == .qwen36)
        #expect(model.modelPathText == gemma.standardizedFileURL.path)
        #expect(!model.isModelInstalled)
        #expect(!model.canLoadModel)

        model.setModelURL(custom)
        #expect(model.isModelInstalled)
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
