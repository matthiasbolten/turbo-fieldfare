import Foundation
import Testing
import TurboFieldfare
@testable import TurboFieldfareAppCore

/// "This model cannot host a companion pack" and "the pack on disk is damaged"
/// are different answers and need different states.
///
/// `VisionPackLocation.companionURL` throws for exactly one reason — a directory
/// name that does not end in `.gturbo` — and reporting that as `.partial`
/// printed a raw `invalidTextModelPath(...)` under "Needs repair" and offered a
/// Repair button for a pack that could never be located.
@Suite struct AppVisionPackLayoutProbeTests {
    @Test func adirectoryThatCannotHostAPackIsNotReportedAsDamaged() throws {
        let root = try Self.makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4-model", isDirectory: true)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)

        let status = AppVisionPackInstallationProbe.status(at: model)

        #expect(status == .unsupportedLayout)
        if case .partial(let message) = status {
            Issue.record("a non-.gturbo layout was reported as damaged: \(message)")
        }
    }

    /// The `.gturbo` layout with no companion beside it is the ordinary
    /// "not installed yet" case, and has to stay distinguishable from the one
    /// above — that is the whole point of the new state.
    @Test func agturboDirectoryWithNoCompanionIsMissingRatherThanUnsupported() throws {
        let root = try Self.makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)

        #expect(AppVisionPackInstallationProbe.status(at: model) == .missing)
    }

    /// A layout with nowhere to put a pack cannot be repaired by downloading
    /// one, so the install action must not be offered.
    @MainActor
    @Test func alayoutThatCannotHostAPackIsNotOfferedAnInstall() throws {
        let root = try Self.makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = root.appendingPathComponent("gemma4-model", isDirectory: true)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)

        let app = AppModel(modelDirectory: model)

        #expect(app.visionInstallationStatus == .unsupportedLayout)
        #expect(!app.canInstallVisionPack,
                "a pack was offered for a directory that cannot hold one")
        #expect(!app.isVisionPackInstalled)
    }

    @MainActor
    @Test func unsupportedHardwareIsNotOfferedAVisionInstall() throws {
        let model = try makeCompleteModelInstall("unsupported-vision-hardware")
        defer { try? FileManager.default.removeItem(at: model) }
        let installer = MockVisionPackInstallerClient(events: [.checking])
        let supported = AppModel(
            modelDirectory: model,
            visionInstaller: installer,
            visionRuntimeSupported: true)
        let unsupported = AppModel(
            modelDirectory: model,
            visionInstaller: installer,
            visionRuntimeSupported: false)

        #expect(supported.canInstallVisionPack,
                "the fixture did not otherwise qualify for installation")
        #expect(!unsupported.canInstallVisionPack)
        unsupported.installVisionPack()
        #expect(unsupported.visionInstallState == .idle,
                "unsupported hardware started a companion download")

        unsupported.visionInstallState = .readyToActivate(model)
        #expect(!unsupported.canActivateVisionPack)
        unsupported.activateVisionPack()
        #expect(installer.activationCount == 0,
                "unsupported hardware started companion activation")
    }

    /// Both Qwen models offer their pack, and image input opens once the pack is
    /// installed, as for Gemma: neither before nor without it.
    @MainActor
    @Test(arguments: [ModelFamily.qwen36, .qwen4])
    func qwenTakesImagesOnceItsPackIsInstalled(family: ModelFamily) throws {
        let model = try makeCompleteModelInstall("qwen-pack-gating")
        defer { try? FileManager.default.removeItem(at: model) }
        let manifestURL = model.appendingPathComponent("manifest.json")
        var json = try #require(JSONSerialization.jsonObject(
            with: Data(contentsOf: manifestURL)) as? [String: Any])
        var arch = try #require(json["arch"] as? [String: Any])
        arch["family"] = family.rawValue
        json["arch"] = arch
        try JSONSerialization.data(withJSONObject: json).write(to: manifestURL)
        let installer = MockVisionPackInstallerClient(events: [.checking])
        let app = AppModel(modelDirectory: model, visionInstaller: installer,
                           visionRuntimeSupported: true)

        #expect(app.activeFamily == family)
        #expect(app.visionPackSupported)
        #expect(app.visionRuntimeEnabled)
        #expect(!app.isImageInputAvailable, "Qwen image input opened without its pack")
        // The Gemma-shaped fixture is not a complete Qwen text install, so
        // the probe result is replaced; what is checked is that download and
        // activation follow the pack.
        app.installationStatus = .complete
        app.refreshVisionInstallReadiness()
        #expect(app.canInstallVisionPack, "the Qwen pack was not offered for download")
        app.visionInstallState = .readyToActivate(model)
        #expect(app.canActivateVisionPack, "a prepared Qwen pack could not be activated")
        #expect(!app.isImageInputAvailable, "a prepared but not activated pack opened image input")
        app.visionInstallationStatus = .complete
        #expect(app.isVisionPackInstalled)
        #expect(app.isImageInputAvailable, "Qwen image input stayed closed with its pack installed")
    }

    /// Unsupported hardware keeps Qwen's image input closed with the pack.
    @MainActor
    @Test func qwenOnUnsupportedHardwareTakesNoImages() throws {
        let model = try makeCompleteModelInstall("qwen-pack-unsupported")
        defer { try? FileManager.default.removeItem(at: model) }
        let manifestURL = model.appendingPathComponent("manifest.json")
        var json = try #require(JSONSerialization.jsonObject(
            with: Data(contentsOf: manifestURL)) as? [String: Any])
        var arch = try #require(json["arch"] as? [String: Any])
        arch["family"] = "qwen36"
        json["arch"] = arch
        try JSONSerialization.data(withJSONObject: json).write(to: manifestURL)
        let app = AppModel(modelDirectory: model,
                           visionInstaller: MockVisionPackInstallerClient(events: [.checking]),
                           visionRuntimeSupported: false)
        app.visionInstallationStatus = .complete
        #expect(!app.isImageInputAvailable)
    }

    /// The same installed pack opens image input for Gemma.
    @MainActor
    @Test func gemmaWithItsPackInstalledTakesImages() throws {
        let model = try makeCompleteModelInstall("gemma-pack-gating")
        defer { try? FileManager.default.removeItem(at: model) }
        let app = AppModel(modelDirectory: model,
                           visionInstaller: MockVisionPackInstallerClient(events: [.checking]),
                           visionRuntimeSupported: true)
        app.visionInstallationStatus = .complete
        #expect(app.isImageInputAvailable)
    }

    /// A prepared pack that stops passing its check (its checkpoint or files
    /// changed while the app was in the background) no longer offers
    /// Activate.
    @MainActor
    @Test func aprepareThatNoLongerPassesWithdrawsActivate() throws {
        let model = try makeCompleteModelInstall("stale-ready")
        defer { try? FileManager.default.removeItem(at: model) }
        let installer = MockVisionPackInstallerClient(events: [.checking], preparedValid: true)
        let app = AppModel(modelDirectory: model, visionInstaller: installer,
                           visionRuntimeSupported: true)
        app.refreshVisionInstallReadiness()
        guard case .readyToActivate = app.visionInstallState else {
            Issue.record("a valid prepared pack was not offered for activation")
            return
        }
        #expect(app.canActivateVisionPack)

        installer.setPreparedValid(false)
        app.refreshVisionInstallReadiness()

        #expect(!app.canActivateVisionPack)
        if case .readyToActivate = app.visionInstallState {
            Issue.record("Activate stayed offered for a pack that no longer passes")
        }
    }

    private static func makeTemporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("vision-layout-probe-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        return directory
    }
}
