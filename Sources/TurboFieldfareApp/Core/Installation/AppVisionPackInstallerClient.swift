import Foundation
import TurboFieldfare

public protocol AppVisionPackInstallerClient: Sendable {
    var descriptor: AppModelInstallDescriptor { get }
    func checkInstallRequirement(textModelDirectory: URL) throws -> AppModelInstallRequirement
    func install(textModelDirectory: URL) -> AsyncThrowingStream<AppModelInstallEvent, Error>
    func preparedInstallIsValid(textModelDirectory: URL) -> Bool
    func activatePreparedInstall(
        textModelDirectory: URL,
        onVerifyProgress: (@Sendable (Double) -> Void)?
    ) async throws -> URL
    func discardPartialInstall(textModelDirectory: URL) async throws
    func removeInstalled(textModelDirectory: URL) async throws
    func cancel()
    /// The pack this client installs beside a text model of `family`.
    func descriptor(for family: ModelFamily) -> AppModelInstallDescriptor
}

extension AppVisionPackInstallerClient {
    public func descriptor(for family: ModelFamily) -> AppModelInstallDescriptor { descriptor }
}
