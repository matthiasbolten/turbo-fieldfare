import Foundation
import TurboFieldfareDecodeProtocol

/// The one way events reach the app.
///
/// The command loop, a generation's writer thread and the local server's status
/// all write to the same stream. The lock keeps each frame whole.
final class DecodeEventWriter: @unchecked Sendable {
    private let lock = NSLock()
    private let handle: FileHandle

    init(_ handle: FileHandle) { self.handle = handle }

    func write(_ event: DecodeServiceEvent) throws {
        let frame = try DecodeFrameCodec.encode(event)
        try lock.withLock { try handle.write(contentsOf: frame) }
    }

    func close() { try? handle.close() }
}
