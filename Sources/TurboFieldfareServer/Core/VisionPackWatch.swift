import Darwin
import Foundation
import TurboFieldfare
import TurboFieldfareFormat

/// Whether the image pack the server opened at startup is still the pack on
/// disk.
///
/// The server verifies the pack once, at load. Afterwards a cached image turn
/// can be continued without the tower ever touching the pack again, and an
/// on-demand tower reopens it only when a new image arrives. Without a
/// recheck, a pack deleted, truncated or replaced while the server runs
/// would keep `/v1/models` advertising images, let image conversations go on
/// from the cache, and turn the next encode into a generic server error.
///
/// The watch compares the folder's identity and each file's name, device,
/// inode, size and modification time with a snapshot taken *before* the tower
/// opened the pack, so a later match also covers the pack that was opened.
/// Files the OS leaves behind are ignored by the runtime's own rule. Any
/// difference turns image support off for the rest of the process: `missing`
/// when the folder is gone, `invalid` otherwise. A pack put back afterwards
/// needs a restart, which runs the full verification again. A folder that
/// merely cannot be read just now is `invalid` for that check only.
///
/// `current()` and `refresh` touch the file system and may block on a stalled
/// volume, so neither runs on the server's event loop; `lastKnown` does not.
public final class VisionPackWatch: @unchecked Sendable {
    /// The pack's files at one moment.
    struct Snapshot: Equatable {
        struct Entry: Equatable {
            let name: String
            let device: Int64
            let inode: UInt64
            let size: Int64
            let modifiedSeconds: Int
            let modifiedNanoseconds: Int
        }

        let device: Int64
        let inode: UInt64
        let entries: [Entry]
    }

    enum Inspection: Equatable {
        case found(Snapshot)
        case missing
        /// The folder is there but could not be read.
        case unreadable
        /// This process had no memory or file descriptors left to look with,
        /// by its `errno`. Says nothing about the pack.
        case outOfResources(Int32)
    }

    private let packURL: URL?
    private let baseline: Snapshot?
    /// Guards `degraded` alone; never held across file access or logging.
    private let lock = NSLock()
    private var degraded: String?
    private let inspector: @Sendable (URL) -> Inspection
    private let queue = DispatchQueue(label: "turbofieldfare.vision-pack-watch")

    /// `capability` is the state the startup check reached. Only `ready` is
    /// watched; any other state is final for the process. `baseline` is the
    /// inspection from before the tower opened the pack; the folder is
    /// compared with it right here, which closes the gap around the open.
    init(capability: String, packURL: URL?, baseline: Inspection? = nil,
         inspector: @escaping @Sendable (URL) -> Inspection = VisionPackWatch.inspect) {
        self.inspector = inspector
        guard capability == "ready" else {
            self.packURL = nil
            self.baseline = nil
            self.degraded = capability
            return
        }
        guard let packURL else {
            self.packURL = nil
            self.baseline = nil
            self.degraded = "missing"
            return
        }
        self.packURL = packURL
        switch baseline ?? inspector(packURL) {
        case .found(let snapshot):
            self.baseline = snapshot
        case .missing:
            self.baseline = nil
            self.degraded = "missing"
        case .unreadable, .outOfResources:
            self.baseline = nil
            self.degraded = "invalid"
        }
        if baseline != nil { _ = current() }
    }

    /// The state the last check left, without touching the file system. A
    /// change since then is caught by the check each image request makes.
    public var lastKnown: String {
        lock.lock()
        defer { lock.unlock() }
        return degraded ?? "ready"
    }

    /// The capability now: `ready` only while the pack is as it was.
    public func current() -> String {
        (try? check()) ?? "invalid"
    }

    /// The same for a request that needs the pack. Running out of memory or
    /// file descriptors is this process's failure and is thrown as such; the
    /// next request looks again.
    func check() throws -> String {
        let known = lastKnown
        guard known == "ready", let packURL, let baseline else { return known }
        switch inspector(packURL) {
        case .found(let now) where now == baseline:
            return lastKnown
        case .found:
            return degrade(to: "invalid", at: packURL)
        case .missing:
            return degrade(to: "missing", at: packURL)
        case .unreadable:
            let known = lastKnown
            return known == "ready" ? "invalid" : known
        case .outOfResources(let code):
            let known = lastKnown
            guard known == "ready" else { return known }
            throw ModelError.posixFailed(call: "inspect(vision pack)", errno: code)
        }
    }

    /// Runs `current()` off the caller's thread. Checks queue up behind one
    /// another, so a stalled volume holds one thread and not one per request.
    func refresh(_ completion: @escaping @Sendable (String) -> Void) {
        queue.async { completion(self.current()) }
    }

    private func degrade(to state: String, at url: URL) -> String {
        lock.lock()
        let first = degraded == nil
        let result = degraded ?? state
        degraded = result
        lock.unlock()
        if first { ServerLog.visionPackChanged(at: url, state: state) }
        return result
    }

    private static func failure(_ code: Int32) -> Inspection {
        VisionPackError.isResourceExhaustion(errno: code) ? .outOfResources(code) : .unreadable
    }

    /// The folder and its files, without what the runtime ignores too
    /// (`GTurboVisionFormatV1.isSidecarEntry`).
    static func inspect(_ url: URL) -> Inspection {
        var folder = stat()
        guard stat(url.path, &folder) == 0 else {
            let code = errno
            if code == ENOENT || code == ENOTDIR { return .missing }
            return failure(code)
        }
        guard folder.st_mode & S_IFMT == S_IFDIR else { return .missing }
        let names: [String]
        do { names = try FileManager.default.contentsOfDirectory(atPath: url.path) }
        catch { return VisionPackError.resourceExhaustionCode(error).map(failure) ?? .unreadable }
        var entries: [Snapshot.Entry] = []
        for name in names.sorted() where !GTurboVisionFormatV1.isSidecarEntry(name) {
            var file = stat()
            // A name listed a moment ago and gone now is a pack in flux; the
            // next check sees which way it went.
            guard lstat(url.appendingPathComponent(name).path, &file) == 0 else {
                return failure(errno)
            }
            entries.append(.init(
                name: name, device: Int64(file.st_dev), inode: UInt64(file.st_ino),
                size: Int64(file.st_size),
                modifiedSeconds: file.st_mtimespec.tv_sec,
                modifiedNanoseconds: file.st_mtimespec.tv_nsec))
        }
        return .found(Snapshot(device: Int64(folder.st_dev), inode: UInt64(folder.st_ino),
                               entries: entries))
    }
}
