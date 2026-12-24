import Foundation
import Synchronization
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareServerCore

/// The server's recheck of the pack it opened at startup: deleting,
/// truncating, replacing or adding to it turns image support off for the
/// rest of the process, and `/health`, `/v1/models` and admission follow.
@Suite struct VisionPackWatchTests {
    private static func makePack() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("watch-\(UUID()).vision.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: url.appendingPathComponent("manifest.json"))
        try Data(repeating: 7, count: 4_096).write(to: url.appendingPathComponent("vision_weights.bin"))
        return url
    }

    @Test func anUntouchedPackStaysReady() throws {
        let pack = try Self.makePack()
        defer { try? FileManager.default.removeItem(at: pack) }
        let watch = VisionPackWatch(capability: "ready", packURL: pack)
        #expect(watch.current() == "ready")
        #expect(watch.current() == "ready")
        // What the OS leaves behind is not part of the pack, by the same rule
        // the runtime opens it with.
        for sidecar in [".DS_Store", "._manifest.json", "placeholder.icloud"] {
            try Data().write(to: pack.appendingPathComponent(sidecar))
            #expect(watch.current() == "ready", "\(sidecar)")
        }
    }

    /// The snapshot from before the tower opened the pack is what counts: a
    /// pack exchanged or removed around the open never becomes the baseline.
    @Test func aPackExchangedDuringTheOpenIsNotAccepted() throws {
        let pack = try Self.makePack()
        defer { try? FileManager.default.removeItem(at: pack) }
        let before = VisionPackWatch.inspect(pack)
        #expect(VisionPackWatch(capability: "ready", packURL: pack, baseline: before).lastKnown
                == "ready")
        try FileManager.default.removeItem(at: pack)
        #expect(VisionPackWatch(capability: "ready", packURL: pack, baseline: before).lastKnown
                == "missing")
        try FileManager.default.createDirectory(at: pack, withIntermediateDirectories: true)
        #expect(VisionPackWatch(capability: "ready", packURL: pack, baseline: before).lastKnown
                == "invalid")
        #expect(VisionPackWatch(capability: "ready", packURL: pack, baseline: .missing).lastKnown
                == "missing")
    }

    /// The very same folder moved away and back passes every comparison, so
    /// only the remembered state can keep image support off.
    @Test func aPackPutBackStaysOff() throws {
        let pack = try Self.makePack()
        let aside = pack.appendingPathExtension("aside")
        defer { try? FileManager.default.removeItem(at: pack) }
        let watch = VisionPackWatch(capability: "ready", packURL: pack)
        let before = VisionPackWatch.inspect(pack)
        try FileManager.default.moveItem(at: pack, to: aside)
        #expect(watch.current() == "missing")
        try FileManager.default.moveItem(at: aside, to: pack)
        #expect(VisionPackWatch.inspect(pack) == before)
        #expect(watch.current() == "missing")
    }

    /// A folder that cannot be read right now refuses this check and is
    /// looked at again on the next one.
    @Test func anUnreadableFolderIsNotRemembered() throws {
        let pack = try Self.makePack()
        defer { try? FileManager.default.removeItem(at: pack) }
        let watch = VisionPackWatch(capability: "ready", packURL: pack)
        try FileManager.default.setAttributes([.posixPermissions: 0], ofItemAtPath: pack.path)
        let blocked = watch.current()
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: pack.path)
        #expect(blocked == "invalid")
        #expect(watch.current() == "ready")
    }

    /// A process out of file descriptors cannot look, which is not a change to
    /// the pack: the request fails as the server's fault, and the next one
    /// looks again.
    @Test(arguments: [ENOMEM, EMFILE, ENFILE])
    func runningOutOfResourcesIsNotThePacksFault(code: Int32) throws {
        let pack = try Self.makePack()
        defer { try? FileManager.default.removeItem(at: pack) }
        let exhausted = Mutex(false)
        let watch = VisionPackWatch(capability: "ready", packURL: pack) { url in
            exhausted.withLock { $0 } ? .outOfResources(code) : VisionPackWatch.inspect(url)
        }
        #expect(try watch.check() == "ready")
        exhausted.withLock { $0 = true }
        #expect(throws: ModelError.posixFailed(call: "inspect(vision pack)", errno: code)) {
            try watch.check()
        }
        #expect(watch.current() == "invalid")
        exhausted.withLock { $0 = false }
        #expect(try watch.check() == "ready")
    }

    /// Only a turn that cannot be written as a continuation is worth a full
    /// render. Any other failure would come back, or be hidden, after every
    /// earlier image was encoded again.
    @Test func onlyAnUnwritableContinuationIsRenderedInFull() {
        for bridge in [MultimodalPromptRendererError.placeholderMismatch as any Error,
                       MultimodalPrefillInputError.featureShapeMismatch,
                       GFTokenizerError.invalidChatTemplate("x")] {
            #expect(ServerModelSession.leavesOnlyAFullRender(bridge), "\(bridge)")
        }
        for other in [CancellationError() as any Error,
                      VisionRuntimeError.commandFailed("gpu"),
                      ModelError.posixFailed(call: "mmap", errno: ENOMEM),
                      ModelError.residentBufferWrapFailed,
                      ServerRequestImages.requestError(
                        forEncodeFailure: VisionPackError.openFailed("gone")),
                      ServerRequestImages.requestError(
                        forUnreadable: VisionImageError.invalidMetadata("x"))] {
            #expect(!ServerModelSession.leavesOnlyAFullRender(other), "\(other)")
        }
    }

    /// The event loop reads the last state only; a change shows once a
    /// check has run.
    @Test func lastKnownDoesNotLookAtTheFiles() throws {
        let pack = try Self.makePack()
        let watch = VisionPackWatch(capability: "ready", packURL: pack)
        try FileManager.default.removeItem(at: pack)
        #expect(watch.lastKnown == "ready")
        #expect(watch.current() == "missing")
        #expect(watch.lastKnown == "missing")
    }

    @Test func aDeletedPackIsMissing() throws {
        let pack = try Self.makePack()
        let watch = VisionPackWatch(capability: "ready", packURL: pack)
        try FileManager.default.removeItem(at: pack)
        #expect(watch.current() == "missing")
    }

    /// Truncated, replaced by a same-size copy (new inode), a file removed
    /// or added: all invalid, and it stays that way once seen.
    @Test(arguments: ["truncate", "replace", "remove", "add", "add-hidden"])
    func aChangedPackIsInvalidForGood(change: String) throws {
        let pack = try Self.makePack()
        defer { try? FileManager.default.removeItem(at: pack) }
        let watch = VisionPackWatch(capability: "ready", packURL: pack)
        let weights = pack.appendingPathComponent("vision_weights.bin")
        switch change {
        case "truncate":
            let handle = try FileHandle(forWritingTo: weights)
            try handle.truncate(atOffset: 1_024)
            try handle.close()
        case "replace":
            let copy = pack.appendingPathComponent("copy.bin")
            try Data(repeating: 7, count: 4_096).write(to: copy)
            _ = try FileManager.default.replaceItemAt(weights, withItemAt: copy)
        case "remove":
            try FileManager.default.removeItem(at: pack.appendingPathComponent("manifest.json"))
        case "add-hidden":
            // The runtime refuses to open a pack with this file.
            try Data().write(to: pack.appendingPathComponent(".unexpected"))
        default:
            try Data().write(to: pack.appendingPathComponent("extra.json"))
        }
        #expect(watch.current() == "invalid")
        #expect(watch.current() == "invalid")
    }

    /// A state other than ready is final; nothing is watched.
    @Test func otherStartupStatesAreFinal() {
        for state in ["missing", "invalid", "unsupported"] {
            #expect(VisionPackWatch(capability: state, packURL: nil).current() == state)
        }
        #expect(VisionPackWatch(capability: "ready", packURL: nil).current() == "missing")
    }

    /// A pack that fails to open mid-run is image support unavailable, not
    /// an internal server error.
    @Test(arguments: [VisionPackError.packNotFound("/nowhere"),
                      .openFailed("resident mapping exceeds the weights file")])
    func aPackFailureMapsToVisionUnavailable(failure: VisionPackError) {
        let mapped = ServerRequestImages.requestError(forEncodeFailure: failure)
        guard case ServerRequestError.invalid(_, _, let code) = mapped else {
            Issue.record("a pack failure was not a request error: \(mapped)")
            return
        }
        #expect(code == "vision_unavailable")
    }

    private actor RefusingBackend: ServerInferenceBackend {
        func generate(_ request: ValidatedChatRequest,
                      onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void)
            async throws -> ServerCompletion {
            throw CancellationError()
        }
    }

    private actor UnusablePackBackend: ServerInferenceBackend {
        func generate(_ request: ValidatedChatRequest,
                      onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void)
            async throws -> ServerCompletion {
            throw ServerRequestImages.requestError(
                forEncodeFailure: VisionPackError.openFailed("gone"))
        }
    }

    /// The image is encoded after a streamed response has begun, so there the
    /// same failure is an event under status 200, and no answer text.
    @Test(arguments: [false, true])
    func aPackFailureWhileEncodingReachesTheClient(stream: Bool) async throws {
        let pack = try Self.makePack()
        defer { try? FileManager.default.removeItem(at: pack) }
        let server = TurboFieldfareHTTPServer(
            modelID: "qwen", queueLimit: 1, backend: UnusablePackBackend(),
            chatDialect: .chatml, visionCapability: "ready",
            visionWatch: VisionPackWatch(capability: "ready", packURL: pack))
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data("""
        {"model":"qwen","stream":\(stream),"messages":[{"role":"user","content":[
          {"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}},
          {"type":"text","text":"describe"}]}]}
        """.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        let text = String(decoding: data, as: UTF8.self)
        #expect((response as? HTTPURLResponse)?.statusCode == (stream ? 200 : 400))
        #expect(text.contains("vision_unavailable"))
        #expect(text.hasSuffix("data: [DONE]\n\n") == stream)
        #expect(!text.contains(#""content""#))
        try await server.shutdown()
    }

    /// The model has to go when the server stops, also while a check of the pack
    /// hangs on a stalled volume.
    @Test(.timeLimit(.minutes(1)), arguments: ["/health", "/v1/models"])
    func aHangingCheckDoesNotKeepTheBackend(path: String) async throws {
        let pack = try Self.makePack()
        defer { try? FileManager.default.removeItem(at: pack) }
        let baseline = VisionPackWatch.inspect(pack)
        let looks = Mutex(0)
        let release = DispatchSemaphore(value: 0)
        defer { release.signal() }
        let watch = VisionPackWatch(capability: "ready", packURL: pack) { _ in
            // The first look sets the baseline, the second is the request's.
            let look = looks.withLock { $0 += 1; return $0 }
            if look > 1 { release.wait() }
            return baseline
        }
        weak var backend: RefusingBackend?
        do {
            let held = RefusingBackend()
            backend = held
            let server = TurboFieldfareHTTPServer(
                modelID: "qwen", queueLimit: 1, backend: held,
                chatDialect: .chatml, visionCapability: "ready", visionWatch: watch)
            let channel = try await server.start(port: 0)
            let port = try #require(channel.localAddress?.port)
            let request = Task {
                try? await URLSession.shared.data(
                    from: URL(string: "http://127.0.0.1:\(port)\(path)")!)
            }
            for _ in 0..<500 where looks.withLock({ $0 }) < 2 {
                try await Task.sleep(for: .milliseconds(10))
            }
            #expect(looks.withLock { $0 } == 2, "the check never began")
            try await server.shutdown()
            _ = await request.value
        }
        for _ in 0..<200 where backend != nil { try await Task.sleep(for: .milliseconds(10)) }
        #expect(backend == nil, "the hanging check still holds the backend")
    }

    @Test func healthModelsAndAdmissionFollowThePack() async throws {
        let pack = try Self.makePack()
        defer { try? FileManager.default.removeItem(at: pack) }
        let server = TurboFieldfareHTTPServer(
            modelID: "qwen", queueLimit: 1, backend: RefusingBackend(),
            chatDialect: .chatml, visionCapability: "ready",
            visionWatch: VisionPackWatch(capability: "ready", packURL: pack))
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        func get(_ path: String) async throws -> String {
            String(decoding: try await URLSession.shared.data(
                from: URL(string: "http://127.0.0.1:\(port)\(path)")!).0, as: UTF8.self)
        }
        #expect(try await get("/health").contains(#""vision":"ready""#))
        #expect(try await get("/v1/models").contains(#""image""#))

        try FileManager.default.removeItem(at: pack)
        #expect(try await get("/health").contains(#""vision":"missing""#))
        #expect(!(try await get("/v1/models").contains(#""image""#)))

        let png = Data(repeating: 0x5a, count: 64).base64EncodedString()
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data("""
        {"model":"qwen","messages":[{"role":"user","content":[
          {"type":"image_url","image_url":{"url":"data:image/png;base64,\(png)"}},
          {"type":"text","text":"describe"}]}]}
        """.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 400)
        #expect(String(decoding: data, as: UTF8.self).contains("vision_unavailable"))
        try await server.shutdown()
    }
}
