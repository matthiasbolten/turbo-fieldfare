import Darwin
import Foundation
import Synchronization
import Testing
@testable import TurboFieldfareAppCore

/// Opt-in run of the real decode service on the installed Gemma model: chat and
/// HTTP requests on one model. It starts one model process, so nothing else may
/// use the model. Build the release service first, then run with
/// `TURBO_FIELDFARE_LOCAL_SERVER_SMOKE=1`.
enum LocalServerSmoke {
    static let model = URL(fileURLWithPath: "scratch/gemma4.gturbo", isDirectory: true)
    static let service = URL(fileURLWithPath: ".build/release/TurboFieldfareDecodeService")
    /// The service with the server on a runner of its own, or on the chat's as
    /// on a Mac with little memory. launchd passes no environment on.
    static func service(ownRunner: Bool, in directory: URL) throws -> URL {
        let script = directory.appendingPathComponent("decode-service.sh")
        try """
            #!/bin/sh
            export TURBO_FIELDFARE_SERVER_RUNNER=\(ownRunner ? "own" : "shared")
            exec '\(service.standardizedFileURL.path)' "$@"
            """.write(to: script, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755], ofItemAtPath: script.path)
        return script
    }
    static var enabled: Bool {
        ProcessInfo.processInfo.environment["TURBO_FIELDFARE_LOCAL_SERVER_SMOKE"] == "1"
            && FileManager.default.fileExists(atPath: model.path + "/manifest.json")
            && FileManager.default.isExecutableFile(atPath: service.path)
    }
}

@Suite(.serialized, .enabled(if: LocalServerSmoke.enabled))
struct LocalServerRealModelTests {
    private static let port = 18_437
    private static let options = AppRuntimeOptions()

    private struct Turn { var text = ""; var end: AppDiagnostics?; var wasCancelled = false }

    /// Name `onPrefill` and `onFirstToken` at the call: a trailing closure would
    /// be the first of them.
    private func chat(_ client: DecodeServiceInferenceClient, _ prompt: String,
                      epoch: UUID? = nil, turn: Int? = nil, maxNew: Int = 32,
                      images: [StagedImage] = [], model: URL = LocalServerSmoke.model,
                      effort: String? = nil, options: AppRuntimeOptions = Self.options,
                      temperature: Float = 0,
                      onPrefill: @Sendable () -> Void = {},
                      onFirstToken: @Sendable () -> Void = {}) async throws -> Turn {
        var result = Turn()
        // Without an epoch: a new chat, as the app's New Chat opens one, also
        // while a request holds the model.
        let turn = epoch == nil ? 0 : turn
        let epoch = epoch ?? UUID()
        if turn == 0 { try await client.resetConversation(epoch: epoch) }
        for try await event in client.generate(AppGenerationRequest(
            modelDirectory: model.standardizedFileURL, prompt: prompt, imageAttachments: images,
            maxNewTokens: maxNew, maxContextTokens: 4_096, temperature: temperature,
            runtimeOptions: options, continuesConversation: true,
            conversationEpoch: epoch, turnIndex: turn, reasoningEffort: effort)) {
            switch event {
            case .token(let token):
                if result.text.isEmpty { onFirstToken() }
                result.text += token.textDelta
            case .finished(let end): result.end = end
            case .cancelled(let end): result.end = end; result.wasCancelled = true
            case .failed(let error, _): throw error
            case .prefillProgress(let done, _): if done > 0 { onPrefill() }
            case .memorySample: break
            }
        }
        // Token events are thinned out; the whole answer is in the mailbox.
        result.text = client.generationTranscriptMailbox.completeText
        return result
    }

    private func get(_ path: String) async throws -> (Int, String) {
        let (data, response) = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(Self.port)\(path)")!)
        return ((response as? HTTPURLResponse)?.statusCode ?? 0, String(decoding: data, as: UTF8.self))
    }

    /// The answer in a response. The order of the fields around it changes.
    private func content(_ body: String) throws -> String {
        let json = try JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any]
        let choice = (json?["choices"] as? [[String: Any]])?.first
        let message = try #require(choice?["message"] as? [String: Any])
        // Inkling may still be thinking when its tokens are used up.
        let text = (message["reasoning_content"] as? String ?? "")
            + (message["content"] as? String ?? "")
        #expect(!text.isEmpty)
        return text
    }

    private func ask(_ prompt: String, maxNew: Int, imageAt url: URL? = nil,
                     modelID: String = "gemma-4-26b-a4b-it", effort: String? = nil) async throws -> (Int, String) {
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(Self.port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.timeoutInterval = 300
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        var content: Any = prompt
        if let url {
            let data = "data:image/png;base64," + (try Data(contentsOf: url)).base64EncodedString()
            content = [["type": "image_url", "image_url": ["url": data]],
                       ["type": "text", "text": prompt]]
        }
        var fields: [String: Any] = [
            "model": modelID, "temperature": 0, "max_completion_tokens": maxNew,
            "messages": [["role": "user", "content": content]],
        ]
        if let effort { fields["reasoning_effort"] = effort }
        request.httpBody = try JSONSerialization.data(withJSONObject: fields)
        let (data, response) = try await URLSession.shared.data(for: request)
        return ((response as? HTTPURLResponse)?.statusCode ?? 0, String(decoding: data, as: UTF8.self))
    }

    @Test(.timeLimit(.minutes(10))) func chatAndHTTPShareOneRunner() async throws {
        let data = FileManager.default.temporaryDirectory
            .appendingPathComponent("local-server-smoke-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: data) }
        let client = DecodeServiceInferenceClient(
            serviceURL: try LocalServerSmoke.service(ownRunner: false, in: data),
            appDataDirectory: data)
        defer { client.shutdownForTermination() }
        let activity = Mutex(AppServerActivity())
        client.observeServer { note in
            if case .activity(let value) = note { activity.withLock { $0 = value } }
        }
        func waitFor(_ what: String, _ condition: (AppServerActivity) -> Bool) async throws {
            for _ in 0..<6_000 {
                if condition(activity.withLock { $0 }) { return }
                try await Task.sleep(for: .milliseconds(10))
            }
            throw AppInferenceError.unknown("never \(what): \(activity.withLock { $0 })")
        }
        func load() async throws {
            try await client.ensureLoaded(
                modelDirectory: LocalServerSmoke.model.standardizedFileURL,
                maxContextTokens: 4_096, options: Self.options,
                forceLogitsHead: true, onState: { _ in })
        }
        try await load()
        let endpoint = try await client.startServer(port: Self.port, queueLimit: 1, prefillEnabled: true)
        #expect(endpoint.modelID == "gemma-4-26b-a4b-it")
        #expect(try await get("/health").0 == 200)
        #expect(try await get("/v1/models").1.contains(endpoint.modelID))

        // The chat survives requests in between, by replaying its record.
        let first = "My cat is called Zanzibar. Reply with just: OK"
        let second = "What is my cat called? Reply with just the name."
        var answers: [[Int32]?] = []
        for disturbed in [false, true] {
            let epoch = UUID()
            _ = try await chat(client, first, epoch: epoch, turn: 0)
            if disturbed {
                let (status, body) = try await ask("What is 2+3? Reply with just the number.", maxNew: 8)
                #expect(status == 200)
                #expect(body.contains("5"))
            }
            let reply = try await chat(client, second, epoch: epoch, turn: 1)
            print("disturbed \(disturbed): \(reply.text) cached \(reply.end?.cachedPromptTokens ?? -1)")
            #expect(reply.text.contains("Zanzibar"))
            #expect((reply.end?.cachedPromptTokens == 0) == disturbed)
            answers.append(reply.end?.generatedTokenIDs)
            let third = try await chat(client, "Spell it backwards.", epoch: epoch, turn: 2)
            #expect((third.end?.cachedPromptTokens ?? 0) > 0, "one replay is enough")
        }
        #expect(answers[0] == answers[1])

        // Order: one request runs, one waits, the next is refused, the chat
        // gets in and runs before the one that waits.
        let order = Mutex<[String]>([])
        @Sendable func done(_ name: String) { order.withLock { $0.append(name) } }
        async let running = { let r = try await ask("Count from 1 to 100.", maxNew: 150); done("http 1"); return r }()
        try await waitFor("generating") { $0.isGenerating }
        async let waiting = { let r = try await ask("Say hello.", maxNew: 8); done("http 2"); return r }()
        try await waitFor("queued") { $0.queued == 1 }
        let (refused, reason) = try await ask("No room.", maxNew: 8)
        #expect(refused == 429)
        #expect(reason.contains("queue_full"))
        #expect(try await get("/health").0 == 200)
        let between = try await chat(client, "Reply with just: chat", maxNew: 8)
        done("chat")
        #expect(between.text.lowercased().contains("chat"))
        #expect(try await running.0 == 200)
        #expect(try await waiting.0 == 200)
        #expect(order.withLock { $0 } == ["http 1", "chat", "http 2"])

        // A saved chat is restored and then sent to. A request that waits runs
        // after both, so the restored KV is still there for the turn.
        let saved = UUID()
        let kept = try await chat(client, first, epoch: saved, turn: 0)
        let record = try #require(kept.end)
        order.withLock { $0 = [] }
        async let before = { let r = try await ask("Count from 1 to 100.", maxNew: 100); done("http 1"); return r }()
        try await waitFor("generating") { $0.isGenerating }
        async let behind = { let r = try await ask("Say hello.", maxNew: 8); done("http 2"); return r }()
        try await waitFor("queued") { $0.queued == 1 }
        let restored = UUID()
        _ = try await client.restoreConversation(
            AppConversationLineage(
                tokenIDs: (record.promptTokenIDs ?? []) + (record.generatedTokenIDs ?? []),
                boundaryTokenIDs: record.boundaryTokenIDs ?? [],
                boundaryNeedsReplay: record.boundaryNeedsReplay ?? false, committedTurns: 1),
            epoch: restored, options: Self.options, maxContextTokens: 4_096,
            onPrefillProgress: { _, _ in })
        // As long as the app may take between the two.
        try await Task.sleep(for: .milliseconds(300))
        #expect(activity.withLock { $0 } == AppServerActivity(isGenerating: false, queued: 1))
        let resumed = try await chat(client, second, epoch: restored, turn: 1)
        done("chat")
        #expect(resumed.text.contains("Zanzibar"))
        #expect((resumed.end?.cachedPromptTokens ?? 0) > 0, "the chat was replayed twice")
        #expect(try await before.0 == 200)
        #expect(try await behind.0 == 200)
        #expect(order.withLock { $0 } == ["http 1", "chat", "http 2"])
        #expect((client.currentInferenceMemoryBytes ?? 0) > 0)

        // A restore that waits can be withdrawn. The request goes on, and the
        // chat that was open is still the one the service takes turns for.
        async let ahead = ask("Count from 1 to 100.", maxNew: 100)
        try await waitFor("generating") { $0.isGenerating }
        let withdrawnRestore = Task { try await client.restoreConversation(
            AppConversationLineage(
                tokenIDs: (record.promptTokenIDs ?? []) + (record.generatedTokenIDs ?? []),
                boundaryTokenIDs: record.boundaryTokenIDs ?? [],
                boundaryNeedsReplay: record.boundaryNeedsReplay ?? false, committedTurns: 1),
            epoch: UUID(), options: Self.options, maxContextTokens: 4_096,
            onPrefillProgress: { _, _ in }) }
        try await Task.sleep(for: .milliseconds(300))
        client.cancel()
        await #expect(throws: AppInferenceError.cancelled) { _ = try await withdrawnRestore.value }
        #expect(activity.withLock { $0.isGenerating }, "the request was stopped with the restore")
        let (aheadStatus, aheadBody) = try await ahead
        #expect(aheadStatus == 200)
        #expect(aheadBody.contains(#""completion_tokens":100"#))
        #expect(try await chat(client, second, epoch: restored, turn: 2).text.contains("Zanzibar"))

        // New Chat ends the old one at once, also while a request runs, which
        // must not notice. The old chat takes no more turns.
        async let during = ask("Count from 1 to 100.", maxNew: 100)
        try await waitFor("generating") { $0.isGenerating }
        client.endConversation()
        await #expect(throws: AppInferenceError.self) {
            _ = try await chat(client, second, epoch: restored, turn: 3)
        }
        let (duringStatus, duringBody) = try await during
        #expect(duringStatus == 200)
        #expect(duringBody.contains("20, 21, 22"))
        #expect(duringBody.contains(#""completion_tokens":100"#))
        let fresh = UUID()
        _ = try await chat(client, first, epoch: fresh, turn: 0)
        #expect(try await chat(client, second, epoch: fresh, turn: 1).text.contains("Zanzibar"))

        // Stopping a chat that waits ends the wait, not the request.
        async let undisturbed = ask("Count from 1 to 100.", maxNew: 150)
        try await waitFor("generating") { $0.isGenerating }
        async let withdrawn = chat(client, "Never answered.", maxNew: 8)
        try await Task.sleep(for: .milliseconds(300))
        client.cancel()
        #expect(try await withdrawn.wasCancelled)
        #expect(activity.withLock { $0.isGenerating }, "the request was stopped with the chat")
        let (status, body) = try await undisturbed
        #expect(status == 200)
        #expect(body.contains(#""completion_tokens":150"#))

        // Stopping a chat that runs lets the waiting request go next.
        let (started, startedContinuation) = AsyncStream.makeStream(of: Void.self)
        async let stopped = chat(client, "Count from 1 to 500.", maxNew: 800,
            onFirstToken: { startedContinuation.finish() })
        for await _ in started {}
        async let after = ask("Say hello.", maxNew: 8)
        try await waitFor("queued behind the chat") { $0.queued == 1 && !$0.isGenerating }
        client.cancel()
        let stoppedTurn = try await stopped
        #expect(stoppedTurn.wasCancelled || stoppedTurn.end?.stopReason == .cancelled)
        #expect((stoppedTurn.end?.generatedTokens ?? 800) < 800)
        #expect(try await after.0 == 200)

        // A client that hangs up ends its own request only.
        let abandoned = Task { try await ask("Count from 1 to 500.", maxNew: 800) }
        try await waitFor("generating") { $0.isGenerating }
        abandoned.cancel()
        #expect(try await chat(client, "Reply with just: chat", maxNew: 8).end != nil)

        // A port someone else has, then the old one again.
        let blocker = socket(AF_INET, SOCK_STREAM, 0)
        defer { close(blocker) }
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        address.sin_port = 0
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        let taken = withUnsafeMutablePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { pointer in
                bind(blocker, pointer, length) == 0 && listen(blocker, 1) == 0
                    && getsockname(blocker, pointer, &length) == 0
            }
        }
        #expect(taken)
        do {
            _ = try await client.startServer(
                port: Int(UInt16(bigEndian: address.sin_port)), queueLimit: 1,
                prefillEnabled: true)
            Issue.record("started on a port in use")
        } catch let error as AppInferenceError {
            #expect(error.diagnosticMessage.contains("already in use"))
        }
        await #expect(throws: URLError.self) { _ = try await get("/health") }
        _ = try await client.startServer(port: Self.port, queueLimit: 1, prefillEnabled: true)
        #expect(try await get("/health").0 == 200)

        // Off, a reload during a request, and an unload each free the port.
        try await client.stopServer()
        await #expect(throws: URLError.self) { _ = try await get("/health") }
        _ = try await client.startServer(port: Self.port, queueLimit: 1, prefillEnabled: true)
        let interrupted = Task { try await ask("Count from 1 to 500.", maxNew: 800) }
        try await waitFor("generating") { $0.isGenerating }
        try await load()
        #expect((try? await interrupted.value)?.0 != 200)
        await #expect(throws: URLError.self) { _ = try await get("/health") }
        _ = try await client.startServer(port: Self.port, queueLimit: 1, prefillEnabled: true)
        #expect(try await ask("Say hello.", maxNew: 8).0 == 200)
        await client.unload()
        await #expect(throws: URLError.self) { _ = try await get("/health") }
    }

    /// With a runner of its own the server generates while the chat does.
    @Test(.timeLimit(.minutes(5))) func chatAndHTTPGenerateTogether() async throws {
        let data = FileManager.default.temporaryDirectory
            .appendingPathComponent("local-server-smoke-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: data) }
        let client = DecodeServiceInferenceClient(
            serviceURL: try LocalServerSmoke.service(ownRunner: true, in: data),
            appDataDirectory: data)
        defer { client.shutdownForTermination() }
        let seen = Mutex<[AppServerActivity]>([])
        client.observeServer { note in
            if case .activity(let value) = note { seen.withLock { $0.append(value) } }
        }
        func waitFor(_ what: String, _ condition: (AppServerActivity) -> Bool) async throws {
            for _ in 0..<6_000 {
                if let last = seen.withLock({ $0.last }), condition(last) { return }
                try await Task.sleep(for: .milliseconds(10))
            }
            throw AppInferenceError.unknown("never \(what)")
        }
        try await client.ensureLoaded(
            modelDirectory: LocalServerSmoke.model.standardizedFileURL,
            maxContextTokens: 4_096, options: Self.options, forceLogitsHead: true,
            onState: { _ in })

        // Switched on in the middle of an answer, which goes on undisturbed.
        let count = "Count from 1 to 100."
        let alone = try await chat(client, count, maxNew: 150)
        let (started, startedContinuation) = AsyncStream.makeStream(of: Void.self)
        async let during = chat(client, count, maxNew: 150, onFirstToken: { startedContinuation.finish() })
        for await _ in started {}
        _ = try await client.startServer(port: Self.port, queueLimit: 1, prefillEnabled: true)
        #expect(try await get("/health").0 == 200)
        #expect(try await during.end?.generatedTokenIDs == alone.end?.generatedTokenIDs)

        // A chat of two turns within one request, which goes on undisturbed.
        let request = try await ask(count, maxNew: 300)
        #expect(request.0 == 200)
        async let running = ask(count, maxNew: 300)
        try await waitFor("generating") { $0.isGenerating }
        let epoch = UUID()
        _ = try await chat(client, "My cat is called Zanzibar. Reply with just: OK",
                           epoch: epoch, turn: 0)
        let reply = try await chat(client, "What is my cat called? Reply with just the name.",
                                   epoch: epoch, turn: 1)
        #expect(reply.text.contains("Zanzibar"))
        #expect((reply.end?.cachedPromptTokens ?? 0) > 0)
        #expect(seen.withLock { $0.last?.isGenerating } == true, "the request was over already")

        // The queue is the requests' own, and a stop ends the chat alone.
        async let waiting = ask("Say hello.", maxNew: 8)
        try await waitFor("queued") { $0.queued == 1 }
        #expect(try await ask("No room.", maxNew: 8).0 == 429)
        let (writing, writingContinuation) = AsyncStream.makeStream(of: Void.self)
        async let stopped = chat(client, "Count from 1 to 500.", maxNew: 800,
            onFirstToken: { writingContinuation.finish() })
        for await _ in writing {}
        client.cancel()
        #expect((try await stopped.end?.generatedTokens ?? 800) < 800)
        // New Chat resets the chat's runner while the request uses the other.
        try await client.resetConversation(epoch: UUID())
        let (status, body) = try await running
        #expect(status == 200)
        #expect(try content(body) == content(request.1))
        #expect(try await waiting.0 == 200)
        // On a slow Mac a handover may take long enough to be reported.
        #expect(seen.withLock { $0.last?.blocksChat } == false)

        // Off during both: the request ends, the chat does not.
        let (again, againContinuation) = AsyncStream.makeStream(of: Void.self)
        let cut = Task { try await ask("Count from 1 to 500.", maxNew: 800) }
        try await waitFor("generating") { $0.isGenerating }
        async let kept = chat(client, count, maxNew: 150, onFirstToken: { againContinuation.finish() })
        for await _ in again {}
        try await client.stopServer()
        #expect((try? await cut.value)?.0 != 200)
        #expect(try await kept.end?.generatedTokenIDs == alone.end?.generatedTokenIDs)
        await client.unload()
    }

    enum Family: String, CaseIterable {
        case gemma4, qwen36, qwen4, inkling2
        var model: URL { URL(fileURLWithPath: "scratch/\(rawValue).gturbo", isDirectory: true) }
        /// `TURBO_FIELDFARE_LOCAL_SERVER_FAMILY=qwen4` runs one family alone.
        var isSelected: Bool {
            let only = ProcessInfo.processInfo.environment["TURBO_FIELDFARE_LOCAL_SERVER_FAMILY"]
            return isInstalled && (only == nil || only == rawValue)
        }
        var isInstalled: Bool {
            [model.path, "scratch/\(rawValue).vision.gturbo"].allSatisfy {
                FileManager.default.fileExists(atPath: $0 + "/manifest.json")
            }
        }
        var modelID: String {
            switch self {
            case .gemma4: "gemma-4-26b-a4b-it"
            case .qwen36: "qwen3.6-35b-a3b"
            case .qwen4: "qwen4-35b-a3b"
            case .inkling2: "inkling-2-mini"
            }
        }
        /// Without thinking, and with. The record of a turn with thinking has
        /// to be replayed as the model wrote it.
        var efforts: [String?] {
            switch self {
            case .gemma4, .qwen36: [nil]
            case .qwen4: ["off", "low"]
            case .inkling2: ["none", "low"]
            }
        }
    }

    /// What the families do differently, one model after the other: replaying
    /// a chat after a request, a restore, an image, and a stop.
    @Test(.timeLimit(.minutes(10)), arguments: Family.allCases.filter(\.isSelected),
          [true, false])
    func everyInstalledModelSharesItselfWithTheServer(family: Family, ownRunner: Bool) async throws {
        let data = FileManager.default.temporaryDirectory
            .appendingPathComponent("local-server-smoke-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: data) }
        let client = DecodeServiceInferenceClient(
            serviceURL: try LocalServerSmoke.service(ownRunner: ownRunner, in: data),
            appDataDirectory: data)
        defer { client.shutdownForTermination() }
        try await client.ensureLoaded(
            modelDirectory: family.model.standardizedFileURL, maxContextTokens: 4_096,
            options: Self.options, forceLogitsHead: true, onState: { _ in })
        let endpoint = try await client.startServer(port: Self.port, queueLimit: 1, prefillEnabled: true)
        #expect(endpoint.modelID == family.modelID)
        #expect(try await get("/v1/models").1.contains(family.modelID))
        func show(_ what: String, _ text: String) {
            print("[\(family)] \(what): \(text.replacingOccurrences(of: "\n", with: "⏎"))")
        }
        let plain = family.efforts[0]
        func request(_ prompt: String, maxNew: Int = 60, imageAt url: URL? = nil) async throws -> String {
            let (status, body) = try await ask(prompt, maxNew: maxNew, imageAt: url,
                                               modelID: family.modelID, effort: plain)
            #expect(status == 200, "\(body)")
            show("http", body)
            return body
        }

        for effort in family.efforts {
            var record: AppDiagnostics?
            for disturbed in [false, true] {
                let epoch = UUID()
                let opening = try await chat(
                    client, "My cat is called Zanzibar. Reply with just: OK", epoch: epoch,
                    turn: 0, maxNew: 400, model: family.model, effort: effort)
                record = opening.end
                if disturbed {
                    #expect(try await request("What is 2+3? Reply with just the number.").contains("5"))
                }
                let reply = try await chat(
                    client, "What is my cat called? Reply with just the name.", epoch: epoch,
                    turn: 1, maxNew: 400, model: family.model, effort: effort)
                show("effort \(effort ?? "-") disturbed \(disturbed) cached \(reply.end?.cachedPromptTokens ?? -1)", reply.text)
                #expect(reply.text.contains("Zanzibar"))
                #expect((reply.end?.cachedPromptTokens == 0) == (disturbed && !ownRunner))
            }
            // The same chat from its record, as from the sidebar.
            let end = try #require(record)
            _ = try await request("Say hello.")
            let restored = UUID()
            _ = try await client.restoreConversation(
                AppConversationLineage(
                    tokenIDs: (end.promptTokenIDs ?? []) + (end.generatedTokenIDs ?? []),
                    boundaryTokenIDs: end.boundaryTokenIDs ?? [],
                    boundaryNeedsReplay: end.boundaryNeedsReplay ?? false, committedTurns: 1),
                epoch: restored, options: Self.options, maxContextTokens: 4_096,
                onPrefillProgress: { _, _ in })
            let resumed = try await chat(
                client, "What is my cat called? Reply with just the name.", epoch: restored,
                turn: 1, maxNew: 400, model: family.model, effort: effort)
            show("effort \(effort ?? "-") restored", resumed.text)
            #expect(resumed.text.contains("Zanzibar"))
            #expect((resumed.end?.cachedPromptTokens ?? 0) > 0)
        }

        // An image in the chat, a request with another in between. The answer
        // to the second question is only in the picture.
        let store = AppImageAttachmentStore()
        let image = try store.stage(
            URL(fileURLWithPath: "docs/assets/turbofieldfare-logo-rounded.png"))
        defer { try? FileManager.default.removeItem(at: image.fileURL) }
        let other = URL(fileURLWithPath:
            "Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/images/nasa-pia21216.jpg")
        for disturbed in [false, true] {
            let epoch = UUID()
            let opening = try await chat(
                client, "Is there an animal in this picture? Reply with just yes or no.",
                epoch: epoch, turn: 0, maxNew: 400, images: [image], model: family.model,
                effort: plain)
            show("image opening", opening.text)
            #expect(!opening.text.lowercased().contains("bird"))
            if disturbed { _ = try await request("Describe this image in one sentence.", imageAt: other) }
            let reply = try await chat(
                client, "Which kind of animal is it? Reply with just one word.", epoch: epoch,
                turn: 1, maxNew: 400, model: family.model, effort: plain)
            #expect((reply.end?.cachedPromptTokens == 0) == (disturbed && !ownRunner))
            show("image disturbed \(disturbed)", reply.text)
            #expect(["bird", "robin", "fieldfare"].contains { reply.text.lowercased().contains($0) },
                    "the chat's image is gone")
        }

        if ownRunner {
            // Both at once give the answers each gives alone: a request with a
            // long prompt, then one with an image, while the chat has its own
            // image and its own answer to write.
            let filler = String(repeating: "The crew logged wind, tide and cargo. ", count: 60)
            func essay() async throws -> Turn {
                try await chat(client, "Describe this picture in detail.", maxNew: 120,
                               images: [image], model: family.model, effort: plain)
            }
            func content(_ prompt: String, _ url: URL?) async throws -> String {
                let body = try await request(prompt, maxNew: 60, imageAt: url)
                return try self.content(body)
            }
            let chatAlone = try await essay()
            for (prompt, url) in [(filler + "Write a poem about it.", nil),
                                  ("Describe this image in detail.", Optional(other))] {
                let alone = try await content(prompt, url)
                // Its prompt must not be answered from the prefix cache.
                _ = try await request("Say hello.", maxNew: 4)
                async let together = content(prompt, url)
                let chatTogether = try await essay()
                #expect(chatTogether.end?.generatedTokenIDs == chatAlone.end?.generatedTokenIDs)
                #expect(try await together == alone)
            }
        }

        // Stopping a chat leaves the server working.
        let (started, startedContinuation) = AsyncStream.makeStream(of: Void.self)
        async let stopped = chat(client, "Count from 1 to 500.", maxNew: 800, model: family.model,
                                 effort: plain, onFirstToken: { startedContinuation.finish() })
        for await _ in started {}
        client.cancel()
        #expect((try await stopped.end?.generatedTokens ?? 800) < 800)
        #expect(try await request("What is 2+3? Reply with just the number.").contains("5"))
        await client.unload()
        await #expect(throws: URLError.self) { _ = try await get("/health") }
    }

    /// The setting counts for each request, whatever the model was loaded with.
    @Test(.timeLimit(.minutes(5))) func prefillCanBeChangedWhileTheServerRuns() async throws {
        let data = FileManager.default.temporaryDirectory
            .appendingPathComponent("local-server-smoke-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: data) }
        let client = DecodeServiceInferenceClient(
            serviceURL: LocalServerSmoke.service.standardizedFileURL, appDataDirectory: data)
        defer { client.shutdownForTermination() }
        try await client.ensureLoaded(
            modelDirectory: LocalServerSmoke.model.standardizedFileURL, maxContextTokens: 4_096,
            options: AppRuntimeOptions(prefillEnabled: false),
            forceLogitsHead: true, onState: { _ in })
        _ = try await client.startServer(port: Self.port, queueLimit: 1, prefillEnabled: true)
        func seconds(_ topic: String) async throws -> Double {
            let filler = String(repeating: "The \(topic) stood at the end of the long road. ",
                                count: 50)
            let start = ContinuousClock.now
            #expect(try await ask(filler + "Reply with just: OK", maxNew: 2).0 == 200)
            let took = ContinuousClock.now - start
            return Double(took.components.seconds) + Double(took.components.attoseconds) / 1e18
        }
        _ = try await seconds("warm-up")
        let on = try await seconds("house")
        client.setServerPrefill(false)
        let off = try await seconds("tree")
        client.setServerPrefill(true)
        let onAgain = try await seconds("church")
        print("prefill on \(on) s, off \(off) s, on \(onAgain) s")
        #expect(off > 1.5 * max(on, onAgain))
    }

    /// The chat takes the setting per message too, whatever the model was
    /// loaded with, and keeps its context when it changes.
    @Test(.timeLimit(.minutes(5)), arguments: [true, false])
    func prefillCanBeChangedDuringAChat(loadedWithPrefill: Bool) async throws {
        let data = FileManager.default.temporaryDirectory
            .appendingPathComponent("local-server-smoke-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: data) }
        let client = DecodeServiceInferenceClient(
            serviceURL: LocalServerSmoke.service.standardizedFileURL, appDataDirectory: data)
        defer { client.shutdownForTermination() }
        try await client.ensureLoaded(
            modelDirectory: LocalServerSmoke.model.standardizedFileURL, maxContextTokens: 4_096,
            options: AppRuntimeOptions(prefillEnabled: loadedWithPrefill),
            forceLogitsHead: true, onState: { _ in })
        for temperature: Float in [0, 0.2] {
            let epoch = UUID()
            for (turn, prefill) in [loadedWithPrefill, !loadedWithPrefill, loadedWithPrefill].enumerated() {
                let reply = try await chat(
                    client, turn == 0 ? "My cat is called Zanzibar. Reply with just: OK"
                        : "What is my cat called? Reply with just the name.",
                    epoch: epoch, turn: turn, options: AppRuntimeOptions(prefillEnabled: prefill),
                    temperature: temperature)
                print("loaded \(loadedWithPrefill), prefill \(prefill), t \(temperature): \(reply.text)")
                if turn > 0 {
                    #expect(reply.text.contains("Zanzibar"))
                    #expect((reply.end?.cachedPromptTokens ?? 0) > 0)
                }
            }
        }
    }

    /// Images need 16 slots. With 8 the server says so before it reads one.
    @Test(.enabled(if: FileManager.default.fileExists(
            atPath: "scratch/gemma4.vision.gturbo/manifest.json")),
          .timeLimit(.minutes(5)))
    func withEightSlotsImagesAreRefusedAndTextIsServed() async throws {
        let data = FileManager.default.temporaryDirectory
            .appendingPathComponent("local-server-smoke-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: data) }
        let client = DecodeServiceInferenceClient(
            serviceURL: LocalServerSmoke.service.standardizedFileURL, appDataDirectory: data)
        defer { client.shutdownForTermination() }
        try await client.ensureLoaded(
            modelDirectory: LocalServerSmoke.model.standardizedFileURL, maxContextTokens: 4_096,
            options: AppRuntimeOptions(expertCacheSlots: 8, prefillEnabled: false),
            forceLogitsHead: true, onState: { _ in })
        _ = try await client.startServer(port: Self.port, queueLimit: 1, prefillEnabled: true)
        #expect(try await get("/health").1.contains("too-few-cache-slots"))
        let (status, body) = try await ask(
            "What is this?", maxNew: 8,
            imageAt: URL(fileURLWithPath: "docs/assets/turbofieldfare-logo-rounded.png"))
        #expect(status == 400)
        #expect(body.contains("16 expert-cache slots"))
        #expect(try await ask("Say hello.", maxNew: 4).0 == 200)
    }

    /// While the chat reads several images, the server can be switched on, answer
    /// and be switched off. None of it waits for the last image.
    @Test(.enabled(if: FileManager.default.fileExists(
            atPath: "scratch/gemma4.vision.gturbo/manifest.json")),
          .timeLimit(.minutes(5)))
    func betweenTwoImagesTheServerGetsTheModel() async throws {
        let data = FileManager.default.temporaryDirectory
            .appendingPathComponent("local-server-smoke-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: data) }
        let client = DecodeServiceInferenceClient(
            serviceURL: try LocalServerSmoke.service(ownRunner: true, in: data),
            appDataDirectory: data)
        defer { client.shutdownForTermination() }
        try await client.ensureLoaded(
            modelDirectory: LocalServerSmoke.model.standardizedFileURL, maxContextTokens: 4_096,
            options: Self.options, forceLogitsHead: true, onState: { _ in })
        let fixture = URL(fileURLWithPath:
            "Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/images/nasa-pia21216.jpg")
        let store = AppImageAttachmentStore()
        let images = try (0..<8).map { _ in try store.stage(fixture) }
        defer { for image in images { try? FileManager.default.removeItem(at: image.fileURL) } }
        let prompt = "Describe these images in one sentence."
        let clock = ContinuousClock()
        let sent = clock.now
        let encoded = Mutex<Duration?>(nil)
        let note: @Sendable () -> Void = {
            encoded.withLock { $0 = $0 ?? sent.duration(to: clock.now) }
        }
        let alone = try await chat(client, prompt, maxNew: 40, images: images, onPrefill: note)
        let encodeTime = try #require(encoded.withLock { $0 })

        let isEncoded = Mutex(false)
        async let during = chat(client, prompt, maxNew: 40, images: images,
                                onPrefill: { isEncoded.withLock { $0 = true } })
        try await Task.sleep(for: encodeTime / 8)
        let began = clock.now
        _ = try await client.startServer(port: Self.port, queueLimit: 1, prefillEnabled: true)
        let started = began.duration(to: clock.now)
        let withServer = try #require(client.currentInferenceMemoryBytes)
        #expect(try await ask("Say hello.", maxNew: 1).0 == 200)
        let answered = began.duration(to: clock.now)
        let cut = Task { try await ask("Count from 1 to 500.", maxNew: 800) }
        try await Task.sleep(for: .milliseconds(100))
        try await client.stopServer()
        let stopped = began.duration(to: clock.now)
        print("8 images \(encodeTime); start \(started), answer \(answered), stop \(stopped)")
        #expect(!isEncoded.withLock { $0 }, "the chat had read all its images")
        #expect((try? await cut.value)?.0 != 200)
        let reply = try await during
        #expect(reply.end?.generatedTokenIDs == alone.end?.generatedTokenIDs)

        // The figure an idle app shows does not keep the server's KV cache.
        _ = try await client.startServer(port: Self.port, queueLimit: 1, prefillEnabled: true)
        #expect(try await ask("Say hello.", maxNew: 4).0 == 200)
        let before = try #require(client.currentInferenceMemoryBytes)
        try await client.stopServer()
        try await Task.sleep(for: .seconds(3))
        let after = try #require(client.currentInferenceMemoryBytes)
        print("memory: \(withServer) with a new server, \(before) before the stop, \(after) after it")
        #expect(after + 200_000_000 < before)
        await client.unload()
    }

    /// A replay without the image's features would answer as though the image
    /// had never been sent. The request in between uses the same tower,
    /// and only takes the chat's KV if it runs on the same runner.
    @Test(.enabled(if: FileManager.default.fileExists(
            atPath: "scratch/gemma4.vision.gturbo/manifest.json")),
          .timeLimit(.minutes(5)), arguments: [true, false])
    func anImageInTheChatSurvivesARequestWithAnother(ownRunner: Bool) async throws {
        let data = FileManager.default.temporaryDirectory
            .appendingPathComponent("local-server-smoke-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: data) }
        let client = DecodeServiceInferenceClient(
            serviceURL: try LocalServerSmoke.service(ownRunner: ownRunner, in: data),
            appDataDirectory: data)
        defer { client.shutdownForTermination() }
        try await client.ensureLoaded(
            modelDirectory: LocalServerSmoke.model.standardizedFileURL, maxContextTokens: 4_096,
            options: Self.options, forceLogitsHead: true, onState: { _ in })
        _ = try await client.startServer(port: Self.port, queueLimit: 1, prefillEnabled: true)

        let fixtures = URL(fileURLWithPath: "Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/images")
        let store = AppImageAttachmentStore()
        let image = try store.stage(fixtures.appendingPathComponent("nasa-pia21216.jpg"))
        defer { try? FileManager.default.removeItem(at: image.fileURL) }
        // A picture that has nothing in common with the chat's.
        let other = URL(fileURLWithPath: "docs/assets/turbofieldfare-logo-rounded.png")
        enum Between: CaseIterable { case nothing, text, image }
        var answers: [String] = []
        for between in Between.allCases {
            let epoch = UUID()
            let first = try await chat(client, "Reply with just: OK", epoch: epoch, turn: 0,
                                       images: [image])
            #expect(first.end != nil)
            if between != .nothing {
                let (status, body) = try await ask(
                    between == .image ? "Describe this image in one sentence." : "Say hello.",
                    maxNew: 40, imageAt: between == .image ? other : nil)
                #expect(status == 200)
                print("http image: \(body)")
            }
            let reply = try await chat(client, "Describe the image in one sentence.",
                                       epoch: epoch, turn: 1, maxNew: 60)
            #expect((reply.end?.cachedPromptTokens == 0) == (between != .nothing && !ownRunner))
            print("disturbed by \(between): \(reply.text)")
            #expect(reply.text.contains("abstract"), "the chat's image is gone")
            answers.append(reply.text)
        }
        // What ran in between leaves no trace. A replay against an undisturbed
        // chat is not compared word for word: it prefills in other chunks.
        #expect(answers[1] == answers[2])
    }
}
