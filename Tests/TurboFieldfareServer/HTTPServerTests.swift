import Darwin
import Foundation
import NIOCore
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareServerCore

private actor ScriptedServerBackend: ServerInferenceBackend {
    let delayNanoseconds: UInt64

    init(delayNanoseconds: UInt64 = 0) {
        self.delayNanoseconds = delayNanoseconds
    }

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        if delayNanoseconds > 0 {
            try await Task.sleep(nanoseconds: delayNanoseconds)
        }
        onEvent(.content("hello"))
        return ServerCompletion(
            content: "hello",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: 1, totalTokens: 4))
    }
}

private actor MultipleToolBackend: ServerInferenceBackend {
    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        let first = ParsedToolCall(
            id: "call_000000000000000000000001",
            name: "read",
            arguments: .object(["path": .string("/tmp/a")]),
            argumentsJSON: #"{"path":"/tmp/a"}"#)
        let second = ParsedToolCall(
            id: "call_000000000000000000000002",
            name: "read",
            arguments: .object(["path": .string("/tmp/b")]),
            argumentsJSON: #"{"path":"/tmp/b"}"#)
        onEvent(.toolCall(first))
        onEvent(.toolCall(second))
        return ServerCompletion(
            content: "",
            toolCalls: [first, second],
            finishReason: "tool_calls",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: 8, totalTokens: 11))
    }
}

private actor ContentAndToolBackend: ServerInferenceBackend {
    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        let content = "I will read it."
        let call = ParsedToolCall(
            id: "call_000000000000000000000003",
            name: "read",
            arguments: .object(["path": .string("/tmp/mixed")]),
            argumentsJSON: #"{"path":"/tmp/mixed"}"#)
        onEvent(.content(content))
        onEvent(.toolCall(call))
        return ServerCompletion(
            content: content,
            toolCalls: [call],
            finishReason: "tool_calls",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: 8, totalTokens: 11))
    }
}

private actor PipelinedRequestBackend: ServerInferenceBackend {
    private var continuation: CheckedContinuation<Void, Never>?
    private(set) var generationCount = 0

    var isWaiting: Bool { continuation != nil }

    func release() {
        continuation?.resume()
        continuation = nil
    }

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        generationCount += 1
        await withCheckedContinuation { continuation = $0 }
        onEvent(.content("first"))
        return ServerCompletion(
            content: "first",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: 1, totalTokens: 4))
    }
}

private actor CancellableServerBackend: ServerInferenceBackend {
    private(set) var startedCount = 0
    private(set) var cancellationCount = 0

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        startedCount += 1
        do {
            try await Task.sleep(for: .seconds(30))
        } catch is CancellationError {
            cancellationCount += 1
            throw CancellationError()
        }
        return ServerCompletion(
            content: "unexpected",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 1, completionTokens: 1, totalTokens: 2))
    }
}

/// Thinks, then answers, and records the effort it was asked for.
private actor ReasoningServerBackend: ServerInferenceBackend {
    private(set) var efforts: [ReasoningEffort] = []

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        efforts.append(request.reasoningEffort)
        onEvent(.reasoning("think"))
        onEvent(.content("answer"))
        return ServerCompletion(
            content: "answer",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: 2, totalTokens: 5),
            reasoningContent: "think")
    }
}

private actor QueueHeartbeatBackend: ServerInferenceBackend {
    private var firstContinuation: CheckedContinuation<Void, Never>?
    private(set) var startedCount = 0

    var firstIsWaiting: Bool { firstContinuation != nil }

    func releaseFirst() {
        firstContinuation?.resume()
        firstContinuation = nil
    }

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        startedCount += 1
        if startedCount == 1 {
            await withCheckedContinuation { firstContinuation = $0 }
        }
        onEvent(.content("hello"))
        return ServerCompletion(
            content: "hello",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: 1, totalTokens: 4))
    }
}

private actor CancellationIgnoringPreparationBackend: ServerInferenceBackend {
    let delay: Duration
    private(set) var preparationStarted = false
    private(set) var cancellationCount = 0
    private(set) var generationCount = 0

    init(delay: Duration = .seconds(30)) {
        self.delay = delay
    }

    func prepare(_ request: ValidatedChatRequest) async throws -> ServerPreparedRequest {
        preparationStarted = true
        do {
            try await Task.sleep(for: delay)
        } catch is CancellationError {
            cancellationCount += 1
        }
        return ServerPreparedRequest(request: request)
    }

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        generationCount += 1
        return ServerCompletion(
            content: "unexpected",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 1, completionTokens: 1, totalTokens: 2))
    }
}

private actor InvalidRequestServerBackend: ServerInferenceBackend {
    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        throw ServerRequestError.invalid(
            message: "prompt exceeds the configured context",
            param: "messages",
            code: "context_length_exceeded")
    }
}

private actor PreflightRejectingServerBackend: ServerInferenceBackend {
    private(set) var generationCount = 0

    func prepare(_ request: ValidatedChatRequest) async throws -> ServerPreparedRequest {
        throw ServerRequestError.invalid(
            message: "prompt exceeds the configured context",
            param: "messages",
            code: "context_length_exceeded")
    }

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        generationCount += 1
        return ServerCompletion(
            content: "unexpected",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 1, completionTokens: 1, totalTokens: 2))
    }
}

private actor AdmissionBlockingPreparationBackend: ServerInferenceBackend {
    private var continuations: [CheckedContinuation<Void, Never>] = []
    private var released = false
    private(set) var preparationCount = 0

    func prepare(_ request: ValidatedChatRequest) async throws -> ServerPreparedRequest {
        preparationCount += 1
        if !released {
            await withCheckedContinuation { continuations.append($0) }
        }
        try Task.checkCancellation()
        return ServerPreparedRequest(request: request)
    }

    func releaseAll() {
        released = true
        let waiting = continuations
        continuations.removeAll()
        for continuation in waiting {
            continuation.resume()
        }
    }

    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        ServerCompletion(
            content: "ready",
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 1, completionTokens: 1, totalTokens: 2))
    }
}

private enum TestGenerationError: Error, Sendable {
    case sensitiveFailure
}

private actor FailingServerBackend: ServerInferenceBackend {
    func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        throw TestGenerationError.sensitiveFailure
    }
}

@Suite("OpenAI HTTP server", .serialized)
struct HTTPServerTests {
    private static func chatRequest(port: Int) -> URLRequest {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(
            #"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#.utf8)
        return request
    }

    /// The Mac app's arrangement: the chat holds the model, `/health` still
    /// answers, one request waits, the next one gets 429, and closing the
    /// server ends its requests but not the chat's queue.
    @Test func sharedCoordinatorServesBesideAChatAndOutlivesTheServer() async throws {
        let coordinator = ServerCoordinator(queueLimit: 1)
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model", queueLimit: 1, backend: ScriptedServerBackend(),
            coordinator: coordinator)
        let port = try #require(try await server.start(port: 0).localAddress?.port)
        let (held, release) = AsyncStream.makeStream(of: Void.self)
        let chat = Task {
            try await coordinator.run(priority: .interactive) {
                for await _ in held {}
                return "chat"
            }
        }
        while await !coordinator.isActive { await Task.yield() }

        let health = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/health")!).1
        #expect((health as? HTTPURLResponse)?.statusCode == 200)
        let waiting = Task {
            try await URLSession.shared.data(for: Self.chatRequest(port: port))
        }
        while await coordinator.activity.queued != 1 { try await Task.sleep(for: .milliseconds(2)) }
        let (body, refused) = try await URLSession.shared.data(for: Self.chatRequest(port: port))
        #expect((refused as? HTTPURLResponse)?.statusCode == 429)
        #expect(String(decoding: body, as: UTF8.self).contains("queue_full"))

        try await server.shutdown()
        _ = try? await waiting.value
        #expect(await coordinator.activity == ServerActivity())
        #expect(await coordinator.isActive)
        release.finish()
        #expect(try await chat.value == "chat")
        #expect(try await coordinator.run(priority: .interactive) { "next" } == "next")
    }

    @Test func aPortInUseIsRecognised() async throws {
        let first = TurboFieldfareHTTPServer(
            modelID: "test-model", queueLimit: 0, backend: ScriptedServerBackend())
        let port = try #require(try await first.start(port: 0).localAddress?.port)
        let second = TurboFieldfareHTTPServer(
            modelID: "test-model", queueLimit: 0, backend: ScriptedServerBackend())
        do {
            _ = try await second.start(port: port)
            Issue.record("two servers listen on one port")
        } catch {
            #expect(TurboFieldfareHTTPServer.isAddressInUse(error))
        }
        #expect(!TurboFieldfareHTTPServer.isAddressInUse(CancellationError()))
        try? await second.shutdown()
        try await first.shutdown()
    }

    @Test func reasoningIsReturnedApartFromContent() async throws {
        let backend = ReasoningServerBackend()
        let server = TurboFieldfareHTTPServer(modelID: "test-model", queueLimit: 1, backend: backend)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        func post(_ body: String) async throws -> (Data, Int?) {
            var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "content-type")
            request.httpBody = Data(body.utf8)
            let (data, response) = try await URLSession.shared.data(for: request)
            return (data, (response as? HTTPURLResponse)?.statusCode)
        }

        let (plain, status) = try await post(
            #"{"model":"test-model","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low"}"#)
        #expect(status == 200)
        let object = try #require(JSONSerialization.jsonObject(with: plain) as? [String: Any])
        let message = try #require((object["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any])
        #expect(message["content"] as? String == "answer")
        #expect(message["reasoning_content"] as? String == "think")

        let (stream, _) = try await post(
            #"{"model":"test-model","messages":[{"role":"user","content":"hi"}],"stream":true,"reasoning_effort":0.25}"#)
        let text = String(decoding: stream, as: UTF8.self)
        #expect(text.contains(#""reasoning_content":"think""#))
        #expect(text.contains(#""content":"answer""#))

        let (_, badStatus) = try await post(
            #"{"model":"test-model","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"huge"}"#)
        #expect(badStatus == 400)
        #expect(await backend.efforts == [.low, .level(0.25)])

        try await server.shutdown()
    }

    @Test func healthModelsAndNonStreamingCompletion() async throws {
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        let health = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/health")!).0
        #expect(String(decoding: health, as: UTF8.self).contains(#""status":"ok""#))

        let models = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/v1/models")!).0
        #expect(String(decoding: models, as: UTF8.self).contains("test-model"))

        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}]}
        """#.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        let object = try #require(
            JSONSerialization.jsonObject(with: data) as? [String: Any])
        let choices = try #require(object["choices"] as? [[String: Any]])
        let message = try #require(choices[0]["message"] as? [String: Any])
        #expect(message["content"] as? String == "hello")
        let usage = try #require(object["usage"] as? [String: Any])
        let details = try #require(usage["prompt_tokens_details"] as? [String: Any])
        #expect(details["cached_tokens"] as? Int == 0)

        try await server.shutdown()
    }

    @Test func streamingUsesStableShapeAndDoneMarker() async throws {
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],
         "stream":true,"stream_options":{"include_usage":true}}
        """#.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains(#""role":"assistant""#))
        #expect(text.contains(#""content":"hello""#))
        #expect(text.contains(#""finish_reason":"stop""#))
        #expect(text.contains(#""prompt_tokens":3"#))
        #expect(text.contains(#""cached_tokens":0"#))
        #expect(text.hasSuffix("data: [DONE]\n\n"))

        try await server.shutdown()
    }

    @Test func queryStringDoesNotChangeRoute() async throws {
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        let models = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/v1/models?xcode=1")!)
        #expect((models.1 as? HTTPURLResponse)?.statusCode == 200)
        #expect(String(decoding: models.0, as: UTF8.self).contains("test-model"))

        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions?client=xcode")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}]}
        """#.utf8)
        let completion = try await URLSession.shared.data(for: request)
        #expect((completion.1 as? HTTPURLResponse)?.statusCode == 200)
        #expect(String(decoding: completion.0, as: UTF8.self).contains("hello"))

        try await server.shutdown()
    }

    @Test func streamingPreflightErrorUsesHTTPStatusBeforeSSEStarts() async throws {
        let backend = PreflightRejectingServerBackend()
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],
         "stream":true}
        """#.utf8)

        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 400)
        #expect((response as? HTTPURLResponse)?.value(
            forHTTPHeaderField: "content-type") == "application/json")
        #expect(String(decoding: data, as: UTF8.self).contains(
            #""code":"context_length_exceeded""#))
        #expect(await backend.generationCount == 0)

        try await server.shutdown()
    }

    @Test func unsupportedToolSchemaReturnsHTTP400BeforeSSEStarts() async throws {
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {
          "model":"test-model",
          "messages":[{"role":"user","content":"hi"}],
          "stream":true,
          "tools":[{"type":"function","function":{
            "name":"unsafe",
            "parameters":{"type":"object","properties":{
              "value":{"anyOf":[{"type":"string"},{"type":"object"}]}
            }}
          }}]
        }
        """#.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 400)
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains(#""code":"invalid_tool_schema""#))
        #expect(text.contains(#""param":"tools""#))
        #expect(!text.contains("data:"))

        try await server.shutdown()
    }

    @Test func streamingRequestErrorUsesEnvelopeAndCompletesTransport() async throws {
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: InvalidRequestServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],
         "stream":true}
        """#.utf8)

        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains(#""code":"context_length_exceeded""#))
        #expect(text.contains(#""param":"messages""#))
        #expect(text.hasSuffix("data: [DONE]\n\n"))

        try await server.shutdown()
    }

    @Test func streamingInternalErrorIsMaskedAndCompletesTransport() async throws {
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: FailingServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],
         "stream":true}
        """#.utf8)

        let data = try await URLSession.shared.data(for: request).0
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains(#""type":"server_error""#))
        #expect(text.contains(#""code":"internal_error""#))
        #expect(!text.contains("sensitiveFailure"))
        #expect(text.hasSuffix("data: [DONE]\n\n"))

        try await server.shutdown()
    }

    @Test func wrongModelUsesOpenAIErrorEnvelope() async throws {
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"wrong","messages":[{"role":"user","content":"hi"}]}
        """#.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 404)
        #expect(String(decoding: data, as: UTF8.self).contains("model_not_found"))

        try await server.shutdown()
    }

    @Test func streamingHeartbeatKeepsSlowFirstEventAlive() async throws {
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend(delayNanoseconds: 50_000_000),
            heartbeatInterval: .milliseconds(10))
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],"stream":true}
        """#.utf8)
        let data = try await URLSession.shared.data(for: request).0
        #expect(String(decoding: data, as: UTF8.self).contains(": ping\n\n"))

        try await server.shutdown()
    }

    @Test func queuedStreamingRequestReceivesHeartbeatBeforeItsTurn() async throws {
        let backend = QueueHeartbeatBackend()
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend,
            heartbeatInterval: .milliseconds(100))
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let firstSocket = try connectedSocket(port: port)
        let secondSocket = try connectedSocket(port: port)
        defer {
            Darwin.close(firstSocket)
            Darwin.close(secondSocket)
        }

        let blockingBody =
            #"{"model":"test-model","messages":[{"role":"user","content":"first"}]}"#
        let streamingBody =
            #"{"model":"test-model","messages":[{"role":"user","content":"second"}],"stream":true}"#
        try writeAll(socket: firstSocket, text: httpRequest(
            port: port, body: blockingBody, connection: "keep-alive"))
        let activeDeadline = ContinuousClock.now + .seconds(2)
        while await !backend.firstIsWaiting, ContinuousClock.now < activeDeadline {
            await Task.yield()
        }
        #expect(await backend.firstIsWaiting)

        try writeAll(socket: secondSocket, text: httpRequest(
            port: port, body: streamingBody, connection: "close"))
        let queuedDeadline = ContinuousClock.now + .seconds(2)
        while await server.queuedRequestCount != 1, ContinuousClock.now < queuedDeadline {
            await Task.yield()
        }
        #expect(await server.queuedRequestCount == 1)

        let queuedResponse: String
        do {
            queuedResponse = try readUntil(
                socket: secondSocket,
                timeoutMilliseconds: 1_000,
                condition: { $0.contains(": ping\n\n") })
        } catch {
            await backend.releaseFirst()
            try? await server.shutdown()
            throw error
        }
        #expect(queuedResponse.contains("HTTP/1.1 200 OK"))
        #expect(queuedResponse.contains(#""role":"assistant""#))
        #expect(queuedResponse.contains(": ping\n\n"))
        #expect(await backend.startedCount == 1)

        await backend.releaseFirst()
        let completed = queuedResponse + (try readUntil(
            socket: secondSocket,
            timeoutMilliseconds: 2_000,
            condition: { $0.contains("data: [DONE]\n\n") }))
        #expect(completed.contains("data: [DONE]\n\n"))
        #expect(await backend.startedCount == 2)

        try await server.shutdown()
    }

    /// Admitted beside a chat that keeps the model, as while it encodes images:
    /// the client hears from the server, and can leave.
    @Test func aRequestWaitingForTheModelIsAliveAndCanBeCancelled() async throws {
        let coordinator = ServerCoordinator(queueLimit: 1)
        await coordinator.setInterleaves(true)
        let backend = QueueHeartbeatBackend()
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend,
            coordinator: coordinator,
            heartbeatInterval: .milliseconds(50))
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let (hold, letGo) = AsyncStream.makeStream(of: Void.self)
        // Admitted is not enough: the request could still get the model first.
        let (begun, hasBegun) = AsyncStream.makeStream(of: Void.self)
        let chat = Task {
            try await coordinator.run(priority: .interactive) {
                hasBegun.finish()
                for await _ in hold {}
            }
        }
        for await _ in begun {}

        let socket = try connectedSocket(port: port)
        try writeAll(socket: socket, text: httpRequest(
            port: port,
            body: #"{"model":"test-model","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
            connection: "keep-alive"))
        let response = Result {
            try readUntil(socket: socket, timeoutMilliseconds: 2_000,
                          condition: { $0.contains(": ping\n\n") })
        }
        #expect(await coordinator.activity.isGenerating)
        Darwin.close(socket)
        let deadline = ContinuousClock.now + .seconds(2)
        while await coordinator.activity.isGenerating, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        // The chat still has the model.
        #expect(await !coordinator.activity.isGenerating)
        #expect(await coordinator.isActive)
        #expect(await backend.startedCount == 0)

        // Nothing to release, unless the check before has failed.
        await backend.releaseFirst()
        letGo.finish()
        try await chat.value
        try await server.shutdown()
        #expect(try response.get().contains(#""role":"assistant""#))
    }

    @Test func queueLimitBoundsRequestsBeforePreparation() async throws {
        let backend = AdmissionBlockingPreparationBackend()
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let sockets = try (0..<3).map { _ in try connectedSocket(port: port) }
        defer { sockets.forEach { _ = Darwin.close($0) } }
        let body = #"{"model":"test-model","messages":[{"role":"user","content":"wait"}]}"#

        try writeAll(socket: sockets[0], text: httpRequest(
            port: port, body: body, connection: "close"))
        try writeAll(socket: sockets[1], text: httpRequest(
            port: port, body: body, connection: "close"))
        let preparationDeadline = ContinuousClock.now + .seconds(2)
        while await backend.preparationCount != 2,
              ContinuousClock.now < preparationDeadline {
            await Task.yield()
        }
        #expect(await backend.preparationCount == 2)

        try writeAll(socket: sockets[2], text: httpRequest(
            port: port, body: body, connection: "close"))
        let rejected = try readUntil(
            socket: sockets[2],
            timeoutMilliseconds: 1_000,
            condition: { $0.contains(#""code":"queue_full""#) })
        #expect(rejected.contains("HTTP/1.1 429 Too Many Requests"))
        #expect(await backend.preparationCount == 2)

        await backend.releaseAll()
        for socket in sockets.prefix(2) {
            _ = try readUntil(
                socket: socket,
                timeoutMilliseconds: 2_000,
                condition: { $0.contains(#""content":"ready""#) })
        }
        try await server.shutdown()
    }

    @Test func disconnectDuringPreparationNeverStartsGeneration() async throws {
        let backend = CancellationIgnoringPreparationBackend(delay: .milliseconds(100))
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let socket = try connectedSocket(port: port)
        let body = #"{"model":"test-model","messages":[{"role":"user","content":"wait"}],"stream":true}"#
        try writeAll(socket: socket, text: httpRequest(
            port: port, body: body, connection: "close"))

        let preparationDeadline = ContinuousClock.now + .seconds(2)
        while await !backend.preparationStarted,
              ContinuousClock.now < preparationDeadline {
            await Task.yield()
        }
        #expect(await backend.preparationStarted)
        abortSocket(socket)

        let completionDeadline = ContinuousClock.now + .seconds(2)
        while await server.acceptedConnectionCount != 0,
              ContinuousClock.now < completionDeadline {
            await Task.yield()
        }
        #expect(await backend.generationCount == 0)
        #expect(await server.acceptedConnectionCount == 0)

        try await server.shutdown()
        #expect(await !server.hasActiveRequest)
    }

    @Test func shutdownDuringPreparationNeverStartsGeneration() async throws {
        let backend = CancellationIgnoringPreparationBackend()
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let socket = try connectedSocket(port: port)
        defer { Darwin.close(socket) }
        let body = #"{"model":"test-model","messages":[{"role":"user","content":"wait"}],"stream":true}"#
        try writeAll(socket: socket, text: httpRequest(
            port: port, body: body, connection: "keep-alive"))

        let preparationDeadline = ContinuousClock.now + .seconds(2)
        while await !backend.preparationStarted,
              ContinuousClock.now < preparationDeadline {
            await Task.yield()
        }
        #expect(await backend.preparationStarted)

        try await server.shutdown()
        #expect(await backend.cancellationCount == 1)
        #expect(await backend.generationCount == 0)
        #expect(await !server.hasActiveRequest)
        try await server.shutdown()
    }

    @Test func streamingMultipleToolsUseDistinctIndexes() async throws {
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: MultipleToolBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"read both"}],
         "stream":true}
        """#.utf8)
        let text = String(decoding: try await URLSession.shared.data(for: request).0,
                          as: UTF8.self)
        #expect(text.contains(#""index":0"#))
        #expect(text.contains(#""index":1"#))
        #expect(text.contains(#""finish_reason":"tool_calls""#))

        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"read both"}]}
        """#.utf8)
        let data = try await URLSession.shared.data(for: request).0
        let object = try #require(
            JSONSerialization.jsonObject(with: data) as? [String: Any])
        let choices = try #require(object["choices"] as? [[String: Any]])
        let message = try #require(choices[0]["message"] as? [String: Any])
        #expect(message["content"] is NSNull)
        #expect((message["tool_calls"] as? [[String: Any]])?.count == 2)

        try await server.shutdown()
    }

    @Test func nonStreamingToolCallRetainsVisibleContent() async throws {
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ContentAndToolBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"read"}]}
        """#.utf8)

        let data = try await URLSession.shared.data(for: request).0
        let object = try #require(
            JSONSerialization.jsonObject(with: data) as? [String: Any])
        let choices = try #require(object["choices"] as? [[String: Any]])
        let message = try #require(choices[0]["message"] as? [String: Any])
        #expect(message["content"] as? String == "I will read it.")
        #expect((message["tool_calls"] as? [[String: Any]])?.count == 1)
        #expect(choices[0]["finish_reason"] as? String == "tool_calls")

        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"read"}],"stream":true}
        """#.utf8)
        let stream = String(
            decoding: try await URLSession.shared.data(for: request).0,
            as: UTF8.self)
        #expect(stream.contains(#""content":"I will read it.""#))
        #expect(stream.contains(#""tool_calls""#))
        #expect(stream.contains(#""finish_reason":"tool_calls""#))

        try await server.shutdown()
    }

    @Test func pipelinedStreamingThenHealthResponsesRemainOrdered() async throws {
        let backend = PipelinedRequestBackend()
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend,
            heartbeatInterval: .seconds(10))
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let socket = try connectedSocket(port: port)

        let body = #"{"model":"test-model","messages":[{"role":"user","content":"hi"}],"stream":true}"#
        let firstRequest =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            + "Host: 127.0.0.1:\(port)\r\n"
            + "Content-Type: application/json\r\n"
            + "Content-Length: \(body.utf8.count)\r\n"
            + "Connection: keep-alive\r\n"
            + "\r\n"
            + body
        let secondRequest =
            "GET /health HTTP/1.1\r\n"
            + "Host: 127.0.0.1:\(port)\r\n"
            + "Connection: close\r\n"
            + "\r\n"
        try writeAll(socket: socket, text: firstRequest + secondRequest)
        let waitDeadline = ContinuousClock.now + .seconds(2)
        while await !backend.isWaiting, ContinuousClock.now < waitDeadline {
            try await Task.sleep(for: .milliseconds(1))
        }
        #expect(await backend.isWaiting)

        var response = try readAvailable(socket: socket, timeoutMilliseconds: 200)
        #expect(response.contains("text/event-stream"))
        #expect(response.components(separatedBy: "HTTP/1.1 200").count - 1 == 1)
        #expect(!response.contains(#""status":"ok""#))

        await backend.release()
        response += try readUntil(
            socket: socket,
            timeoutMilliseconds: 2_000,
            condition: { $0.contains(#""status":"ok""#) })
        #expect(response.components(separatedBy: "HTTP/1.1 200").count - 1 == 2)
        let done = try #require(response.range(of: "data: [DONE]"))
        let health = try #require(response.range(of: #""status":"ok""#))
        #expect(done.lowerBound < health.lowerBound)
        #expect(await backend.generationCount == 1)

        Darwin.close(socket)
        try await server.shutdown()
    }

    @Test func shutdownAfterListenerClosesIsIdempotent() async throws {
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend())
        let channel = try await server.start(port: 0)

        try await channel.close().get()
        try await server.shutdown()
        try await server.shutdown()
    }

    @Test func shutdownCancelsActiveAndQueuedRequestsBeforeReturning() async throws {
        let backend = CancellableServerBackend()
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: backend)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let firstSocket = try connectedSocket(port: port)
        let secondSocket = try connectedSocket(port: port)
        defer {
            Darwin.close(firstSocket)
            Darwin.close(secondSocket)
        }
        let body =
            #"{"model":"test-model","messages":[{"role":"user","content":"wait"}]}"#
        let request =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            + "Host: 127.0.0.1:\(port)\r\n"
            + "Content-Type: application/json\r\n"
            + "Content-Length: \(body.utf8.count)\r\n"
            + "Connection: keep-alive\r\n"
            + "\r\n"
            + body

        try writeAll(socket: firstSocket, text: request)
        let activeDeadline = ContinuousClock.now + .seconds(2)
        while await backend.startedCount != 1, ContinuousClock.now < activeDeadline {
            await Task.yield()
        }
        #expect(await backend.startedCount == 1)

        try writeAll(socket: secondSocket, text: request)
        let queuedDeadline = ContinuousClock.now + .seconds(2)
        while await server.queuedRequestCount != 1, ContinuousClock.now < queuedDeadline {
            await Task.yield()
        }
        #expect(await server.queuedRequestCount == 1)
        #expect(await server.acceptedConnectionCount == 2)

        try await server.shutdown()

        #expect(await backend.cancellationCount == 1)
        #expect(await backend.startedCount == 1)
        #expect(await server.queuedRequestCount == 0)
        #expect(await !server.hasActiveRequest)
        #expect(await server.acceptedConnectionCount == 0)
        try await server.shutdown()
    }
    @Test func imageRequestLargerThanLegacyOneMiBLimitStreamsToBackend() async throws {
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend(),
            visionCapability: "ready")
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        let encoded = Data(repeating: 0x5a, count: 900_000).base64EncodedString()
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data("""
        {"model":"test-model","messages":[{"role":"user","content":[
          {"type":"image_url","image_url":{"url":"data:image/png;base64,\(encoded)"}},
          {"type":"text","text":"describe"}
        ]}]}
        """.utf8)
        #expect(try #require(request.httpBody?.count) > 1_048_576)

        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        #expect(String(decoding: data, as: UTF8.self).contains(#""content":"hello""#))

        try await server.shutdown()
    }

    @Test func unknownFieldReturns400WithTheFieldName() async throws {
        // Pre-fix this returned 200: the decoder dropped `max_token` and the
        // request generated with the server's default maximum, so the caller
        // never learned the option had not applied.
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],
         "max_token":4}
        """#.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        let text = String(decoding: data, as: UTF8.self)
        #expect((response as? HTTPURLResponse)?.statusCode == 400)
        #expect(text.contains(#""code":"unknown_parameter""#))
        #expect(text.contains("max_token"))
        #expect(!text.contains("malformed JSON request"))

        try await server.shutdown()
    }

    @Test func unknownFieldOnAStreamingRequestFailsBeforeSSEStarts() async throws {
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],
         "max_token":4,"stream":true}
        """#.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        let http = response as? HTTPURLResponse
        #expect(http?.statusCode == 400)
        // An SSE body cannot carry a status, so the refusal has to land before
        // the event stream opens.
        #expect(http?.value(forHTTPHeaderField: "content-type") == "application/json")
        #expect(String(decoding: data, as: UTF8.self)
            .contains(#""code":"unknown_parameter""#))

        try await server.shutdown()
    }

    @Test func responseFormatJSONObjectReturns400() async throws {
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"emit json"}],
         "response_format":{"type":"json_object"}}
        """#.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        let text = String(decoding: data, as: UTF8.self)
        #expect((response as? HTTPURLResponse)?.statusCode == 400)
        #expect(text.contains(#""code":"unsupported_value""#))
        #expect(text.contains(#""param":"response_format""#))

        try await server.shutdown()
    }

    @Test func wrongTypedDeclaredValueStillReadsAsInvalidJSON() async throws {
        // A declared key carrying the wrong type is not an unknown field, and
        // keeps the invalid_json class the unknown-key path must not swallow.
        let server = TurboFieldfareHTTPServer(
            modelID: "test-model",
            queueLimit: 1,
            backend: ScriptedServerBackend())
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(#"""
        {"model":"test-model","messages":[{"role":"user","content":"hi"}],
         "temperature":"not-a-number"}
        """#.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 400)
        #expect(String(decoding: data, as: UTF8.self).contains(#""code":"invalid_json""#))

        try await server.shutdown()
    }
}

private enum RawSocketError: Error {
    case systemCall(String, Int32)
    case timeout
}

func connectedSocket(port: Int) throws -> Int32 {
    let descriptor = Darwin.socket(AF_INET, SOCK_STREAM, 0)
    guard descriptor >= 0 else {
        throw RawSocketError.systemCall("socket", errno)
    }
    var address = sockaddr_in()
    address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    address.sin_family = sa_family_t(AF_INET)
    address.sin_port = in_port_t(port).bigEndian
    address.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
    let result = withUnsafePointer(to: &address) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            Darwin.connect(descriptor, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
        }
    }
    guard result == 0 else {
        let code = errno
        Darwin.close(descriptor)
        throw RawSocketError.systemCall("connect", code)
    }
    return descriptor
}

func writeAll(socket: Int32, text: String) throws {
    let bytes = Array(text.utf8)
    var written = 0
    while written < bytes.count {
        let count = bytes.withUnsafeBytes {
            Darwin.send(socket, $0.baseAddress!.advanced(by: written),
                        bytes.count - written, 0)
        }
        guard count > 0 else {
            throw RawSocketError.systemCall("send", errno)
        }
        written += count
    }
}

func httpRequest(port: Int, body: String, connection: String) -> String {
    "POST /v1/chat/completions HTTP/1.1\r\n"
        + "Host: 127.0.0.1:\(port)\r\n"
        + "Content-Type: application/json\r\n"
        + "Content-Length: \(body.utf8.count)\r\n"
        + "Connection: \(connection)\r\n"
        + "\r\n"
        + body
}

private func abortSocket(_ socket: Int32) {
    var option = linger(l_onoff: 1, l_linger: 0)
    withUnsafePointer(to: &option) {
        _ = Darwin.setsockopt(socket, SOL_SOCKET, SO_LINGER, $0,
                              socklen_t(MemoryLayout<linger>.size))
    }
    Darwin.close(socket)
}

func readAvailable(socket: Int32, timeoutMilliseconds: Int32) throws -> String {
    var result: [UInt8] = []
    var descriptor = pollfd(fd: socket, events: Int16(POLLIN), revents: 0)
    while Darwin.poll(&descriptor, 1, timeoutMilliseconds) > 0 {
        var buffer = [UInt8](repeating: 0, count: 4_096)
        let count = Darwin.recv(socket, &buffer, buffer.count, 0)
        guard count >= 0 else {
            throw RawSocketError.systemCall("recv", errno)
        }
        if count == 0 { break }
        result.append(contentsOf: buffer.prefix(count))
        descriptor.revents = 0
    }
    return String(decoding: result, as: UTF8.self)
}

func readUntil(
    socket: Int32,
    timeoutMilliseconds: Int32,
    condition: (String) -> Bool
) throws -> String {
    let deadline = Date().addingTimeInterval(Double(timeoutMilliseconds) / 1_000)
    var result = ""
    while Date() < deadline {
        result += try readAvailable(socket: socket, timeoutMilliseconds: 50)
        if condition(result) { return result }
    }
    throw RawSocketError.timeout
}
