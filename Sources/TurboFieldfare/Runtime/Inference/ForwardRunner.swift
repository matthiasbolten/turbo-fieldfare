import Foundation
import Metal

/// Cumulative phase timings and I/O-advice counters a runner reports for
/// diagnostics. Runners without a phase report zero for it.
public struct ForwardRunnerCounters: Sendable, Equatable {
    public var cb1Nanos: UInt64 = 0
    public var ioNanos: UInt64 = 0
    public var cb2Nanos: UInt64 = 0
    public var headNanos: UInt64 = 0
    public var rdadviseNanos: UInt64 = 0
    public var rdadviseCalls: UInt64 = 0
    public var rdadviseBytes: UInt64 = 0
    public var rdadviseFailures: UInt64 = 0
    public var rdadviseSkipped: UInt64 = 0

    public init() {}
}

/// A model-specific forward pass the CLI, server and app can drive through
/// `runRawCompletion`. `makeForwardRunner` picks the implementation for the
/// loaded model's family.
public protocol ForwardRunner: ContinuableLogitProducer {
    var maxContext: Int { get }
    /// What the runner has allocated for the context: its KV cache, and
    /// whatever else grows with `maxContext`. Nil if it does not say.
    var contextBytes: UInt64? { get }
    var counters: ForwardRunnerCounters { get }
    /// Nil unless the runner was built with early expert reads.
    var earlyExpertReadStats: EarlyExpertReadStats? { get }
    /// Waits for the request's outstanding early reads.
    func finishRequest() throws
}

extension ForwardRunner {
    public var contextBytes: UInt64? { nil }
    public var earlyExpertReadStats: EarlyExpertReadStats? { nil }
    public func finishRequest() throws {}
}

public enum ForwardRunnerError: Error, Equatable, CustomStringConvertible {
    case earlyExpertReadUnsupported(ModelFamily)

    public var description: String {
        switch self {
        case .earlyExpertReadUnsupported(let family):
            "early expert reads (router) are not available for \(family.rawValue)"
        }
    }
}

extension ModelFamily {
    /// Whether `RuntimeEarlyExpertRead.router` works for this family.
    public var supportsEarlyExpertRead: Bool { self == .gemma4 || self == .qwen36 }
}

/// The runner for `model`'s family: `InklingForwardRunner` for Inkling 2,
/// `Qwen4ForwardRunner` for Qwen4, `RealForwardRunner` for Gemma 4 and
/// Qwen 3.6.
public func makeForwardRunner(model: Model,
                              context: MetalContext,
                              maxContext: Int,
                              runtimeConfiguration: RuntimeConfiguration = .production) throws
    -> any ForwardRunner {
    guard runtimeConfiguration.earlyExpertRead == .off || model.config.family.supportsEarlyExpertRead else {
        throw ForwardRunnerError.earlyExpertReadUnsupported(model.config.family)
    }
    switch model.config.family {
    case .inkling2:
        return try InklingForwardRunner(model: model, context: context, maxContext: maxContext,
                                        chunkTokens: runtimeConfiguration.prefillChunkTokens)
    case .qwen4:
        return try Qwen4ForwardRunner(model: model, context: context, maxContext: maxContext,
                                      chunkTokens: runtimeConfiguration.prefillChunkTokens)
    case .gemma4, .qwen36:
        return try RealForwardRunner(model: model, context: context, maxContext: maxContext,
                                     runtimeConfiguration: runtimeConfiguration)
    }
}

extension RealForwardRunner: ForwardRunner {
    public var counters: ForwardRunnerCounters {
        var c = ForwardRunnerCounters()
        c.cb1Nanos = totalCb1Nanos
        c.ioNanos = totalIoNanos
        c.cb2Nanos = totalCb2Nanos
        c.headNanos = totalHeadNanos &+ totalHeadFusedNanos
        c.rdadviseNanos = totalRDAdviseNanos
        c.rdadviseCalls = totalRDAdviseCalls
        c.rdadviseBytes = totalRDAdviseBytes
        c.rdadviseFailures = totalRDAdviseFailures
        c.rdadviseSkipped = totalRDAdviseSkipped
        return c
    }
}
