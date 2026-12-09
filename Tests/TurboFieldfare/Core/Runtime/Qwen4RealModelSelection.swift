import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// Opt-in diagnostic on the installed model (a model process: run it alone).
/// With `QWEN4_SELECTION_IDS=<ids.json>`, `QWEN4_SELECTION_MODEL=<dir.gturbo>`
/// and `QWEN4_SELECTION_OUT=<out.json>` it prefills the ids in chunks of 128
/// and writes the positions the QSA indexer selected for the last row of each
/// chunk, per layer, for `Scripts/qwen4/compare_selection.py`.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["QWEN4_SELECTION_OUT"] != nil))
struct Qwen4RealModelSelection {
    @Test func dumpSelections() async throws {
        let env = ProcessInfo.processInfo.environment
        let modelPath = try #require(env["QWEN4_SELECTION_MODEL"])
        let idsPath = try #require(env["QWEN4_SELECTION_IDS"])
        let outPath = try #require(env["QWEN4_SELECTION_OUT"])
        let ids = try JSONDecoder().decode([Int32].self, from: Data(contentsOf: URL(fileURLWithPath: idsPath)))
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: URL(fileURLWithPath: modelPath), device: ctx.device,
                                   streamingMode: .pread(slotCount: 16))
        let runner = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: max(ids.count, 4096),
                                            chunkTokens: 128)
        let logits = try #require(ctx.device.makeBuffer(length: model.config.vocabSize * 2,
                                                        options: .storageModeShared))
        var selections: [String: [String: [Int]]] = [:]
        for start in stride(from: 0, to: ids.count, by: 128) {
            let end = min(start + 128, ids.count)
            _ = try await runner.prefillChunked(tokens: ids[start..<end], startPosition: start,
                                                outputMode: .logits, config: .defaultChunked,
                                                into: logits, onProgress: { _ in })
            var layers: [String: [Int]] = [:]
            for (layer, positions) in runner.lastSelectedPositions.enumerated() where !positions.isEmpty {
                layers[String(layer)] = positions
            }
            if !layers.isEmpty { selections[String(end - 1)] = layers }
        }
        try JSONEncoder().encode(selections).write(to: URL(fileURLWithPath: outPath))
        #expect(!selections.isEmpty)
    }
}
