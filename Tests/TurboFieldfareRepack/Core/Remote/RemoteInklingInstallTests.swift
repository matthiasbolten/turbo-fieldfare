import Foundation
import Synchronization
import Testing

@testable import TurboFieldfareRepackCore

extension RemotePayloadCopyTests {
  @Test func inklingDryRunReportsTheInstallsDiskRequirement() async throws {
    let snapshotDir = tmpDirForRemote("inkling-dry-snap")
    let output = tmpPathForRemote("inkling-dry")
    defer { cleanUpRemote([snapshotDir, output]) }
    let snapshot = try SyntheticSnapshot.buildInkling(at: snapshotDir, seed: 0x5EED_1A4D)

    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(
      snapshotDir: snapshotDir,
      snap: snapshot,
      includeRequiredTokenizer: true,
      includeOptionalTokenizer: true)

    let chunk = 8192
    let result = try await RemoteStreamingRepacker(
      options: remoteOptions(outputDir: output, session: fakeHFSession(),
                             rangeChunkBytes: chunk, dryRun: true)
    ).run()
    #expect(result.dryRun)
    #expect(result.downloadedThisRunBytes == 0)
    // Output plus one staging chunk (the test reserve is 0).
    #expect(result.diskRequirement.requiredBytes == result.plannedOutputBytes + UInt64(chunk))
    #expect(!FileManager.default.fileExists(atPath: output))
  }

  @Test func inklingRemoteInstallWritesPerLayerExpertLayout() async throws {
    let snapshotDir = tmpDirForRemote("inkling-snap")
    let output = tmpPathForRemote("inkling-remote")
    defer { cleanUpRemote([snapshotDir, output]) }
    let snapshot = try SyntheticSnapshot.buildInkling(at: snapshotDir, seed: 0x5EED_1A4C)

    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(
      snapshotDir: snapshotDir,
      snap: snapshot,
      includeRequiredTokenizer: true,
      includeOptionalTokenizer: true)

    let result = try await RemoteStreamingRepacker(
      options: remoteOptions(outputDir: output, session: fakeHFSession())
    ).run()
    #expect(result.downloadedThisRunBytes == result.remoteBytesToDownload)
    #expect(result.plannedExpertFormats.count == 2)

    // Manifest: family, extension block, and Inkling quant schemes.
    let manifest = try jsonObject(output, "manifest.json")
    let arch = manifest["arch"] as! [String: Any]
    #expect(arch["family"] as? String == "inkling2")
    #expect((arch["inkling"] as? [String: Any])?["unpaddedVocabSize"] as? Int == 250)
    #expect(arch["fullAttentionLayerMask"] as? [Int] == [0, 0, 1, 0])
    let quant = manifest["quant"] as! [String: [String: Any]]
    #expect(quant["routedExpert"]?["scheme"] as? String == "per-layer")

    // Layout: per-layer strides; layer files sized by their own stride.
    let layout = try jsonObject(output, "packed_experts/layout.json")
    let topStride = (layout["expertStride"] as! NSNumber).uint64Value
    #expect((manifest["expertStride"] as! NSNumber).uint64Value == topStride)
    let layers = layout["layers"] as! [[String: Any]]
    #expect(layers.map { ($0["quant"] as! [String: Any])["mode"] as! String }
            == ["nvfp4", "nvfp4", "nvfp4", "mxfp8"])
    for layer in layers {
      let stride = (layer["expertStride"] as! NSNumber).uint64Value
      #expect(stride <= topStride)
      let file = (output as NSString)
        .appendingPathComponent("packed_experts/" + (layer["file"] as! String))
      let size = try FileManager.default.attributesOfItem(atPath: file)[.size] as! NSNumber
      #expect(size.uint64Value == 2 * stride)
    }
    #expect((layers[0]["expertStride"] as! NSNumber).uint64Value < topStride)

    // Byte fidelity: expert 1's global scale and first scale bytes in layer 0.
    let layer0 = layers[0]
    let expert1 = (layer0["experts"] as! [[String: Any]])[1]
    let tensors = expert1["tensors"] as! [String: [String: Any]]
    let blob = (expert1["offset"] as! NSNumber).uint64Value
    let layerFile = (output as NSString).appendingPathComponent("packed_experts/layer_00.bin")
    let source = try sourceTensorBytes(
      shard: snapshot.shardPath,
      name: "model.language_model.layers.0.mlp.experts.gate_up_proj.global_scale")
    let installed = try readBytes(
      layerFile,
      offset: blob + (tensors["gate_up_global_scale"]!["offset"] as! NSNumber).uint64Value,
      count: 4)
    #expect(installed == Array(source[4..<8]))
    let sourceScales = try sourceTensorBytes(
      shard: snapshot.shardPath,
      name: "model.language_model.layers.0.mlp.experts.down_proj.scales")
    let perExpertScales = sourceScales.count / 2
    let installedScales = try readBytes(
      layerFile,
      offset: blob + (tensors["down_scales"]!["offset"] as! NSNumber).uint64Value,
      count: perExpertScales)
    #expect(installedScales == Array(sourceScales[perExpertScales...]))

    // Tokenizer sidecars and post-hoc verification still apply.
    try assertRemoteTokenizerFilesRecorded(outputDir: output, expectsOptionalSpecialTokens: true)
    let verify = try VerifiedInstallTool.run(options: VerifyInstallOptions(inputGTurbo: output))
    #expect(verify.unexpectedEntries.isEmpty)
  }

  @Test(arguments: ["none", "quant", "global-scale", "aliased-global-scale", "short-down",
                    "overflow", "shared-slot", "extra-role"])
  func inklingVerificationRejectsUnusableExpertMetadata(_ damage: String) async throws {
    let snapshotDir = tmpDirForRemote("inkling-verify-snap")
    let output = tmpPathForRemote("inkling-verify")
    defer { cleanUpRemote([snapshotDir, output]) }
    let snapshot = try SyntheticSnapshot.buildInkling(at: snapshotDir, seed: 0x7E57)
    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(snapshotDir: snapshotDir, snap: snapshot,
                                              includeRequiredTokenizer: true,
                                              includeOptionalTokenizer: false)
    _ = try await RemoteStreamingRepacker(
      options: remoteOptions(outputDir: output, session: fakeHFSession())).run()
    _ = try VerifiedInstallTool.run(options: VerifyInstallOptions(inputGTurbo: output))

    // Damage layer 0's metadata, keeping the manifest hash consistent.
    let layoutPath = (output as NSString).appendingPathComponent("packed_experts/layout.json")
    var layout = try jsonObject(output, "packed_experts/layout.json")
    var layers = layout["layers"] as! [[String: Any]]
    if damage == "quant" {
      layers[0]["quant"] = nil
    } else if damage == "global-scale" {
      var experts = layers[0]["experts"] as! [[String: Any]]
      for i in experts.indices {
        var tensors = experts[i]["tensors"] as! [String: Any]
        tensors["gate_up_global_scale"] = nil
        experts[i]["tensors"] = tensors
      }
      layers[0]["experts"] = experts
    } else if damage == "shared-slot" {
      // Expert 1 reads expert 0's blob; expert 1's own slot is left unused.
      var experts = layers[0]["experts"] as! [[String: Any]]
      experts[1]["offset"] = experts[0]["offset"]
      layers[0]["experts"] = experts
    } else if damage == "extra-role" {
      var experts = layers[0]["experts"] as! [[String: Any]]
      for i in experts.indices {
        var tensors = experts[i]["tensors"] as! [String: [String: Any]]
        tensors["unused_scale"] = tensors["down_scales"]
        experts[i]["tensors"] = tensors
      }
      layers[0]["experts"] = experts
    } else if damage != "none" {
      var experts = layers[0]["experts"] as! [[String: Any]]
      let stride = (layers[0]["expertStride"] as? NSNumber)?.uint64Value
        ?? (layout["expertStride"] as! NSNumber).uint64Value
      for i in experts.indices {
        var tensors = experts[i]["tensors"] as! [String: [String: Any]]
        switch damage {
        case "aliased-global-scale":
          // The scale would be read from the first gate/up weight bytes.
          tensors["gate_up_global_scale"]!["offset"] = tensors["gate_up"]!["offset"]
        case "short-down":
          tensors["down"]!["size"] = 64
          tensors["down"]!["offset"] = stride - 64
        default:
          tensors["down"]!["offset"] = UInt64.max - 8
        }
        experts[i]["tensors"] = tensors
      }
      layers[0]["experts"] = experts
    }
    layout["layers"] = layers
    let data = try JSONSerialization.data(withJSONObject: layout, options: [.sortedKeys])
    try data.write(to: URL(fileURLWithPath: layoutPath))
    var manifest = try jsonObject(output, "manifest.json")
    var files = manifest["files"] as! [String: Any]
    files["packed_experts/layout.json"] = ["size": data.count,
                                           "sha256": try Sha256Stream.hashFile(path: layoutPath)]
    manifest["files"] = files
    try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
      .write(to: URL(fileURLWithPath: (output as NSString).appendingPathComponent("manifest.json")))

    if damage == "none" {
      // Control: rewriting layout and manifest alone keeps the install valid.
      _ = try VerifiedInstallTool.run(options: VerifyInstallOptions(inputGTurbo: output))
    } else {
      #expect(throws: RepackError.self) {
        _ = try VerifiedInstallTool.run(options: VerifyInstallOptions(inputGTurbo: output))
      }
    }
  }

  /// A download paused before excluded tensors split requests carries the
  /// older plan's fingerprint; resuming carries its verified ranges over.
  /// With `damaged`, a partial layer file is truncated first: the resume
  /// then repairs the output like a current checkpoint would.
  @Test(arguments: [false, true])
  func inklingResumesACheckpointOfTheBridgingPlan(damaged: Bool) async throws {
    let snapshotDir = tmpDirForRemote("inkling-legacy-snap")
    let output = tmpPathForRemote("inkling-legacy")
    defer { cleanUpRemote([snapshotDir, output]) }
    let snapshot = try SyntheticSnapshot.buildInkling(at: snapshotDir, seed: 0x1E6A)
    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(snapshotDir: snapshotDir, snap: snapshot,
                                              includeRequiredTokenizer: true,
                                              includeOptionalTokenizer: false)
    let paths = try RemoteInstallPaths(outputDirectory: output)
    let plan = try RepackPlanner.plan(
      meta: try IndexLoader.load(snapshotDir: snapshotDir),
      arch: try ArchInfo.load(configPath: (snapshotDir as NSString).appendingPathComponent("config.json")),
      shardHeaders: [try safetensorsHeader(snapshot.shardPath)],
      outputDir: paths.partialDirectory)
    // The smallest request size at which the older planner bridged a vision gap.
    let chunk = try #require(stride(from: 4096, through: 1 << 22, by: 4096).first { size in
      let current = try? RangeCopyPlanner.plan(repackPlan: plan, rangeChunkBytes: size)
      let bridging = try? RangeCopyPlanner.plan(repackPlan: plan, rangeChunkBytes: size,
                                                bridgingExcludedGaps: true)
      return current?.canonicalFingerprint != bridging?.canonicalFingerprint
    })
    let seen = Mutex(0)
    let task = Task {
      try await RemoteStreamingRepacker(
        options: remoteOptions(outputDir: output, session: fakeHFSession(), rangeChunkBytes: chunk)
      ).run { progress in
        guard case .copyingPayload(_, let downloaded, _) = progress, downloaded > 0 else { return }
        if seen.withLock({ $0 += 1; return $0 }) == 3 { withUnsafeCurrentTask { $0?.cancel() } }
      }
    }
    await #expect(throws: CancellationError.self) { _ = try await task.value }

    // Rewrite the checkpoint as the older installer would have written it.
    let current = try RemoteInstallCheckpoint.load(from: paths.checkpointFile)
    #expect(!current.completedRanges.isEmpty)
    let newPlan = try RangeCopyPlanner.plan(repackPlan: plan, rangeChunkBytes: chunk)
    let legacy = try RangeCopyPlanner.plan(repackPlan: plan, rangeChunkBytes: chunk, bridgingExcludedGaps: true)
    #expect(legacy.canonicalFingerprint != newPlan.canonicalFingerprint)
    #expect(current.planFingerprint == newPlan.canonicalFingerprint)
    let doneIDs = Set(current.completedRanges.map(\.id))
    let donePieces = Set(newPlan.coalescedCopies.filter { doneIDs.contains($0.id) }
      .flatMap(\.destinations).map { "\($0.destinationPath)@\($0.destinationOffset)+\($0.size)" })
    var legacyRanges: [RemoteCompletedRange] = []
    for copy in legacy.coalescedCopies
    where copy.destinations.allSatisfy({ donePieces.contains("\($0.destinationPath)@\($0.destinationOffset)+\($0.size)") }) {
      legacyRanges.append(RemoteCompletedRange(
        id: copy.id,
        destinationDigest: try HTTPRangeSourceByteProvider.destinationDigest(
          copy, partialDirectory: paths.partialDirectory),
        sourceBytes: copy.size,
        destinationBytes: copy.destinations.reduce(UInt64(0)) { $0 + $1.size }))
    }
    #expect(!legacyRanges.isEmpty)
    try RemoteInstallCheckpoint(
      repoID: current.repoID, requestedRevision: current.requestedRevision,
      resolvedCommit: current.resolvedCommit, sourceIndexSHA256: current.sourceIndexSHA256,
      planFingerprint: legacy.canonicalFingerprint, totalSourceBytes: legacy.remoteBytesToDownload,
      completedRanges: legacyRanges
    ).write(to: paths.checkpointFile, parentDirectory: paths.parentDirectory)
    if damaged {
      let layer = (paths.partialDirectory as NSString).appendingPathComponent("packed_experts/layer_00.bin")
      try FileHandle(forWritingTo: URL(fileURLWithPath: layer)).truncate(atOffset: 16)
    }

    let result = try await RemoteStreamingRepacker(
      options: remoteOptions(outputDir: output, session: fakeHFSession(), resume: true,
                             rangeChunkBytes: chunk)).run()
    if damaged {
      #expect(result.reusedBytes == 0)
    } else {
      #expect(result.reusedBytes > 0)
      #expect(result.downloadedThisRunBytes < result.remoteBytesToDownload)
    }
    _ = try VerifiedInstallTool.run(options: VerifyInstallOptions(inputGTurbo: output))
  }

  private func safetensorsHeader(_ path: String) throws -> Safetensors.Header {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    let length = data.prefix(8).withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
    // The installer names shards by file name, as the remote index does.
    return try Safetensors.parseHeaderBytes(path: (path as NSString).lastPathComponent,
                                            fileSize: UInt64(data.count),
                                            headerBytes: data.subdata(in: 8..<(8 + Int(length))))
  }

  private func jsonObject(_ root: String, _ relative: String) throws -> [String: Any] {
    let data = try Data(contentsOf: URL(fileURLWithPath:
      (root as NSString).appendingPathComponent(relative)))
    return try JSONSerialization.jsonObject(with: data) as! [String: Any]
  }

  private func readBytes(_ path: String, offset: UInt64, count: Int) throws -> [UInt8] {
    let handle = try FileHandle(forReadingFrom: URL(fileURLWithPath: path))
    defer { try? handle.close() }
    try handle.seek(toOffset: offset)
    return [UInt8](try handle.read(upToCount: count) ?? Data())
  }

  private func sourceTensorBytes(shard: String, name: String) throws -> [UInt8] {
    let data = try Data(contentsOf: URL(fileURLWithPath: shard))
    let headerLength = data.prefix(8).withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
    let header = try JSONSerialization.jsonObject(
      with: data.subdata(in: 8..<(8 + Int(headerLength)))) as! [String: Any]
    let offsets = (header[name] as! [String: Any])["data_offsets"] as! [Int]
    let base = 8 + Int(headerLength)
    return [UInt8](data.subdata(in: (base + offsets[0])..<(base + offsets[1])))
  }
}
