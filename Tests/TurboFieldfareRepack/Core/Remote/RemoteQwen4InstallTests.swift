import Foundation
import Synchronization
import Testing

@testable import TurboFieldfareRepackCore

extension RemotePayloadCopyTests {
  @Test func qwen4RemoteInstallWritesPLEFileAndManifest() async throws {
    let snapshotDir = tmpDirForRemote("qwen4-snap")
    let output = tmpPathForRemote("qwen4-remote")
    defer { cleanUpRemote([snapshotDir, output]) }
    let snapshot = try SyntheticSnapshot.buildQwen4(at: snapshotDir, seed: 0x0A4E_4001)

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
    for relativePath in [
      "model_weights.bin", "ple.bin", "manifest.json", "packed_experts/layout.json",
      "packed_experts/layer_00.bin", "packed_experts/layer_03.bin",
    ] {
      #expect(FileManager.default.fileExists(
        atPath: (output as NSString).appendingPathComponent(relativePath)))
    }

    let manifest = try jsonObject(output, "manifest.json")
    let arch = manifest["arch"] as! [String: Any]
    #expect(arch["family"] as? String == "qwen4")
    #expect((arch["qwen4"] as? [String: Any])?["pleLayer"] as? Int == 1)
    let files = manifest["files"] as! [String: [String: Any]]
    let ple = manifest["ple"] as! [String: Any]
    let pleSize = (ple["size"] as! NSNumber).uint64Value
    #expect((files["ple.bin"]?["size"] as? NSNumber)?.uint64Value == pleSize)
    let pleAttributes = try FileManager.default.attributesOfItem(
      atPath: (output as NSString).appendingPathComponent("ple.bin"))
    #expect((pleAttributes[.size] as! NSNumber).uint64Value == pleSize)

    // Byte fidelity: every region of every table equals its source tensor.
    let source = try shardTensors(snapshot.shardPath)
    let installed = try Data(contentsOf: URL(fileURLWithPath:
      (output as NSString).appendingPathComponent("ple.bin")))
    for table in ple["tables"] as! [[String: Any]] {
      let k = table["table"] as! Int
      let base = "model.layers.1.ple.ple_embedding.ngram_embedding.\(k)"
      for (component, key) in [("weight", "weights"), ("scales", "scales"), ("biases", "biases")] {
        let offset = Int((table[key + "Offset"] as! NSNumber).uint64Value)
        let size = Int((table[key + "Size"] as! NSNumber).uint64Value)
        let expected = try #require(source["\(base).\(component)"])
        #expect(installed.subdata(in: offset..<(offset + size)) == expected)
      }
    }

    let verify = try VerifiedInstallTool.run(
      options: VerifyInstallOptions(inputGTurbo: output))
    #expect(verify.unexpectedEntries.isEmpty)
  }

  @Test func qwen4CancellationResumesIntoTheSameInstall() async throws {
    let snapshotDir = tmpDirForRemote("qwen4-snap-resume")
    let output = tmpPathForRemote("qwen4-remote-resume")
    defer { cleanUpRemote([snapshotDir, output]) }
    let snapshot = try SyntheticSnapshot.buildQwen4(at: snapshotDir, seed: 0x0A4E_4002)

    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(
      snapshotDir: snapshotDir,
      snap: snapshot,
      includeRequiredTokenizer: true,
      includeOptionalTokenizer: false)
    let seen = Mutex<Int>(0)
    let task = Task {
      try await RemoteStreamingRepacker(
        options: remoteOptions(outputDir: output, session: fakeHFSession())
      ).run { progress in
        guard case .copyingPayload(_, let downloaded, _) = progress, downloaded > 0 else { return }
        if seen.withLock({ $0 += 1; return $0 }) == 3 {
          withUnsafeCurrentTask { $0?.cancel() }
        }
      }
    }
    await #expect(throws: CancellationError.self) { _ = try await task.value }
    let checkpoint = try RemoteInstallCheckpoint.load(from: output + ".resume.json")
    #expect(!checkpoint.completedRanges.isEmpty)

    let result = try await RemoteStreamingRepacker(
      options: remoteOptions(outputDir: output, session: fakeHFSession(), resume: true)
    ).run()
    #expect(result.reusedBytes > 0)
    #expect(result.downloadedThisRunBytes < result.remoteBytesToDownload)
    let verify = try VerifiedInstallTool.run(
      options: VerifyInstallOptions(inputGTurbo: output))
    #expect(verify.unexpectedEntries.isEmpty)
  }
}

/// Raw bytes of every tensor in a single-shard synthetic snapshot.
private func shardTensors(_ path: String) throws -> [String: Data] {
  let data = try Data(contentsOf: URL(fileURLWithPath: path))
  let headerSize = Int(data.prefix(8).withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) })
  let header = try JSONSerialization.jsonObject(with: data.subdata(in: 8..<(8 + headerSize)))
    as! [String: Any]
  var tensors: [String: Data] = [:]
  for (name, value) in header {
    guard let entry = value as? [String: Any],
          let offsets = entry["data_offsets"] as? [Int] else { continue }
    tensors[name] = data.subdata(in: (8 + headerSize + offsets[0])..<(8 + headerSize + offsets[1]))
  }
  return tensors
}

private func jsonObject(_ root: String, _ relative: String) throws -> [String: Any] {
  let data = try Data(contentsOf: URL(fileURLWithPath:
    (root as NSString).appendingPathComponent(relative)))
  return try JSONSerialization.jsonObject(with: data) as! [String: Any]
}
