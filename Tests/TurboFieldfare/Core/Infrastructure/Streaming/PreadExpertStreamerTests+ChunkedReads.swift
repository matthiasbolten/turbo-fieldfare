import Darwin
import Foundation
import Metal
import Testing

@testable import TurboFieldfare

extension PreadExpertStreamerTests {
  /// Every byte depends on its position, so a piece read from or written to
  /// the wrong offset inside an expert shows up.
  static func positionByte(expert: Int, index: Int) -> UInt8 {
    UInt8(truncatingIfNeeded: expert &* 131 &+ index &* 7 &+ (index >> 9))
  }

  @Test(arguments: [1, 2, 4, 5, 64])
  func chunkedMissReadsMatchFileBytes(chunkPages: Int) throws {
    let pages = 5
    let stride = pages * Self.pageSize
    let experts = 4
    let header = Self.pageSize
    var bytes = [UInt8](repeating: 0, count: header + experts * stride)
    for e in 0..<experts {
      for i in 0..<stride { bytes[header + e * stride + i] = Self.positionByte(expert: e, index: i) }
    }
    let url = FileManager.default.temporaryDirectory
      .appendingPathComponent("pread-chunked-\(UUID().uuidString).bin")
    try Data(bytes).write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }

    let layout = StreamLayout(path: url.path, streamOffset: UInt64(header),
                              streamSize: UInt64(experts * stride), expertsPerLayer: experts,
                              expertStride: UInt64(stride))
    let streamer = try PreadExpertStreamer(
      layout: layout, device: try MetalContext().device, slotCount: 3,
      missReadChunkBytes: chunkPages * Self.pageSize)
    #expect(streamer.missReadChunkBytes == min(chunkPages, pages) * Self.pageSize)

    for request in [[3, 0, 2], [1, 3], [2, 1, 0]] {
      let results = try streamer.loadExpertsCached(experts: request)
      for (index, result) in results.enumerated() {
        let got = Self.bytes(of: result.buffer, offset: result.offset, count: stride)
        let want = (0..<stride).map { Self.positionByte(expert: request[index], index: $0) }
        #expect(got == want, "expert \(request[index]) with \(chunkPages)-page pieces")
      }
    }
  }

  @Test func chunkSizeRoundsUpToPages() throws {
    let url = try Self.writeSyntheticLayer()
    defer { try? FileManager.default.removeItem(at: url) }
    let device = try MetalContext().device
    let streamer = try PreadExpertStreamer(
      layout: Self.makeLayout(path: url.path), device: device, slotCount: 2,
      missReadChunkBytes: 100)
    #expect(streamer.missReadChunkBytes == Self.pageSize)
    let whole = try PreadExpertStreamer(
      layout: Self.makeLayout(path: url.path), device: device, slotCount: 2)
    #expect(whole.missReadChunkBytes == Self.expertStride)
  }
}
