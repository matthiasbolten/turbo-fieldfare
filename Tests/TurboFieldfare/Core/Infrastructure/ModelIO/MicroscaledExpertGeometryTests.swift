import Foundation
import Testing
@testable import TurboFieldfare

/// Expert sub-tensors must match the kernels' reads exactly; layouts whose
/// ranges merely fit inside the stride are rejected.
@Suite struct MicroscaledExpertGeometryTests {
    static let d = 64, f = 32

    /// The installer's layout: 64-byte aligned, back to back.
    static func installerRoles(_ mode: String) -> [String: (offset: UInt64, size: UInt64)] {
        let need = MicroscaledExpertGeometry.requirements(mode: mode, d: d, f: f)!
        var roles: [String: (offset: UInt64, size: UInt64)] = [:]
        var cursor: UInt64 = 0
        for role in need.keys.sorted() {
            cursor = (cursor + 63) / 64 * 64
            roles[role] = (cursor, need[role]!.size)
            cursor += need[role]!.size
        }
        return roles
    }

    @Test(arguments: ["nvfp4", "mxfp8"])
    func installerLayoutIsAccepted(mode: String) {
        #expect(MicroscaledExpertGeometry.problem(mode: mode, d: Self.d, f: Self.f, stride: 16_384,
                                                  roles: Self.installerRoles(mode)) == nil)
    }

    @Test(arguments: ["aliased-global-scale", "short-down", "overflow", "misaligned", "outside-stride",
                      "missing", "odd-dims"])
    func unusableLayoutsAreRejected(_ damage: String) {
        var roles = Self.installerRoles("nvfp4")
        var d = Self.d
        switch damage {
        case "aliased-global-scale":
            roles["gate_up_global_scale"] = (roles["gate_up"]!.offset, 4)
        case "short-down":
            roles["down"] = (16_384 - 64, 64)
        case "overflow":
            roles["down"] = (UInt64.max - 8, roles["down"]!.size)
        case "misaligned":
            roles["down_global_scale"] = (roles["down_global_scale"]!.offset + 2, 4)
        case "outside-stride":
            roles["down"] = (16_384 - 8, roles["down"]!.size)
        case "missing":
            roles["down_scales"] = nil
        default:
            d = 72
        }
        #expect(MicroscaledExpertGeometry.problem(mode: "nvfp4", d: d, f: Self.f, stride: 16_384,
                                                  roles: roles) != nil, "\(damage)")
    }

    @Test func anExtraRoleIsRejected() {
        var roles = Self.installerRoles("mxfp8")
        roles["gate_up_global_scale"] = (UInt64(UInt32.max) + 64, 4)
        #expect(MicroscaledExpertGeometry.problem(mode: "mxfp8", d: Self.d, f: Self.f, stride: 16_384,
                                                  roles: roles) != nil)
        #expect(MicroscaledExpertGeometry.problem(mode: "nvfp4", d: 1 << 40, f: 1 << 40, stride: 16_384,
                                                  roles: Self.installerRoles("nvfp4")) != nil)
    }

    /// Two logical experts on one blob, or malformed counts, fail with an
    /// error instead of sharing weights or trapping.
    @Test(arguments: ["shared-slot", "negative-count", "short-blob"])
    func layoutReaderRejectsInconsistentExpertBlobs(_ damage: String) throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("inkling-blobs-\(UUID().uuidString)", isDirectory: true)
        let packed = dir.appendingPathComponent("packed_experts", isDirectory: true)
        try FileManager.default.createDirectory(at: packed, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let stride = 16_384
        let experts: [[String: Any]] = (0..<2).map { e in
            ["expert": e, "offset": damage == "shared-slot" ? 0 : e * stride,
             "size": damage == "short-blob" && e == 1 ? stride / 2 : stride,
             "tensors": ["down": ["offset": 0, "size": 16, "dtype": "U32", "shape": [4, 4]]]]
        }
        let root: [String: Any] = [
            "expertStride": stride, "numLayers": 1,
            "expertsPerLayer": damage == "negative-count" ? -1 : 2,
            "layers": [["layer": 0, "file": "layer_00.bin", "experts": experts]],
        ]
        try JSONSerialization.data(withJSONObject: root).write(to: packed.appendingPathComponent("layout.json"))
        #expect(throws: ModelError.self) { _ = try PackedExpertsLayoutReader.load(directoryURL: dir) }
    }

    @Test func layoutReaderRejectsALayerWithoutExperts() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("inkling-empty-\(UUID().uuidString)", isDirectory: true)
        let packed = dir.appendingPathComponent("packed_experts", isDirectory: true)
        try FileManager.default.createDirectory(at: packed, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let root: [String: Any] = [
            "expertStride": 16_384, "numLayers": 1, "expertsPerLayer": 0,
            "layers": [["layer": 0, "file": "layer_00.bin", "experts": [[String: Any]](),
                        "quant": ["mode": "nvfp4", "bits": 4, "groupSize": 16]]],
        ]
        try JSONSerialization.data(withJSONObject: root).write(to: packed.appendingPathComponent("layout.json"))
        #expect(throws: ModelError.self) { _ = try PackedExpertsLayoutReader.load(directoryURL: dir) }
    }
}
