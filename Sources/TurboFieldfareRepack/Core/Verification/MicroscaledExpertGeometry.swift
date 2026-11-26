/// Byte geometry of a microscaled (NVFP4 / MXFP8) Inkling expert blob as the
/// GPU kernels read it: exact sub-tensor sizes for hidden size `d` and expert
/// intermediate size `f`, aligned and disjoint ranges inside the stride, and
/// offsets that fit the kernels' 32-bit offset type. The same rules run in
/// `verify-install` and at load time.
enum MicroscaledExpertGeometry {
    struct Requirement: Equatable {
        let size: UInt64
        let alignment: UInt64
    }

    /// Required roles with their exact sizes, or nil for an unknown mode.
    static func requirements(mode: String, d: Int, f: Int) -> [String: Requirement]? {
        let d = UInt64(d), f = UInt64(f)
        switch mode {
        case "nvfp4":
            return [
                "gate_up": Requirement(size: 2 * f * d / 2, alignment: 8),
                "gate_up_scales": Requirement(size: 2 * f * d / 16, alignment: 1),
                "gate_up_global_scale": Requirement(size: 4, alignment: 4),
                "down": Requirement(size: d * f / 2, alignment: 8),
                "down_scales": Requirement(size: d * f / 16, alignment: 1),
                "down_global_scale": Requirement(size: 4, alignment: 4),
            ]
        case "mxfp8":
            return [
                "gate_up": Requirement(size: 2 * f * d, alignment: 8),
                "gate_up_scales": Requirement(size: 2 * f * d / 32, alignment: 1),
                "down": Requirement(size: d * f, alignment: 8),
                "down_scales": Requirement(size: d * f / 32, alignment: 1),
            ]
        default:
            return nil
        }
    }

    /// Nil when `roles` match the kernels' reads, else what is wrong.
    static func problem(mode: String, d: Int, f: Int, stride: UInt64,
                        roles: [String: (offset: UInt64, size: UInt64)]) -> String? {
        let group = mode == "nvfp4" ? 16 : 32
        // Bounded so the size products below cannot overflow.
        guard d > 0, f > 0, d <= 1 << 20, f <= 1 << 20, d % group == 0, f % group == 0 else {
            return "hidden size \(d) and expert size \(f) must be multiples of \(group) for \(mode)"
        }
        guard let required = requirements(mode: mode, d: d, f: f) else {
            return "unsupported expert format \(mode)"
        }
        // Exactly the roles the format has: an extra one (an NVFP4 global
        // scale in an MXFP8 layer) would still be read as an offset.
        if let extra = Set(roles.keys).subtracting(required.keys).sorted().first {
            return "unexpected sub-tensor \(extra) for \(mode)"
        }
        var ranges: [(role: String, start: UInt64, end: UInt64)] = []
        for (role, need) in required.sorted(by: { $0.key < $1.key }) {
            guard let entry = roles[role] else { return "missing \(role)" }
            guard entry.size == need.size else {
                return "\(role) has \(entry.size) bytes, the kernels read \(need.size)"
            }
            guard entry.offset % need.alignment == 0 else {
                return "\(role) offset \(entry.offset) is not \(need.alignment)-byte aligned"
            }
            let (end, overflow) = entry.offset.addingReportingOverflow(entry.size)
            guard !overflow, end <= stride, end <= UInt64(UInt32.max) else {
                return "\(role) [\(entry.offset), +\(entry.size)) exceeds the expert stride \(stride)"
            }
            ranges.append((role, entry.offset, end))
        }
        ranges.sort { $0.start < $1.start }
        for (a, b) in zip(ranges, ranges.dropFirst()) where b.start < a.end {
            return "\(a.role) and \(b.role) overlap"
        }
        return nil
    }
}
