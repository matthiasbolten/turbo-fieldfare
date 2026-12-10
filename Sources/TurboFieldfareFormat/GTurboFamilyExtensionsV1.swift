import Foundation

/// A JSON value the format module carries without interpreting it.
package enum GTurboJSONValueV1: Codable, Equatable, Sendable {
    case bool(Bool)
    case integer(Int64)
    case number(Double)
    case string(String)
    case array([GTurboJSONValueV1])
    case object([String: GTurboJSONValueV1])

    package init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let value = try? container.decode(Bool.self) { self = .bool(value) }
        else if let value = try? container.decode(Int64.self) { self = .integer(value) }
        else if let value = try? container.decode(Double.self) { self = .number(value) }
        else if let value = try? container.decode(String.self) { self = .string(value) }
        else if let value = try? container.decode([GTurboJSONValueV1].self) { self = .array(value) }
        else { self = .object(try container.decode([String: GTurboJSONValueV1].self)) }
    }

    package func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .bool(let value): try container.encode(value)
        case .integer(let value): try container.encode(value)
        case .number(let value): try container.encode(value)
        case .string(let value): try container.encode(value)
        case .array(let value): try container.encode(value)
        case .object(let value): try container.encode(value)
        }
    }

    /// From a `JSONSerialization`-compatible dictionary.
    package init(jsonObject: [String: Any], field: String) throws {
        do {
            self = try JSONDecoder().decode(
                GTurboJSONValueV1.self,
                from: JSONSerialization.data(withJSONObject: jsonObject))
        } catch {
            throw GTurboFormatError.invalid(field: field, reason: "\(error)")
        }
    }

    package func decoded<T: Decodable>(as type: T.Type) throws -> T {
        try JSONDecoder().decode(type, from: JSONEncoder().encode(self))
    }
}

/// One Qwen4 n-gram table in `ple.bin`: `rows` rows of `columns` MLX affine
/// values; row r starts at `weightsOffset + r * weightsSize / rows` (likewise
/// the BF16 scales and biases, one per `groupSize`).
package struct GTurboPLETableV1: Codable, Equatable, Sendable {
    package let table: Int
    package let rows: Int
    package let columns: Int
    package let bits: Int
    package let groupSize: Int
    package let weightsOffset: UInt64
    package let weightsSize: UInt64
    package let scalesOffset: UInt64
    package let scalesSize: UInt64
    package let biasesOffset: UInt64
    package let biasesSize: UInt64

    package init(table: Int, rows: Int, columns: Int, bits: Int, groupSize: Int,
                 weightsOffset: UInt64, weightsSize: UInt64,
                 scalesOffset: UInt64, scalesSize: UInt64,
                 biasesOffset: UInt64, biasesSize: UInt64) {
        self.table = table
        self.rows = rows
        self.columns = columns
        self.bits = bits
        self.groupSize = groupSize
        self.weightsOffset = weightsOffset
        self.weightsSize = weightsSize
        self.scalesOffset = scalesOffset
        self.scalesSize = scalesSize
        self.biasesOffset = biasesOffset
        self.biasesSize = biasesSize
    }
}

/// `manifest.json -> ple` (Qwen4): where each n-gram table lives.
package struct GTurboPLEV1: Codable, Equatable, Sendable {
    package let file: String
    package let layer: Int
    package let size: UInt64
    package let tables: [GTurboPLETableV1]

    package init(file: String, layer: Int, size: UInt64, tables: [GTurboPLETableV1]) {
        self.file = file
        self.layer = layer
        self.size = size
        self.tables = tables
    }
}
