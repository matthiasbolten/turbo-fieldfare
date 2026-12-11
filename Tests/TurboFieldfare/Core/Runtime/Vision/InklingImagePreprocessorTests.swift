import CoreGraphics
import CryptoKit
import ImageIO
import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// Inkling 2 preprocessing against `preprocess-golden.json` (mlx-lm
/// `inkling2/processor.py`): composited RGB and normalized pixels, both by
/// SHA-256, plus the geometry and the token limit.
@Suite struct InklingImagePreprocessorTests {
    struct Case: Decodable {
        let file: String
        let width: Int
        let height: Int
        let tokens: Int
        let padded_chw: [Int]
        let rgb_sha256: String
        let pixels_sha256: String
        let spots: [String: [Float]]
    }
    struct Golden: Decodable { let cases: [Case] }

    static func fixtures() throws -> (golden: Golden, inkling: URL, images: URL) {
        let inkling = try #require(Bundle.module.url(forResource: "Inkling2", withExtension: nil))
        let images = try #require(Bundle.module.url(forResource: "images", withExtension: nil))
        let data = try Data(contentsOf: inkling.appendingPathComponent("preprocess-golden.json"))
        return (try JSONDecoder().decode(Golden.self, from: data), inkling, images)
    }

    static func sha256(_ bytes: UnsafeRawBufferPointer) -> String {
        SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    }

    @Test func matchesTheReferenceOnEveryGoldenImage() throws {
        let (golden, inkling, images) = try Self.fixtures()
        let device = try #require(MTLCreateSystemDefaultDevice())
        let preprocessor = InklingImagePreprocessor(device: device)
        #expect(golden.cases.count == 6)
        for c in golden.cases {
            let url = c.file.hasPrefix("alpha-") ? inkling.appendingPathComponent(c.file)
                : images.appendingPathComponent(c.file)
            let image = try preprocessor.preprocess(fileURL: url)
            let g = image.geometry
            #expect(!g.resized)
            let shape: [Int] = [g.width, g.height, g.tokenCount]
            let padded: [Int] = [3, g.paddedHeight, g.paddedWidth]
            #expect(shape == [c.width, c.height, c.tokens], "\(c.file)")
            #expect(padded == c.padded_chw, "\(c.file)")
            #expect(image.modelInput.digest == c.rgb_sha256, "\(c.file): composited RGB differs")
            let count = 3 * g.paddedHeight * g.paddedWidth
            let pixels = UnsafeRawBufferPointer(start: image.pixels.contents(), count: count * 4)
            #expect(Self.sha256(pixels) == c.pixels_sha256, "\(c.file): normalized pixels differ")
            let floats = image.pixels.contents().bindMemory(to: Float.self, capacity: count)
            let plane = g.paddedHeight * g.paddedWidth
            for (key, want) in c.spots {
                let (y, x): (Int, Int)
                if key == "padding" {
                    (y, x) = (g.paddedHeight - 1, g.paddedWidth - 1)
                } else {
                    let parts = key.split(separator: ",").map { Int($0)! }
                    (y, x) = (parts[0], parts[1])
                }
                let got = (0..<3).map { floats[$0 * plane + y * g.paddedWidth + x] }
                #expect(got == want, "\(c.file) spot \(key)")
            }
        }
    }

    /// Pillow's conversion to straight 8-bit RGBA, value by value: the high
    /// byte of 16-bit channels, truncating division for premultiplied 8-bit.
    @Test func convertsAlphaLikePillow() {
        typealias Conversion = InklingImagePreprocessor.AlphaConversion
        let sixteen = Conversion(sixteenBit: true, premultipliedSource: false)
        let alpha16 = 642.0 / 65535
        let straight16: [UInt8] = [65535, 32768, 12345].map {
            sixteen.straight(premultiplied: Double($0) / 65535 * alpha16, alpha: alpha16)
        }
        #expect(straight16 == [255, 128, 48])
        #expect(sixteen.quantize(alpha16) == 2)
        #expect(sixteen.quantize(65280.0 / 65535) == 255)
        #expect(sixteen.quantize(40000.0 / 65535) == 156)

        let associated = Conversion(sixteenBit: false, premultipliedSource: true)
        let alpha8 = 52.0 / 255
        let fromStored: [UInt8] = [200, 26, 9].map {
            associated.straight(premultiplied: Double($0) / 255, alpha: alpha8)
        }
        #expect(fromStored == [255, 127, 44])
        #expect(associated.straight(premultiplied: 0, alpha: 0) == 0)

        let straight8 = Conversion(sixteenBit: false, premultipliedSource: false)
        #expect(straight8.straight(premultiplied: 26.0 / 255 * alpha8, alpha: alpha8) == 26)
    }

    @Test(arguments: [
        (1_280, 1_280, 1_280, 1_280, 1_024),      // exactly 32 × 32 blocks: kept
        (1_281, 1_280, 1_280, 1_279, 1_024),      // one column over: scaled down
        (4_000, 3_000, 1_441, 1_080, 999),        // 37 × 27, the most a 4:3 image gets
        (3_000, 4_000, 1_080, 1_441, 999),
        (8_000, 100, 8_000, 100, 600),            // 200 × 3 blocks fits as it is
        (50_000, 40, 40_960, 32, 1_024),
    ])
    func limitsTheTokenCount(_ w: Int, _ h: Int, _ wantW: Int, _ wantH: Int, _ wantTokens: Int) throws {
        let g = try InklingImageGeometry(sourceWidth: w, sourceHeight: h)
        #expect(g.tokenCount <= 1_024)
        let got: [Int] = [g.width, g.height, g.tokenCount]
        #expect(got == [wantW, wantH, wantTokens])
        // Aspect ratio kept: the shorter side is the scaled one rounded down.
        let shortFromLong = w >= h ? Double(g.width) * Double(h) / Double(w) - Double(g.height)
            : Double(g.height) * Double(w) / Double(h) - Double(g.width)
        #expect(shortFromLong >= -1 && shortFromLong < 1)
    }

    /// The orientation is applied here, not by ImageIO: every EXIF case must
    /// give the pixels ImageIO's own oriented decode gives (opaque JPEGs, so
    /// the checkerboard plays no part).
    @Test(arguments: 1...8)
    func appliesTheExifOrientationLikeImageIO(_ orientation: Int) throws {
        let (_, _, images) = try Self.fixtures()
        let url = images.appendingPathComponent("natural-exif-\(orientation).jpg")
        let device = try #require(MTLCreateSystemDefaultDevice())
        let image = try InklingImagePreprocessor(device: device).preprocess(fileURL: url)
        #expect(image.metadata.orientation == orientation)
        let source = try #require(CGImageSourceCreateWithURL(url as CFURL, nil))
        let oriented = try #require(CGImageSourceCreateThumbnailAtIndex(source, 0, [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: max(image.metadata.encodedWidth,
                                                     image.metadata.encodedHeight),
        ] as CFDictionary))
        let w = oriented.width, h = oriented.height
        #expect(w == image.modelInput.width && h == image.modelInput.height)
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        rgba.withUnsafeMutableBytes { raw in
            let context = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                    bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
            context.draw(oriented, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        let rgb = (0..<(w * h)).flatMap { rgba[($0 * 4)..<($0 * 4 + 3)] }
        let differing = zip(rgb, image.modelInput.rgb8).filter { $0 != $1 }.count
        #expect(differing == 0, "\(differing) of \(rgb.count) bytes differ")
    }

    @Test func aLowerLimitScalesTheImageDown() throws {
        let (golden, _, images) = try Self.fixtures()
        let device = try #require(MTLCreateSystemDefaultDevice())
        let c = try #require(golden.cases.first { $0.file == "natural-square.png" })
        let preprocessor = InklingImagePreprocessor(device: device, maximumTokens: 100)
        let image = try preprocessor.preprocess(fileURL: images.appendingPathComponent(c.file))
        #expect(image.geometry.resized)
        #expect(image.geometry.tokenCount <= 100)
        #expect(image.modelInput.width == image.geometry.width)
        #expect(try preprocessor.geometry(fileURL: images.appendingPathComponent(c.file)) == image.geometry)
    }

    @Test func normalizationIsTheReferencesFloat32Arithmetic() throws {
        let values = try InklingImagePreprocessor.normalizedPixels(
            rgb8: [0, 128, 255], width: 1, height: 1, paddedWidth: 2, paddedHeight: 1)
        let inv = Float(1) / Float(255)
        func reference(_ x: Float) -> Float { (x * inv - 0.5) / 0.5 }
        let want: [Float] = [0, -1, 128, -1, 255, -1].map(reference)
        #expect(values == want)
    }
}
