import CoreGraphics
import CryptoKit
import ImageIO
import Foundation
import Metal
import Testing
import UniformTypeIdentifiers
@testable import TurboFieldfare

/// Qwen 3.6 preprocessing against `Fixtures/Qwen36/preprocess-golden.json`
/// (Transformers 5.24.1, torchvision backend): sizes, grids and token counts
/// exactly; normalization and window order bit for bit; the resized bytes of
/// the synthetic patterns and of the PNG files bit for bit; JPEG files
/// within a few levels, and the Display P3 file, which is converted to sRGB
/// here and not by the reference, within a wider bound.
@Suite(.serialized) struct QwenImagePreprocessorTests {
    let device: MTLDevice
    let golden: [[String: Any]]

    init() throws {
        device = try #require(MTLCreateSystemDefaultDevice())
        let dir = try #require(Bundle.module.url(forResource: "Qwen36", withExtension: nil))
        let data = try Data(contentsOf: dir.appendingPathComponent("preprocess-golden.json"))
        let json = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        golden = try #require(json["cases"] as? [[String: Any]])
        try #require(golden.count == 16)
    }

    private func pair(_ value: Any?) throws -> (Int, Int) {
        let v = try #require(value as? [Int])
        try #require(v.count == 2)
        return (v[0], v[1])
    }

    @Test func geometryIsSmartResize() throws {
        var rejected = 0
        for c in golden {
            let name = c["name"] as! String
            let (w, h) = try pair(c["decoded_wh"])
            if let error = c["error"] as? String {
                #expect(error.contains("aspect ratio"), "\(name)")
                #expect(throws: VisionImageError.self, "\(name)") {
                    _ = try QwenImageGeometry(sourceWidth: w, sourceHeight: h)
                }
                rejected += 1
                continue
            }
            let g = try QwenImageGeometry(sourceWidth: w, sourceHeight: h)
            let (rh, rw) = try pair(c["resized_hw"])
            let grid = try #require(c["grid_thw"] as? [Int])
            #expect(g.height == rh && g.width == rw, "\(name): \(g.width)x\(g.height)")
            #expect(g.grid == VisionImageGrid(rows: grid[1] / 2, columns: grid[2] / 2), "\(name)")
            #expect(g.tokenCount == c["image_tokens"] as? Int, "\(name)")
        }
        #expect(rejected == 1)
        // The two sizes where the branch from the original area would differ,
        // and the half steps, named so a changed golden cannot hide them.
        let cases: [(Int, Int, Int, Int)] = [(257, 255, 256, 256), (1026, 1023, 1024, 1024),
                                             (1200, 80, 1216, 64), (80, 1200, 64, 1216),
                                             (8000, 40, 8000, 32), (100, 100, 256, 256)]
        for (w, h, rw, rh) in cases {
            let g = try QwenImageGeometry(sourceWidth: w, sourceHeight: h)
            #expect(g.width == rw && g.height == rh, "\(w)x\(h) → \(g.width)x\(g.height)")
        }
        #expect(throws: VisionImageError.self) { _ = try QwenImageGeometry(sourceWidth: 0, sourceHeight: 10) }
    }

    /// Sizes no file can have fail as invalid metadata instead of trapping.
    @Test func hugeSizesAreRefused() throws {
        for (w, h) in [(4_000_000_000, 4_000_000_000), (Int.max, 1), (1, Int.max), ((1 << 30) + 1, 1 << 29)] {
            #expect(throws: VisionImageError.self, "\(w)x\(h)") {
                _ = try QwenImageGeometry(sourceWidth: w, sourceHeight: h)
            }
        }
        // The largest side accepted still gives a valid size.
        let side = try QwenImageGeometry(sourceWidth: 1 << 30, sourceHeight: 1 << 23)
        #expect(side.tokenCount <= QwenImageGeometry.maximumTokens)
        for (w, h) in [(Int.max - 31, 32), (1 << 40, 1 << 40), (32 * 1_025, 32)] {
            #expect(throws: VisionImageError.self, "\(w)x\(h)") {
                _ = try QwenImageGeometry(storedWidth: w, storedHeight: h)
            }
        }
        #expect(throws: VisionImageError.self) {
            _ = try QwenImagePreprocessor.normalizedPixels(rgb8: [0, 0, 0], width: Int.max, height: 2)
        }
        #expect(throws: VisionImageError.self) {
            _ = try QwenImagePreprocessor.normalizedPixels(rgb8: [0, 0, 0], width: 1 << 62, height: 1)
        }
    }

    @Test func storedImagesKeepTheirSize() throws {
        // 40×8,000 is stored as 32×8,000, aspect ratio 250.
        let g = try QwenImageGeometry(storedWidth: 8_000, storedHeight: 32)
        #expect(!g.resized && g.grid == VisionImageGrid(rows: 1, columns: 250))
        #expect(throws: VisionImageError.self) { _ = try QwenImageGeometry(sourceWidth: 8_000, sourceHeight: 32) }
        for (w, h) in [(33, 64), (64, 0), (1_056, 1_024), (32 * 1_025, 32)] {
            #expect(throws: VisionImageError.self, "\(w)x\(h)") {
                _ = try QwenImageGeometry(storedWidth: w, storedHeight: h)
            }
        }
    }

    @Test func normalizationAndWindowOrderAreExact() throws {
        let c = try #require(golden.first { $0["name"] as? String == "pattern-1024x1024" })
        let rgb = Self.pattern(width: 1_024, height: 1_024)
        #expect(Self.sha256(rgb) == c["rgb_sha256"] as? String)
        let pixels = try QwenImagePreprocessor.normalizedPixels(rgb8: rgb, width: 1_024, height: 1_024)
        #expect(Self.sha256(Self.windowPatches(pixels, width: 1_024, height: 1_024))
                    == c["pixel_values_sha256"] as? String)
        // Every byte value occurs in the pattern; each is (x − 127.5)/127.5.
        for x in 0...255 {
            #expect(QwenImagePreprocessor.byteValues[x] == (Float(x) - 127.5) / 127.5)
        }
    }

    /// The synthetic patterns skip decoding, so the resize itself is
    /// compared bit for bit: the CPU filter and the GPU one.
    @Test(arguments: [false, true])
    func patternsResizeLikeTorchvision(gpu: Bool) throws {
        let context = try MetalContext()
        let resize = gpu ? try VisionResize(context: context) : nil
        let preprocessor = QwenImagePreprocessor(device: device, gpuResize: resize)
        var compared = 0
        for c in golden where (c["name"] as! String).hasPrefix("pattern-") && c["error"] == nil {
            let name = c["name"] as! String
            let (w, h) = try pair(c["decoded_wh"])
            let geometry = try QwenImageGeometry(sourceWidth: w, sourceHeight: h)
            let rgb = Self.pattern(width: w, height: h)
            #expect(Self.sha256(rgb) == c["rgb_sha256"] as? String, "\(name) pattern")
            let rgba = UnsafeMutableRawPointer.allocate(byteCount: w * h * 4, alignment: 64)
            defer { rgba.deallocate() }
            let p = rgba.assumingMemoryBound(to: UInt8.self)
            for i in 0..<(w * h) {
                p[4 * i] = rgb[3 * i]; p[4 * i + 1] = rgb[3 * i + 1]; p[4 * i + 2] = rgb[3 * i + 2]
                p[4 * i + 3] = 255
            }
            let out = try preprocessor.resized(rgba, geometry: geometry, sourceRowBytes: w * 4)
            #expect(out.digest == c["resized_rgb_sha256"] as? String, "\(name) resized")
            let pixels = try QwenImagePreprocessor.normalizedPixels(rgb8: out.rgb8, width: geometry.width,
                                                                    height: geometry.height)
            #expect(Self.sha256(Self.windowPatches(pixels, width: geometry.width, height: geometry.height))
                        == c["pixel_values_sha256"] as? String, "\(name) pixel_values")
            compared += 1
        }
        #expect(compared == 8)
    }

    /// Decoded files: the sizes exactly; the 64×64 RGB samples of the resized
    /// image and the mean of every patch row of `pixel_values` (the
    /// normalized Metal buffer in window order) within a tolerance, since
    /// decoding and the colour conversion depend on the implementation.
    @Test func filesMatchTheReferenceSamples() throws {
        let images = try #require(Bundle.module.url(forResource: "images", withExtension: nil))
        let inkling = try #require(Bundle.module.url(forResource: "Inkling2", withExtension: nil))
        let preprocessor = QwenImagePreprocessor(device: device)
        for c in golden {
            guard let file = c["file"] as? String else { continue }
            let name = c["name"] as! String
            let base = file.hasPrefix("alpha-gradient") ? inkling : images
            let url = base.appendingPathComponent(file)
            let image = try preprocessor.preprocess(fileURL: url)
            let (rh, rw) = try pair(c["resized_hw"])
            #expect(image.geometry.height == rh && image.geometry.width == rw, "\(name)")
            #expect(try preprocessor.geometry(fileURL: url) == image.geometry, "\(name)")
            let encoded = try #require(c["resized_rgb_samples"] as? String)
            let samples = try #require(Data(base64Encoded: encoded))
            try #require(samples.count == 64 * 64 * 3)
            var maxDiff = 0, sum = 0
            for i in 0..<64 { for j in 0..<64 {
                let y = (2 * i + 1) * rh / 128, x = (2 * j + 1) * rw / 128
                for ch in 0..<3 {
                    let ours = Int(image.modelInput.rgb8[(y * rw + x) * 3 + ch])
                    let ref = Int(samples[(i * 64 + j) * 3 + ch])
                    maxDiff = max(maxDiff, abs(ours - ref)); sum += abs(ours - ref)
                }
            } }
            let mean = Double(sum) / Double(64 * 64 * 3)

            let pixels = Array(UnsafeBufferPointer(
                start: image.pixels.contents().bindMemory(to: Float.self, capacity: 3 * rh * rw),
                count: 3 * rh * rw))
            let patches = Self.windowPatches(pixels, width: rw, height: rh)
            let means = try Self.floats(try #require(c["patch_means"] as? String))
            let rowWidth = 3 * 2 * 16 * 16
            try #require(means.count * rowWidth == patches.count, "\(name)")
            var patchMax = 0.0
            for row in means.indices {
                let ours = patches[(row * rowWidth)..<((row + 1) * rowWidth)]
                    .reduce(0.0) { $0 + Double($1) } / Double(rowWidth)
                patchMax = max(patchMax, abs(ours - Double(means[row])))
            }
            print("qwen-preprocess \(name): max \(maxDiff), mean \(String(format: "%.3f", mean)), "
                  + "patch-mean max \(String(format: "%.5f", patchMax)), "
                  + "exact \(image.modelInput.digest == c["resized_rgb_sha256"] as? String)")
            if file.hasSuffix(".png") {
                // Lossless sources: decode, white compositing and resize are
                // Pillow's and torchvision's to the bit, normalization too.
                #expect(image.modelInput.digest == c["resized_rgb_sha256"] as? String, "\(name)")
                #expect(Self.sha256(patches) == c["pixel_values_sha256"] as? String, "\(name) pixel_values")
                #expect(patchMax <= 1e-6, "\(name): patch means \(patchMax)")
            } else if name.contains("display-p3") {
                // Converted to sRGB here, kept as stored by the reference.
                #expect(maxDiff <= 12 && mean <= 2.5, "\(name): max \(maxDiff), mean \(mean)")
                #expect(maxDiff >= 4, "\(name): the colour conversion no longer shows")
                // A patch mean moves by at most 1.5 levels (1 level = 1/127.5).
                #expect(patchMax <= 0.012, "\(name): patch means \(patchMax)")
            } else {
                // JPEG decoders differ by a few levels.
                #expect(maxDiff <= 4 && mean <= 0.25, "\(name): max \(maxDiff), mean \(mean)")
                // No patch mean moves by even 0.4 levels.
                #expect(patchMax <= 0.003, "\(name): patch means \(patchMax)")
            }
        }
    }

    /// A deliberate deviation shared with Inkling: 16-bit grayscale keeps its
    /// high byte. Pillow clips such samples to 255, so mid gray (0x8080)
    /// would be white there; here it stays mid gray.
    @Test func sixteenBitGrayKeepsItsHighByte() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("qwen-gray16-\(UUID()).png")
        defer { try? FileManager.default.removeItem(at: url) }
        let data = Data([0x80, 0x80]) as CFData
        let image = try #require(CGImage(
            width: 1, height: 1, bitsPerComponent: 16, bitsPerPixel: 16, bytesPerRow: 2,
            space: CGColorSpace(name: CGColorSpace.genericGrayGamma2_2)!,
            bitmapInfo: CGBitmapInfo.byteOrder16Big, provider: CGDataProvider(data: data)!,
            decode: nil, shouldInterpolate: false, intent: .defaultIntent))
        let destination = try #require(CGImageDestinationCreateWithURL(
            url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        try #require(CGImageDestinationFinalize(destination))

        let result = try QwenImagePreprocessor(device: device).preprocess(fileURL: url)
        #expect(result.metadata.bitsPerComponent == 16)
        #expect(result.geometry.width == 256 && result.geometry.height == 256)
        let values = Set(result.modelInput.rgb8)
        #expect(values.allSatisfy { (118...138).contains($0) }, "\(values.sorted())")
    }

    @Test func compositeOnWhiteIsPillowsFormula() {
        // ImagingAlphaComposite with a general destination, here opaque white.
        func pillow(_ v: Int, _ a: Int) -> Int {
            if a == 0 { return 255 }
            let blend = 255 * (255 - a)
            let outa255 = a * 255 + blend
            let coef1 = a * 255 * 255 * 128 / outa255
            let coef2 = 255 * 128 - coef1
            let tmp = v * coef1 + 255 * coef2 + (0x80 << 7)
            return (((tmp >> 8) + tmp) >> 8) >> 7
        }
        for a in 0...255 { for v in 0...255 {
            #expect(Int(QwenImagePreprocessor.compositeOnWhite(UInt8(v), alpha: UInt8(a))) == pillow(v, a))
        } }
        #expect(QwenImagePreprocessor.compositeOnWhite(0, alpha: 0) == 255)
        #expect(QwenImagePreprocessor.compositeOnWhite(17, alpha: 255) == 17)
    }

    // MARK: Helpers

    /// `(7x + 13y + 101c) mod 256`, (H, W, 3).
    static func pattern(width: Int, height: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: width * height * 3)
        for y in 0..<height { for x in 0..<width { for c in 0..<3 {
            out[(y * width + x) * 3 + c] = UInt8((7 * x + 13 * y + 101 * c) % 256)
        } } }
        return out
    }

    /// `pixel_values` as the processor lays them out: patches of 16 in 2×2
    /// window order, each (C, T = 2, 16, 16) with the frame repeated.
    /// Little-endian float32 values from base64.
    static func floats(_ base64: String) throws -> [Float] {
        let data = try #require(Data(base64Encoded: base64))
        try #require(data.count % 4 == 0)
        return stride(from: 0, to: data.count, by: 4).map { i in
            Float(bitPattern: UInt32(data[i]) | UInt32(data[i + 1]) << 8
                  | UInt32(data[i + 2]) << 16 | UInt32(data[i + 3]) << 24)
        }
    }

    static func windowPatches(_ chw: [Float], width: Int, height: Int) -> [Float] {
        let gh = height / 16, gw = width / 16, plane = width * height
        var out: [Float] = []
        out.reserveCapacity(chw.count * 2)
        for n in 0..<(gh * gw) {
            let (r, c) = qwenWindowPosition(n, gridW: gw, merge: 2)
            for ch in 0..<3 { for _ in 0..<2 { for py in 0..<16 { for px in 0..<16 {
                out.append(chw[ch * plane + (r * 16 + py) * width + c * 16 + px])
            } } } }
        }
        return out
    }

    static func sha256<T>(_ values: [T]) -> String {
        values.withUnsafeBytes { SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined() }
    }
}
