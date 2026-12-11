import CoreGraphics
import CryptoKit
import Foundation
import ImageIO
import Metal

/// Image geometry of Inkling 2: one image token per 40×40 block (20-pixel
/// patches merged 2×2), with the image padded right and bottom to whole
/// blocks. The reference never resizes; here an image whose block grid would
/// exceed `maximumTokens` is first scaled down, aspect ratio kept, to the
/// largest size that fits.
public struct InklingImageGeometry: Sendable, Equatable {
    public static let blockSize = 40
    public static let defaultMaximumTokens = 1_024

    public let sourceWidth: Int
    public let sourceHeight: Int
    /// Size after the optional downscale; the pixels the tower sees.
    public let width: Int
    public let height: Int
    public var resized: Bool { width != sourceWidth || height != sourceHeight }
    public var blockColumns: Int { Self.blocks(width) }
    public var blockRows: Int { Self.blocks(height) }
    public var paddedWidth: Int { blockColumns * Self.blockSize }
    public var paddedHeight: Int { blockRows * Self.blockSize }
    public var tokenCount: Int { blockColumns * blockRows }

    public static func tokenCount(width: Int, height: Int) -> Int { blocks(width) * blocks(height) }

    public init(sourceWidth: Int, sourceHeight: Int,
                maximumTokens: Int = defaultMaximumTokens) throws {
        guard sourceWidth > 0, sourceHeight > 0 else {
            throw VisionImageError.invalidMetadata("image has no pixels")
        }
        guard maximumTokens >= 1 else {
            throw VisionImageError.invalidMetadata("the image token limit must be positive")
        }
        self.sourceWidth = sourceWidth
        self.sourceHeight = sourceHeight
        if Self.tokenCount(width: sourceWidth, height: sourceHeight) <= maximumTokens {
            width = sourceWidth
            height = sourceHeight
            return
        }
        // The largest scale whose rounded-down size still fits. The token
        // count only grows with the scale, so a bisection finds it.
        func size(_ scale: Double) -> (Int, Int) {
            (max(1, Int((Double(sourceWidth) * scale).rounded(.down))),
             max(1, Int((Double(sourceHeight) * scale).rounded(.down))))
        }
        var fits = 0.0, exceeds = 1.0
        for _ in 0..<64 {
            let mid = (fits + exceeds) / 2
            let (w, h) = size(mid)
            if Self.tokenCount(width: w, height: h) <= maximumTokens { fits = mid } else { exceeds = mid }
        }
        (width, height) = size(fits)
    }

    private static func blocks(_ pixels: Int) -> Int { (pixels + blockSize - 1) / blockSize }
}

/// The tower's input for one image.
public struct InklingPreprocessedImage {
    /// Normalized float32 pixels, channel-major (3 × paddedHeight × paddedWidth).
    public let pixels: MTLBuffer
    public let geometry: InklingImageGeometry
    public let metadata: VisionImageMetadata
    /// The composited (and, above the limit, downscaled) RGB the pixels were
    /// normalized from, before padding.
    public let modelInput: VisionModelInputPixels
    public let wallNanoseconds: UInt64
}

/// Preprocessing of Inkling 2 (mlx-lm `inkling2/processor.py`):
///
/// - transparent pixels are put on a gray checkerboard (8-pixel tiles, 204
///   where `x/8 + y/8` is even, else 153) as `(rgb·a + bg·(255−a) + 127) / 255`
///   in integers;
/// - the image is padded right and bottom to whole 40-pixel blocks with the
///   value −1 on the 0–255 scale;
/// - `x · float32(1/255)`, then `(x − 0.5) / 0.5`, in float32.
///
/// Unlike the reference it honours the EXIF orientation, converts to sRGB, and
/// scales images above the token limit down (see `InklingImageGeometry`).
public final class InklingImagePreprocessor {
    public static let paddingValue: Float = -1
    private static let checkerTile = 8
    private static let checkerEven = 204
    private static let checkerOdd = 153

    private let device: MTLDevice
    private let metadataReader: ImageMetadataReader
    private let maximumTokens: Int
    private let gpuResize: VisionResize?

    public init(device: MTLDevice,
                limits: VisionImageLimits = VisionImageLimits(),
                maximumTokens: Int = InklingImageGeometry.defaultMaximumTokens,
                gpuResize: VisionResize? = nil) {
        self.device = device
        self.metadataReader = ImageMetadataReader(limits: limits)
        self.maximumTokens = maximumTokens
        self.gpuResize = gpuResize
    }

    /// The geometry from the file's headers alone, for admission.
    public func geometry(fileURL: URL) throws -> InklingImageGeometry {
        let opened = try VisionImageSource(fileURL: fileURL)
            .open(maximumEncodedBytes: metadataReader.limits.maximumEncodedBytes)
        let metadata = try metadataReader.read(opened: opened, verifyStreamCompleteness: false)
        return try InklingImageGeometry(sourceWidth: metadata.orientedWidth,
                                        sourceHeight: metadata.orientedHeight,
                                        maximumTokens: maximumTokens)
    }

    public func preprocess(fileURL: URL) throws -> InklingPreprocessedImage {
        let started = ContinuousClock.now
        let opened = try VisionImageSource(fileURL: fileURL)
            .open(maximumEncodedBytes: metadataReader.limits.maximumEncodedBytes)
        let metadata = try metadataReader.read(opened: opened)
        let geometry = try InklingImageGeometry(sourceWidth: metadata.orientedWidth,
                                                sourceHeight: metadata.orientedHeight,
                                                maximumTokens: maximumTokens)
        // The full decode, not a thumbnail: ImageIO hands thumbnails over with
        // premultiplied alpha, which loses the straight colour the reference
        // composites from. The orientation is applied below instead.
        guard let decoded = CGImageSourceCreateImageAtIndex(opened.source, 0, [
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceShouldAllowFloat: false,
        ] as CFDictionary) else {
            throw VisionImageError.decodeFailed
        }
        guard decoded.width == metadata.encodedWidth, decoded.height == metadata.encodedHeight else {
            throw VisionImageError.invalidMetadata(
                "decoded \(decoded.width)x\(decoded.height), headers say "
                    + "\(metadata.encodedWidth)x\(metadata.encodedHeight)")
        }
        let straight = try Self.straightRGBA(decoded)
        defer { straight.deallocate() }
        let sourceRowBytes = try multiply(geometry.sourceWidth, 4)
        let composited = try Self.orientAndComposite(
            straight, width: decoded.width, height: decoded.height,
            orientation: metadata.orientation, rowBytes: sourceRowBytes)
        defer { composited.deallocate() }

        let rowBytes = try multiply(geometry.width, 4)
        var resizedRGBA: UnsafeMutableRawPointer?
        defer { resizedRGBA?.deallocate() }
        let rgba: UnsafeRawPointer
        if geometry.resized {
            let target = UnsafeMutableRawPointer.allocate(
                byteCount: try multiply(rowBytes, geometry.height), alignment: 64)
            resizedRGBA = target
            if let gpuResize {
                try gpuResize.resize(source: composited, sourceWidth: geometry.sourceWidth,
                                     sourceHeight: geometry.sourceHeight, sourceRowBytes: sourceRowBytes,
                                     destination: target, destinationWidth: geometry.width,
                                     destinationHeight: geometry.height, destinationRowBytes: rowBytes)
            } else {
                _ = TorchBicubicResize.resize(
                    source: composited.assumingMemoryBound(to: UInt8.self),
                    sourceWidth: geometry.sourceWidth, sourceHeight: geometry.sourceHeight,
                    sourceRowBytes: sourceRowBytes,
                    destination: target.assumingMemoryBound(to: UInt8.self),
                    destinationWidth: geometry.width, destinationHeight: geometry.height,
                    destinationRowBytes: rowBytes)
            }
            rgba = UnsafeRawPointer(target)
        } else {
            rgba = UnsafeRawPointer(composited)
        }
        let modelInput = Gemma4ImagePreprocessor.modelInputPixels(
            rgba: rgba.assumingMemoryBound(to: UInt8.self), rowBytes: rowBytes,
            width: geometry.width, height: geometry.height)
        let pixels = try normalized(rgb8: modelInput.rgb8, geometry: geometry)
        let elapsed = started.duration(to: .now).components
        return InklingPreprocessedImage(
            pixels: pixels, geometry: geometry, metadata: metadata, modelInput: modelInput,
            wallNanoseconds: UInt64(max(0, elapsed.seconds)) * 1_000_000_000
                + UInt64(max(0, elapsed.attoseconds / 1_000_000_000)))
    }

    /// Normalized, padded, channel-major float32 pixels from tightly packed
    /// RGB bytes of `geometry.width × geometry.height`.
    public func normalized(rgb8: [UInt8], geometry: InklingImageGeometry) throws -> MTLBuffer {
        let values = try Self.normalizedPixels(rgb8: rgb8, width: geometry.width, height: geometry.height,
                                               paddedWidth: geometry.paddedWidth,
                                               paddedHeight: geometry.paddedHeight)
        guard let buffer = values.withUnsafeBytes({
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        }) else { throw VisionImageError.allocationFailed }
        return buffer
    }

    static func normalizedPixels(rgb8: [UInt8], width: Int, height: Int,
                                 paddedWidth: Int, paddedHeight: Int) throws -> [Float] {
        guard rgb8.count == width * height * 3, paddedWidth >= width, paddedHeight >= height else {
            throw VisionImageError.invalidMetadata("pixel buffer does not match its geometry")
        }
        // The reference's arithmetic, step by step in float32.
        let inverse = Float(1) / Float(255)
        func normalize(_ x: Float) -> Float { (x * inverse - 0.5) / 0.5 }
        let byValue = (0...255).map { normalize(Float($0)) }
        let padding = normalize(paddingValue)
        let plane = paddedWidth * paddedHeight
        var out = [Float](repeating: padding, count: 3 * plane)
        out.withUnsafeMutableBufferPointer { o in
            rgb8.withUnsafeBufferPointer { p in
                for y in 0..<height {
                    for x in 0..<width {
                        let i = (y * width + x) * 3
                        let j = y * paddedWidth + x
                        o[j] = byValue[Int(p[i])]
                        o[plane + j] = byValue[Int(p[i + 1])]
                        o[2 * plane + j] = byValue[Int(p[i + 2])]
                    }
                }
            }
        }
        return out
    }

    /// How Pillow turns a decoded pixel into straight 8-bit RGBA, which the
    /// reference's `convert("RGBA")` does before compositing:
    ///
    /// - 16-bit channels keep their high byte, colour and alpha each on its own;
    /// - stored premultiplied (associated) 8-bit colour is divided by alpha with
    ///   truncation, `min(255, c·255 / a)`, and is 0 where alpha is 0;
    /// - straight 8-bit values pass unchanged.
    ///
    /// The colour arrives premultiplied by the float alpha of the drawing
    /// surface, so the straight value is recovered by dividing by that alpha,
    /// never by a rounded one. 16-bit grayscale also keeps its high byte; Pillow
    /// clips it to 255 instead, which would turn most such images white.
    struct AlphaConversion {
        let sixteenBit: Bool
        let premultipliedSource: Bool

        init(_ image: CGImage) {
            self.init(sixteenBit: image.bitsPerComponent == 16,
                      premultipliedSource: image.alphaInfo == .premultipliedLast
                          || image.alphaInfo == .premultipliedFirst)
        }

        init(sixteenBit: Bool, premultipliedSource: Bool) {
            self.sixteenBit = sixteenBit
            self.premultipliedSource = premultipliedSource
        }

        /// An 8-bit value from a straight value in 0...1.
        func quantize(_ value: Double) -> UInt8 {
            sixteenBit ? UInt8(Int((value * 65535).rounded()) >> 8) : UInt8(Int((value * 255).rounded()))
        }

        /// The straight 8-bit colour of a channel that is premultiplied by `alpha`.
        func straight(premultiplied value: Double, alpha: Double) -> UInt8 {
            guard alpha > 0 else { return 0 }
            if premultipliedSource, !sixteenBit {
                let stored = Int((value * 255).rounded())
                let storedAlpha = Int((alpha * 255).rounded())
                return storedAlpha == 0 ? 0 : UInt8(min(255, stored * 255 / storedAlpha))
            }
            return quantize(min(1, value / alpha))
        }
    }

    /// Straight (not premultiplied) 8-bit RGBA of `image` in sRGB, in its
    /// encoded orientation, converted as `AlphaConversion` describes. The image
    /// is drawn into a float32 premultiplied surface, band by band to bound
    /// memory, so the stored values of 8- and 16-bit sources come back exactly.
    static func straightRGBA(_ image: CGImage) throws -> UnsafeMutablePointer<UInt8> {
        let width = image.width, height = image.height
        guard let space = CGColorSpace(name: CGColorSpace.sRGB) else {
            throw VisionImageError.allocationFailed
        }
        let (bytes, overflow) = width.multipliedReportingOverflow(by: height * 4)
        guard !overflow else { throw VisionImageError.invalidMetadata("buffer size overflow") }
        let conversion = AlphaConversion(image)
        let output = UnsafeMutablePointer<UInt8>.allocate(capacity: bytes)
        let band = max(1, min(height, (4 << 20) / max(1, width * 16)))
        let floats = UnsafeMutablePointer<Float>.allocate(capacity: width * 4 * band)
        defer { floats.deallocate() }
        var top = 0
        while top < height {
            let rows = min(band, height - top)
            floats.initialize(repeating: 0, count: width * 4 * rows)
            guard let context = CGContext(
                data: floats, width: width, height: rows, bitsPerComponent: 32,
                bytesPerRow: width * 16, space: space,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                    | CGBitmapInfo.floatComponents.rawValue
                    | CGBitmapInfo.byteOrder32Little.rawValue) else {
                output.deallocate()
                throw VisionImageError.allocationFailed
            }
            context.interpolationQuality = .none
            context.setBlendMode(.copy)
            // Bitmap row 0 is the top; the band shows source rows top..<top+rows.
            context.draw(image, in: CGRect(x: 0, y: top + rows - height, width: width, height: height))
            for i in 0..<(rows * width) {
                let p = floats + i * 4
                let o = output + (top * width + i) * 4
                let alpha = Double(min(max(p[3], 0), 1))
                for c in 0..<3 {
                    let v = Double(min(max(p[c], 0), 1))
                    o[c] = conversion.straight(premultiplied: v, alpha: alpha)
                }
                o[3] = conversion.quantize(alpha)
            }
            top += rows
        }
        return output
    }

    /// RGBA8 (alpha 255) in display orientation (EXIF 1–8), composited on the
    /// checkerboard with the reference's integer formula. The checkerboard is
    /// laid out in display coordinates.
    static func orientAndComposite(_ straight: UnsafePointer<UInt8>, width: Int, height: Int,
                                   orientation: Int, rowBytes: Int) throws -> UnsafeMutableRawPointer {
        let transposed = (5...8).contains(orientation)
        let outWidth = transposed ? height : width
        let outHeight = transposed ? width : height
        guard rowBytes >= outWidth * 4 else {
            throw VisionImageError.invalidMetadata("row size does not match the oriented width")
        }
        let output = UnsafeMutableRawPointer.allocate(byteCount: rowBytes * outHeight, alignment: 64)
        let out = output.assumingMemoryBound(to: UInt8.self)
        for y in 0..<outHeight {
            for x in 0..<outWidth {
                // The encoded pixel shown at (x, y).
                let (sx, sy): (Int, Int)
                switch orientation {
                case 2: (sx, sy) = (width - 1 - x, y)
                case 3: (sx, sy) = (width - 1 - x, height - 1 - y)
                case 4: (sx, sy) = (x, height - 1 - y)
                case 5: (sx, sy) = (y, x)
                case 6: (sx, sy) = (y, height - 1 - x)
                case 7: (sx, sy) = (width - 1 - y, height - 1 - x)
                case 8: (sx, sy) = (width - 1 - y, x)
                default: (sx, sy) = (x, y)
                }
                let s = straight + (sy * width + sx) * 4
                let alpha = Int(s[3])
                let background = ((x / checkerTile + y / checkerTile) % 2 == 0) ? checkerEven : checkerOdd
                let o = out + y * rowBytes + x * 4
                for c in 0..<3 {
                    o[c] = UInt8((Int(s[c]) * alpha + background * (255 - alpha) + 127) / 255)
                }
                o[3] = 255
            }
        }
        return output
    }

    private func multiply(_ a: Int, _ b: Int) throws -> Int {
        let (value, overflow) = a.multipliedReportingOverflow(by: b)
        guard !overflow else { throw VisionImageError.invalidMetadata("buffer size overflow") }
        return value
    }
}
