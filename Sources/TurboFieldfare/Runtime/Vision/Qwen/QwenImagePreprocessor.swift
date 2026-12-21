import CoreGraphics
import Foundation
import ImageIO
import Metal

/// Image geometry of Qwen 3.6: Transformers 5.24.1 `smart_resize` with
/// factor 32 (16-pixel patches merged 2×2), at least 65,536 and at most
/// 1,048,576 pixels (the 1,024-token limit), aspect ratio at most 200.
/// One image token per 32×32 block; `grid` is the merged grid the text
/// model's MRoPE uses.
public struct QwenImageGeometry: Sendable, Equatable {
    public static let factor = 32
    public static let minimumPixels = 65_536
    public static let maximumPixels = 1_048_576
    public static let maximumAspectRatio = 200.0
    public static let minimumTokens = minimumPixels / (factor * factor)
    public static let maximumTokens = maximumPixels / (factor * factor)
    /// The longest source side accepted, far above what an image file can
    /// hold; it keeps every product below in range.
    public static let maximumSourceSide = 1 << 30

    public let sourceWidth: Int
    public let sourceHeight: Int
    /// The size the tower sees, multiples of 32.
    public let width: Int
    public let height: Int
    public var resized: Bool { width != sourceWidth || height != sourceHeight }
    public var grid: VisionImageGrid { VisionImageGrid(rows: height / Self.factor, columns: width / Self.factor) }
    public var tokenCount: Int { grid.tokenCount }

    /// `smart_resize` in Python's arithmetic: `round` to even on halves,
    /// the branch chosen by the rounded area, the new sides from the
    /// original ones.
    public init(sourceWidth: Int, sourceHeight: Int) throws {
        guard sourceWidth > 0, sourceHeight > 0 else {
            throw VisionImageError.invalidMetadata("image has no pixels")
        }
        guard sourceWidth <= Self.maximumSourceSide, sourceHeight <= Self.maximumSourceSide else {
            throw VisionImageError.invalidMetadata("\(sourceWidth)x\(sourceHeight) is too large")
        }
        let h = Double(sourceHeight), w = Double(sourceWidth)
        let ratio = max(h, w) / min(h, w)
        guard ratio <= Self.maximumAspectRatio else {
            throw VisionImageError.invalidMetadata(
                "aspect ratio \(String(format: "%.2f", ratio)) is above \(Int(Self.maximumAspectRatio))")
        }
        let f = Double(Self.factor)
        var hBar = Int((h / f).rounded(.toNearestOrEven)) * Self.factor
        var wBar = Int((w / f).rounded(.toNearestOrEven)) * Self.factor
        if hBar * wBar > Self.maximumPixels {
            let beta = (h * w / Double(Self.maximumPixels)).squareRoot()
            hBar = max(Self.factor, Int((h / beta / f).rounded(.down)) * Self.factor)
            wBar = max(Self.factor, Int((w / beta / f).rounded(.down)) * Self.factor)
        } else if hBar * wBar < Self.minimumPixels {
            let beta = (Double(Self.minimumPixels) / (h * w)).squareRoot()
            hBar = Int((h * beta / f).rounded(.up)) * Self.factor
            wBar = Int((w * beta / f).rounded(.up)) * Self.factor
        }
        guard hBar > 0, wBar > 0, (hBar / Self.factor) * (wBar / Self.factor) <= Self.maximumTokens else {
            throw VisionImageError.invalidMetadata("\(sourceWidth)x\(sourceHeight) has no valid model size")
        }
        self.sourceWidth = sourceWidth
        self.sourceHeight = sourceHeight
        self.width = wBar
        self.height = hBar
    }

    /// The pixels a stored conversation kept: already the model size, so
    /// they are taken as they are, without a resize or the aspect check
    /// (a 40×8,000 image is stored as 32×8,000, ratio 250).
    public init(storedWidth: Int, storedHeight: Int) throws {
        guard storedWidth > 0, storedHeight > 0,
              storedWidth % Self.factor == 0, storedHeight % Self.factor == 0,
              storedWidth / Self.factor <= Self.maximumTokens,
              storedHeight / Self.factor <= Self.maximumTokens,
              (storedWidth / Self.factor) * (storedHeight / Self.factor) <= Self.maximumTokens else {
            throw VisionImageError.invalidMetadata(
                "stored image \(storedWidth)x\(storedHeight) is not a Qwen model size")
        }
        sourceWidth = storedWidth
        sourceHeight = storedHeight
        width = storedWidth
        height = storedHeight
    }
}

/// The tower's input for one image.
public struct QwenPreprocessedImage {
    /// Normalized float32 pixels, channel-major (3 × height × width).
    public let pixels: MTLBuffer
    public let geometry: QwenImageGeometry
    public let metadata: VisionImageMetadata
    /// The composited and resized RGB the pixels were normalized from.
    public let modelInput: VisionModelInputPixels
    public let wallNanoseconds: UInt64
}

/// Preprocessing of Qwen 3.6, as Transformers 5.24.1's
/// `Qwen2VLImageProcessor` with the torchvision backend does it for a
/// Pillow image:
///
/// - transparency composited onto white with Pillow's `alpha_composite`
///   (its integer formula), then RGB;
/// - `smart_resize` (`QwenImageGeometry`), bicubic with antialiasing on
///   uint8 (`TorchBicubicResize`, or the same weights on the GPU);
/// - `(x − 127.5) / 127.5` in float32, which is how torchvision fuses the
///   rescale and the normalization.
///
/// As for Gemma and Inkling, the EXIF orientation is applied (the
/// reference does the same) and colour is converted to sRGB (the reference
/// keeps the stored values; Display P3 files differ there).
public final class QwenImagePreprocessor {
    private let device: MTLDevice
    private let metadataReader: ImageMetadataReader
    private let gpuResize: VisionResize?

    public init(device: MTLDevice, limits: VisionImageLimits = VisionImageLimits(),
                gpuResize: VisionResize? = nil) {
        self.device = device
        self.metadataReader = ImageMetadataReader(limits: limits)
        self.gpuResize = gpuResize
    }

    /// The geometry from the file's headers alone, for admission.
    public func geometry(fileURL: URL) throws -> QwenImageGeometry {
        let opened = try VisionImageSource(fileURL: fileURL)
            .open(maximumEncodedBytes: metadataReader.limits.maximumEncodedBytes)
        let metadata = try metadataReader.read(opened: opened, verifyStreamCompleteness: false)
        return try QwenImageGeometry(sourceWidth: metadata.orientedWidth,
                                     sourceHeight: metadata.orientedHeight)
    }

    public func preprocess(fileURL: URL) throws -> QwenPreprocessedImage {
        try preprocess(fileURL: fileURL, stored: false)
    }

    /// A stored conversation's copy: taken at its own size, which must
    /// already be a model size.
    public func preprocessStored(fileURL: URL) throws -> QwenPreprocessedImage {
        try preprocess(fileURL: fileURL, stored: true)
    }

    private func preprocess(fileURL: URL, stored: Bool) throws -> QwenPreprocessedImage {
        let started = ContinuousClock.now
        let opened = try VisionImageSource(fileURL: fileURL)
            .open(maximumEncodedBytes: metadataReader.limits.maximumEncodedBytes)
        let metadata = try metadataReader.read(opened: opened)
        let geometry = stored
            ? try QwenImageGeometry(storedWidth: metadata.orientedWidth, storedHeight: metadata.orientedHeight)
            : try QwenImageGeometry(sourceWidth: metadata.orientedWidth, sourceHeight: metadata.orientedHeight)
        // The full decode, not a thumbnail (thumbnails come premultiplied).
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
        // Straight RGBA in sRGB as Pillow's convert("RGBA") gives it.
        let straight = try InklingImagePreprocessor.straightRGBA(decoded)
        defer { straight.deallocate() }
        let sourceRowBytes = try multiply(geometry.sourceWidth, 4)
        let composited = try Self.orientAndComposite(
            straight, width: decoded.width, height: decoded.height,
            orientation: metadata.orientation, rowBytes: sourceRowBytes)
        defer { composited.deallocate() }
        let modelInput = try resized(composited, geometry: geometry, sourceRowBytes: sourceRowBytes)
        let pixels = try normalized(rgb8: modelInput.rgb8, width: geometry.width, height: geometry.height)
        let elapsed = started.duration(to: .now).components
        return QwenPreprocessedImage(
            pixels: pixels, geometry: geometry, metadata: metadata, modelInput: modelInput,
            wallNanoseconds: UInt64(max(0, elapsed.seconds)) * 1_000_000_000
                + UInt64(max(0, elapsed.attoseconds / 1_000_000_000)))
    }

    /// Opaque RGBA of `geometry.source…` resized to the model size, as RGB.
    func resized(_ rgba: UnsafeMutableRawPointer, geometry: QwenImageGeometry,
                 sourceRowBytes: Int) throws -> VisionModelInputPixels {
        let rowBytes = try multiply(geometry.width, 4)
        guard geometry.resized else {
            return Gemma4ImagePreprocessor.modelInputPixels(
                rgba: UnsafePointer(rgba.assumingMemoryBound(to: UInt8.self)), rowBytes: rowBytes,
                width: geometry.width, height: geometry.height)
        }
        let target = UnsafeMutableRawPointer.allocate(
            byteCount: try multiply(rowBytes, geometry.height), alignment: 64)
        defer { target.deallocate() }
        if let gpuResize {
            try gpuResize.resize(source: rgba, sourceWidth: geometry.sourceWidth,
                                 sourceHeight: geometry.sourceHeight, sourceRowBytes: sourceRowBytes,
                                 destination: target, destinationWidth: geometry.width,
                                 destinationHeight: geometry.height, destinationRowBytes: rowBytes)
        } else {
            _ = TorchBicubicResize.resize(
                source: rgba.assumingMemoryBound(to: UInt8.self),
                sourceWidth: geometry.sourceWidth, sourceHeight: geometry.sourceHeight,
                sourceRowBytes: sourceRowBytes,
                destination: target.assumingMemoryBound(to: UInt8.self),
                destinationWidth: geometry.width, destinationHeight: geometry.height,
                destinationRowBytes: rowBytes)
        }
        return Gemma4ImagePreprocessor.modelInputPixels(
            rgba: UnsafePointer(target.assumingMemoryBound(to: UInt8.self)), rowBytes: rowBytes,
            width: geometry.width, height: geometry.height)
    }

    /// Channel-major float32 `(x − 127.5) / 127.5` of tightly packed RGB bytes.
    public func normalized(rgb8: [UInt8], width: Int, height: Int) throws -> MTLBuffer {
        let values = try Self.normalizedPixels(rgb8: rgb8, width: width, height: height)
        guard let buffer = values.withUnsafeBytes({
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        }) else { throw VisionImageError.allocationFailed }
        return buffer
    }

    /// The normalized value of each byte, in float32 as torchvision computes it.
    static let byteValues: [Float] = (0...255).map { (Float($0) - 127.5) / 127.5 }

    static func normalizedPixels(rgb8: [UInt8], width: Int, height: Int) throws -> [Float] {
        let planeCount = width.multipliedReportingOverflow(by: height)
        let bytes = planeCount.partialValue.multipliedReportingOverflow(by: 3)
        guard width > 0, height > 0, !planeCount.overflow, !bytes.overflow, rgb8.count == bytes.partialValue else {
            throw VisionImageError.invalidMetadata("pixel buffer does not match its geometry")
        }
        let plane = planeCount.partialValue
        var out = [Float](repeating: 0, count: 3 * plane)
        out.withUnsafeMutableBufferPointer { o in
            rgb8.withUnsafeBufferPointer { p in
                for j in 0..<plane {
                    o[j] = byteValues[Int(p[3 * j])]
                    o[plane + j] = byteValues[Int(p[3 * j + 1])]
                    o[2 * plane + j] = byteValues[Int(p[3 * j + 2])]
                }
            }
        }
        return out
    }

    /// Pillow's `alpha_composite` of straight RGBA over opaque white
    /// (`ImagingAlphaComposite`, 7 extra bits of precision). With an opaque
    /// background its coefficients are exact: `a·128` and `(255 − a)·128`.
    static func compositeOnWhite(_ value: UInt8, alpha: UInt8) -> UInt8 {
        guard alpha > 0 else { return 255 }
        let a = UInt32(alpha)
        let tmp = UInt32(value) * (a << 7) + 255 * ((255 - a) << 7) + (0x80 << 7)
        return UInt8((((tmp >> 8) + tmp) >> 8) >> 7)
    }

    /// RGBA8 (alpha 255) in display orientation (EXIF 1–8), composited on white.
    static func orientAndComposite(_ straight: UnsafePointer<UInt8>, width: Int, height: Int,
                                   orientation: Int, rowBytes: Int) throws -> UnsafeMutableRawPointer {
        let transposed = (5...8).contains(orientation)
        let outWidth = transposed ? height : width
        let outHeight = transposed ? width : height
        guard width > 0, height > 0, rowBytes >= (try checkedProduct(outWidth, 4)) else {
            throw VisionImageError.invalidMetadata("row size does not match the oriented width")
        }
        let output = UnsafeMutableRawPointer.allocate(byteCount: try checkedProduct(rowBytes, outHeight),
                                                      alignment: 64)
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
                let o = out + y * rowBytes + x * 4
                for c in 0..<3 { o[c] = compositeOnWhite(s[c], alpha: s[3]) }
                o[3] = 255
            }
        }
        return output
    }

    private func multiply(_ a: Int, _ b: Int) throws -> Int { try Self.checkedProduct(a, b) }

    static func checkedProduct(_ a: Int, _ b: Int) throws -> Int {
        let (value, overflow) = a.multipliedReportingOverflow(by: b)
        guard !overflow else { throw VisionImageError.invalidMetadata("buffer size overflow") }
        return value
    }
}
