import Foundation

/// The image pack is written beside the text model, never into it, onto it
/// or around it. Publishing swaps the output directory into place and removes
/// what was there, so an output that is the text model (or contains it, or
/// lies inside it) would delete or damage the model the pack belongs to.
enum VisionPackDirectoryGuard {
    static func checkSeparate(textModelDirectory: String, outputDirectory: String) throws {
        let text = resolved(textModelDirectory)
        // The paths `RemoteInstallPaths` derives, without creating anything.
        let final = URL(fileURLWithPath: outputDirectory).standardizedFileURL.path
        for candidate in [final, final + ".partial", final + ".resume.json"] {
            let output = resolved(candidate)
            if output == text || output.hasPrefix(text + "/") || text.hasPrefix(output + "/")
                || sameFile(candidate, textModelDirectory) {
                throw RepackError.configurationInvalid(
                    detail: "image pack output \(outputDirectory) overlaps the text model "
                        + "\(textModelDirectory); choose a directory beside it")
            }
        }
    }

    /// The path with every existing ancestor's symlinks resolved and the
    /// rest appended unchanged.
    static func resolved(_ path: String) -> String {
        var existing = URL(fileURLWithPath: path).standardizedFileURL
        var tail: [String] = []
        while existing.path != "/", realpath(existing.path, nil) == nil {
            tail.insert(existing.lastPathComponent, at: 0)
            existing.deleteLastPathComponent()
        }
        var base = existing.path
        if let real = realpath(existing.path, nil) {
            base = String(cString: real)
            free(real)
        }
        // Joined as strings: standardizing again would strip `/private`
        // from paths that exist but not from those that do not.
        for component in tail {
            base = base.hasSuffix("/") ? base + component : base + "/" + component
        }
        return base
    }

    /// Same device and inode: catches aliases a path comparison misses, such
    /// as a different letter case on a case-insensitive volume.
    private static func sameFile(_ a: String, _ b: String) -> Bool {
        var sa = stat(), sb = stat()
        guard stat(a, &sa) == 0, stat(b, &sb) == 0 else { return false }
        return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino
    }
}
