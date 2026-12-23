import Testing
@testable import TurboFieldfare

/// Which families take images, and with which feature layout: all four, each
/// with its own.
@Suite struct VisionFamilyFlagsTests {
    @Test func eachFamilyHasItsLayout() {
        #expect(ModelFamily.gemma4.visionFeatureLayout == .gemma4)
        #expect(ModelFamily.inkling2.visionFeatureLayout == .inkling2)
        #expect(ModelFamily.qwen36.visionFeatureLayout == .qwen36)
        #expect(ModelFamily.qwen4.visionFeatureLayout == .qwen4)
    }

    @Test func imageInputAndPacksGoTogether() {
        for family in [ModelFamily.gemma4, .inkling2, .qwen36, .qwen4] {
            #expect(family.supportsImageInput)
            #expect(family.hasVisionPack == family.supportsImageInput)
        }
    }
}
