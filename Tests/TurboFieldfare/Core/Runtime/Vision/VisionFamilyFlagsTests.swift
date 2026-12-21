import Testing
@testable import TurboFieldfare

/// Which families take images, and with which feature layout. Qwen 3.6
/// joins Gemma 4 and Inkling 2; Qwen4 has no tower.
@Suite struct VisionFamilyFlagsTests {
    @Test func eachFamilyHasItsLayout() {
        #expect(ModelFamily.gemma4.visionFeatureLayout == .gemma4)
        #expect(ModelFamily.inkling2.visionFeatureLayout == .inkling2)
        #expect(ModelFamily.qwen36.visionFeatureLayout == .qwen36)
        #expect(ModelFamily.qwen4.visionFeatureLayout == nil)
    }

    @Test func imageInputAndPacksGoTogether() {
        for family in [ModelFamily.gemma4, .inkling2, .qwen36, .qwen4] {
            #expect(family.supportsImageInput == (family != .qwen4))
            #expect(family.hasVisionPack == family.supportsImageInput)
        }
    }
}
