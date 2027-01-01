import Foundation
import MLX
import MLXFFT
import MLXLMCommon

/// Speech for a Gemma 4 that was loaded with `audio_instead_of_vision`.
public enum Gemma4Dictation {
    public static let sampleRate = 16_000
    /// The encoder reads at most 30 seconds.
    public static let maximumSamples = 480_000
    private static let (frame, hop, fft, mels) = (320, 160, 512, 128)
    private static let window: [Float] = (0 ..< frame).map {
        Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(frame)))
    }
    private static let filters: [Float] = EmbeddingGemma2AudioProcessor.melFilters(
        bins: fft / 2 + 1, mels: mels, minFrequency: 0, maxFrequency: 8000, sampleRate: sampleRate)

    /// `nil` when the audio is too short for one soft token.
    public static func input(samples: [Float], before: [Int], after: [Int]) -> LMInput? {
        let samples = Array(samples.prefix(maximumSamples))
        guard samples.count > frame * 4 else { return nil }
        let padded = concatenated([MLXArray.zeros([frame / 2]), MLXArray(samples)])
        let count = (padded.dim(0) - frame - 1) / hop + 1
        let frames = asStrided(padded, [count, frame], strides: [hop, 1])
        let magnitudes = abs(MLXFFT.rfft(frames * MLXArray(window), n: fft, axis: -1))
        let features = log(
            matmul(magnitudes, MLXArray(filters, [fft / 2 + 1, mels])) + Float(0.001))
        // Two convolutions with stride 2.
        let tokens = ((count + 1) / 2 + 1) / 2
        let ids = before + [256_000] + Array(repeating: 258_881, count: tokens) + [258_883] + after
        return LMInput(
            text: .init(tokens: MLXArray(ids).expandedDimensions(axis: 0)),
            audio: .init(features: features.expandedDimensions(axis: 0)))
    }
}
