#pragma once

#include <array>

namespace mir_core_mcu::spectnt {

struct SpecTntFrameOutput {
    float beat = 0.0f;
    float downbeat = 0.0f;
    float nonbeat = 0.0f;
};

struct Res2DLayerWeights {
    const float* conv1_weight = nullptr;
    const float* conv1_bias = nullptr;
    const float* bn1_gamma = nullptr;
    const float* bn1_beta = nullptr;
    const float* bn1_mean = nullptr;
    const float* bn1_var = nullptr;

    const float* conv2_weight = nullptr;
    const float* conv2_bias = nullptr;
    const float* bn2_gamma = nullptr;
    const float* bn2_beta = nullptr;
    const float* bn2_mean = nullptr;
    const float* bn2_var = nullptr;

    const float* conv3_weight = nullptr;
    const float* conv3_bias = nullptr;
    const float* bn3_gamma = nullptr;
    const float* bn3_beta = nullptr;
    const float* bn3_mean = nullptr;
    const float* bn3_var = nullptr;
};

struct SpecTntTransformerWeights {
    const float* norm1_gamma = nullptr;
    const float* norm1_beta = nullptr;
    const float* norm2_gamma = nullptr;
    const float* norm2_beta = nullptr;
    const float* q_weight = nullptr;
    const float* q_bias = nullptr;
    const float* k_weight = nullptr;
    const float* k_bias = nullptr;
    const float* v_weight = nullptr;
    const float* v_bias = nullptr;
    const float* ff1_weight = nullptr;
    const float* ff1_bias = nullptr;
    const float* ff2_weight = nullptr;
    const float* ff2_bias = nullptr;
};

struct SpecTntBlockWeights {
    const float* d_to_k_weight = nullptr;  // [256, 128]
    const float* d_to_k_bias = nullptr;    // [256]
    const float* k_to_d_weight = nullptr;  // [128, 256]
    const float* k_to_d_bias = nullptr;    // [128]

    const float* spectral_linear_in_weight = nullptr;   // [64, 17]
    const float* spectral_linear_in_bias = nullptr;     // [64]
    SpecTntTransformerWeights spectral_encoder;
    const float* spectral_linear_out_weight = nullptr;  // [17, 64]
    const float* spectral_linear_out_bias = nullptr;    // [17]

    const float* temporal_linear_in_weight = nullptr;   // [256, 78]
    const float* temporal_linear_in_bias = nullptr;     // [256]
    SpecTntTransformerWeights temporal_encoder;
    const float* temporal_linear_out_weight = nullptr;  // [78, 256]
    const float* temporal_linear_out_bias = nullptr;    // [78]
};

struct SpecTntWeights {
    const float* input_bn_gamma = nullptr;
    const float* input_bn_beta = nullptr;
    const float* input_bn_mean = nullptr;
    const float* input_bn_var = nullptr;

    Res2DLayerWeights frontend_layers[3];
    const float* fct = nullptr;  // [78, 1, 256]
    const float* fpe = nullptr;  // [1, 17, 256]
    const float* te = nullptr;   // [78, 1, 128]
    SpecTntBlockWeights blocks[5];
    const float* linear_out_weight = nullptr;  // [3, 128]
    const float* linear_out_bias = nullptr;    // [3]
};

class SpecTntMcu {
public:
    static constexpr int kInputChannels = 6;
    static constexpr int kInputFreq = 128;
    static constexpr int kInputFrames = 312;
    static constexpr int kChannels = 256;
    static constexpr int kFreq = 16;
    static constexpr int kTimes = 78;
    static constexpr int kFreqWithToken = kFreq + 1;
    static constexpr int kEmbedDim = 128;
    static constexpr int kBlocks = 5;
    static constexpr int kSpectralDim = 64;
    static constexpr int kTemporalDim = 256;
    static constexpr int kClasses = 3;

    void processWindow(
        const float features[kInputChannels][kInputFreq][kInputFrames],
        const SpecTntWeights& weights,
        SpecTntFrameOutput output[kTimes]);

private:
    std::array<float, kChannels * kFreq * kTimes> frontend_{};
    std::array<float, kTimes * kFreqWithToken * kChannels> spec_{};
    std::array<float, kTimes * kEmbedDim> temp_{};
    std::array<float, kTimes * kFreqWithToken * kChannels> spec_next_{};
    std::array<float, kTimes * kEmbedDim> temp_next_{};
    std::array<float, kTemporalDim> transformer_scratch_{};
    std::array<float, kChannels * kSpectralDim> spectral_projected_{};
    std::array<float, kChannels * kSpectralDim> spectral_attn_{};
    std::array<float, kChannels * kSpectralDim> spectral_q_{};
    std::array<float, kChannels * kSpectralDim> spectral_k_{};
    std::array<float, kChannels * kSpectralDim> spectral_v_{};
    std::array<float, kChannels * kChannels> spectral_scores_{};
    std::array<float, kEmbedDim * kTemporalDim> temporal_projected_{};
    std::array<float, kEmbedDim * kTemporalDim> temporal_attn_{};
    std::array<float, kEmbedDim * kTemporalDim> temporal_q_{};
    std::array<float, kEmbedDim * kTemporalDim> temporal_k_{};
    std::array<float, kEmbedDim * kTemporalDim> temporal_v_{};
    std::array<float, kEmbedDim * kEmbedDim> temporal_scores_{};

    void frontend(const float features[kInputChannels][kInputFreq][kInputFrames], const SpecTntWeights& weights);
    void runBlock(const SpecTntBlockWeights& weights);
};

}  // namespace mir_core_mcu::spectnt
