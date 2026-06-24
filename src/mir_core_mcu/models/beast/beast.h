#pragma once

#include <array>

namespace mir_core_mcu::beast {

struct BeastFrameOutput {
    float beat = 0.0f;
    float downbeat = 0.0f;
};

struct BeastConvWeights {
    const float* conv1_weight = nullptr;  // [32, 1, 3, 3]
    const float* conv1_bias = nullptr;    // [32]
    const float* conv2_weight = nullptr;  // [64, 32, 1, 12]
    const float* conv2_bias = nullptr;    // [64]
    const float* conv3_weight = nullptr;  // [256, 64, 2, 6]
    const float* conv3_bias = nullptr;    // [256]
};

struct BeastEncoderLayerWeights {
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
    const float* pos_weight = nullptr;
    const float* pos_bias_u = nullptr;
    const float* pos_bias_v = nullptr;

    const float* ff1_weight = nullptr;
    const float* ff1_bias = nullptr;
    const float* ff2_weight = nullptr;
    const float* ff2_bias = nullptr;
};

struct BeastWeights {
    BeastConvWeights conv;
    BeastEncoderLayerWeights layers[9];
    const float* after_norm_gamma = nullptr;
    const float* after_norm_beta = nullptr;
    const float* after_norm_t_gamma = nullptr;
    const float* after_norm_t_beta = nullptr;
    const float* out_linear_weight = nullptr;    // [2, 256]
    const float* out_linear_bias = nullptr;      // [2]
    const float* tempo_linear_weight = nullptr;  // [300, 256]
    const float* tempo_linear_bias = nullptr;    // [300]
};

class BeastMcu {
public:
    static constexpr int kInputFrames = 256;
    static constexpr int kInputBins = 128;
    static constexpr int kModelDim = 256;
    static constexpr int kHeads = 8;
    static constexpr int kHeadDim = kModelDim / kHeads;
    static constexpr int kLayers = 9;
    static constexpr int kFeedForwardDim = 1024;
    static constexpr int kTempoBins = 300;

    // For 256x81 input, BEAST's conv frontend returns 256 frame embeddings.
    static constexpr int kOutputFrames = 256;

    void processWindow(
        const float features[kInputFrames][kInputBins],
        const BeastWeights& weights,
        BeastFrameOutput output[kOutputFrames],
        float tempo[kTempoBins]);

private:
    std::array<float, kOutputFrames * kModelDim> encoded_{};
    std::array<float, kOutputFrames * kModelDim> tempo_encoded_{};
    std::array<float, kOutputFrames * kModelDim> norm_{};
    std::array<float, kOutputFrames * kModelDim> attn_{};
    std::array<float, kOutputFrames * kModelDim> ff_{};
    std::array<float, kOutputFrames * kModelDim> q_{};
    std::array<float, kOutputFrames * kModelDim> k_{};
    std::array<float, kOutputFrames * kModelDim> v_{};
    std::array<float, kOutputFrames * kOutputFrames> scores_{};
    std::array<float, kFeedForwardDim> ff_scratch_{};

    void convFrontend(const float features[kInputFrames][kInputBins], const BeastConvWeights& weights);
    void encoderLayer(const BeastEncoderLayerWeights& weights, bool collect_tempo);
};

}  // namespace mir_core_mcu::beast
