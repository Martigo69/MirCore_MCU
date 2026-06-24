#pragma once

#include <array>

namespace mir_core_mcu::beatnet {

struct FrameClassOutput {
    float beat = 0.0f;
    float downbeat = 0.0f;
    float nonbeat = 0.0f;
};

template <int InputDim, int HiddenDim, int NumLayers>
struct BeatNetWeights {
    static constexpr int kKernel = 10;
    static constexpr int kConvChannels = 2;
    static constexpr int kConvOutDim = kConvChannels * ((InputDim - kKernel + 1) / 2);
    static constexpr int kProjectionDim = HiddenDim;

    const float* conv1_weight = nullptr;  // [2, 1, 10]
    const float* conv1_bias = nullptr;    // [2]
    const float* linear0_weight = nullptr;  // [HiddenDim, kConvOutDim]
    const float* linear0_bias = nullptr;    // [HiddenDim]
    const float* lstm_weight_ih[NumLayers] = {};
    const float* lstm_weight_hh[NumLayers] = {};
    const float* lstm_bias_ih[NumLayers] = {};
    const float* lstm_bias_hh[NumLayers] = {};
    const float* output_weight = nullptr;  // [3, HiddenDim]
    const float* output_bias = nullptr;    // [3]
};

// Covers mir_core.models.beatnet.BeatNetCRNN, BeatNetBatch, BeatNetPlusBatch,
// and BeatNetPlusOnline. InputDim=272/NumLayers=2 for BeatNet, and
// InputDim=288/NumLayers=4 for BeatNet+.
template <int InputDim, int HiddenDim, int NumLayers>
class BeatNetCrnn {
public:
    using Weights = BeatNetWeights<InputDim, HiddenDim, NumLayers>;

    void reset();
    void processSequence(
        const float* features,
        int frames,
        const Weights& weights,
        FrameClassOutput* output);

private:
    static constexpr int kConvWidth = InputDim - Weights::kKernel + 1;
    static constexpr int kPoolWidth = kConvWidth / 2;
    std::array<float, 2 * kConvWidth> conv_{};
    std::array<float, Weights::kConvOutDim> pooled_{};
    std::array<float, HiddenDim> projected_{};
    std::array<float, HiddenDim> layer_input_{};
    std::array<float, HiddenDim> logits_{};
    std::array<float, NumLayers * HiddenDim> hidden_{};
    std::array<float, NumLayers * HiddenDim> cell_{};
};

using BeatNetCRNN = BeatNetCrnn<272, 150, 2>;
using BeatNetPlus = BeatNetCrnn<288, 150, 4>;

}  // namespace mir_core_mcu::beatnet

#include "beatnet_impl.h"
