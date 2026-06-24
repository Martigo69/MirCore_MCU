#pragma once

#include <algorithm>

#include "../../runtime/tensor_ops.h"

namespace mir_core_mcu::beatnet {

template <int InputDim, int HiddenDim, int NumLayers>
void BeatNetCrnn<InputDim, HiddenDim, NumLayers>::reset() {
    conv_.fill(0.0f);
    pooled_.fill(0.0f);
    projected_.fill(0.0f);
    layer_input_.fill(0.0f);
    logits_.fill(0.0f);
    hidden_.fill(0.0f);
    cell_.fill(0.0f);
}

template <int InputDim, int HiddenDim, int NumLayers>
void BeatNetCrnn<InputDim, HiddenDim, NumLayers>::processSequence(
    const float* features,
    int frames,
    const Weights& weights,
    FrameClassOutput* output) {
    for (int frame = 0; frame < frames; ++frame) {
        const float* frame_features = features + frame * InputDim;

        conv1d_valid(
            frame_features,
            weights.conv1_weight,
            weights.conv1_bias,
            conv_.data(),
            1,
            2,
            InputDim,
            Weights::kKernel);
        for (float& value : conv_) {
            value = relu(value);
        }
        max_pool_1d(conv_.data(), pooled_.data(), 2, kConvWidth, 2, 2);

        dense(
            pooled_.data(),
            weights.linear0_weight,
            weights.linear0_bias,
            projected_.data(),
            Weights::kConvOutDim,
            HiddenDim);

        std::copy(projected_.begin(), projected_.end(), layer_input_.begin());
        for (int layer = 0; layer < NumLayers; ++layer) {
            float* h = hidden_.data() + layer * HiddenDim;
            float* c = cell_.data() + layer * HiddenDim;
            const int layer_input_size = layer == 0 ? HiddenDim : HiddenDim;
            lstm_step(
                layer_input_.data(),
                weights.lstm_weight_ih[layer],
                weights.lstm_weight_hh[layer],
                weights.lstm_bias_ih[layer],
                weights.lstm_bias_hh[layer],
                h,
                c,
                layer_input_size,
                HiddenDim);
            std::copy(h, h + HiddenDim, layer_input_.begin());
        }

        float raw_logits[3] = {0.0f, 0.0f, 0.0f};
        dense(layer_input_.data(), weights.output_weight, weights.output_bias, raw_logits, HiddenDim, 3);
        float probs[3] = {0.0f, 0.0f, 0.0f};
        softmax(raw_logits, probs, 3);
        output[frame].beat = probs[0];
        output[frame].downbeat = probs[1];
        output[frame].nonbeat = probs[2];
    }
}

}  // namespace mir_core_mcu::beatnet
