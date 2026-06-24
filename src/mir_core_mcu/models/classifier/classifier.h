#pragma once

#include <array>

#include "../../runtime/tensor_ops.h"

namespace mir_core_mcu::classifier {

template <int NumClasses>
struct ClassifierOutput {
    float logits[NumClasses] = {};
    float probabilities[NumClasses] = {};
    int predicted_class = 0;
};

template <int NumClasses>
struct BeatNetConvClassifierWeights {
    const float* dense1_weight = nullptr;  // [64, 150]
    const float* dense1_bias = nullptr;    // [64]
    const float* dense2_weight = nullptr;  // [NumClasses, 64]
    const float* dense2_bias = nullptr;    // [NumClasses]
};

template <int NumClasses>
class BeatNetConvClassifier {
public:
    void process(
        const float* beatnet_features,
        int frames,
        const BeatNetConvClassifierWeights<NumClasses>& weights,
        ClassifierOutput<NumClasses>& output) {
        float pooled[150] = {};
        for (int frame = 0; frame < frames; ++frame) {
            for (int dim = 0; dim < 150; ++dim) {
                pooled[dim] += beatnet_features[frame * 150 + dim];
            }
        }
        const float inv_frames = frames > 0 ? 1.0f / static_cast<float>(frames) : 0.0f;
        for (float& value : pooled) {
            value *= inv_frames;
        }

        float hidden[64] = {};
        dense(pooled, weights.dense1_weight, weights.dense1_bias, hidden, 150, 64);
        for (float& value : hidden) {
            value = relu(value);
        }
        dense(hidden, weights.dense2_weight, weights.dense2_bias, output.logits, 64, NumClasses);
        softmax(output.logits, output.probabilities, NumClasses);

        output.predicted_class = 0;
        for (int i = 1; i < NumClasses; ++i) {
            if (output.probabilities[i] > output.probabilities[output.predicted_class]) {
                output.predicted_class = i;
            }
        }
    }
};

template <int NumClasses, int C1, int C2, int C3>
struct ThreeBlockCnnWeights {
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

    const float* classifier_weight = nullptr;
    const float* classifier_bias = nullptr;
};

// Architecture match for MelCNN and MFCCCNN. The concrete channel counts are:
// MelCNN: C1=32, C2=64, C3=128, input bins=128.
// MFCCCNN: C1=16, C2=32, C3=64, input bins=60.
template <int NumClasses, int InputBins, int MaxFrames, int C1, int C2, int C3>
class ThreeBlockCnnClassifier {
public:
    using Weights = ThreeBlockCnnWeights<NumClasses, C1, C2, C3>;

    void process(
        const float* features,
        int frames,
        const Weights& weights,
        ClassifierOutput<NumClasses>& output);

private:
    static constexpr int kPool1Bins = InputBins / 2;
    static constexpr int kPool2Bins = kPool1Bins / 2;
    static constexpr int kPool3Bins = kPool2Bins / 2;
    static constexpr int kPool1Frames = MaxFrames / 2;
    static constexpr int kPool2Frames = kPool1Frames / 2;
    static constexpr int kPool3Frames = kPool2Frames / 2;

    std::array<float, C1 * kPool1Bins * kPool1Frames> block1_{};
    std::array<float, C2 * kPool2Bins * kPool2Frames> block2_{};
    std::array<float, C3 * kPool3Bins * kPool3Frames> block3_{};
};

using MelCNN = ThreeBlockCnnClassifier<4, 128, 128, 32, 64, 128>;
using MFCCCNN = ThreeBlockCnnClassifier<4, 60, 128, 16, 32, 64>;

}  // namespace mir_core_mcu::classifier

#include "classifier_impl.h"
