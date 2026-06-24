#pragma once

#include <algorithm>

namespace mir_core_mcu::classifier {

namespace detail {

inline int idx3(int c, int y, int x, int height, int width) {
    return (c * height + y) * width + x;
}

template <int InChannels, int OutChannels>
void conv2d_same_3x3_relu_bn_pool2(
    const float* input,
    int in_height,
    int in_width,
    const float* weight,
    const float* bias,
    const float* gamma,
    const float* beta,
    const float* mean,
    const float* var,
    float* output) {
    const int out_height = in_height / 2;
    const int out_width = in_width / 2;
    for (int out_ch = 0; out_ch < OutChannels; ++out_ch) {
        for (int py = 0; py < out_height; ++py) {
            for (int px = 0; px < out_width; ++px) {
                float pooled = -3.402823466e+38f;
                for (int oy = 0; oy < 2; ++oy) {
                    for (int ox = 0; ox < 2; ++ox) {
                        const int y = py * 2 + oy;
                        const int x = px * 2 + ox;
                        float acc = bias ? bias[out_ch] : 0.0f;
                        for (int in_ch = 0; in_ch < InChannels; ++in_ch) {
                            for (int ky = 0; ky < 3; ++ky) {
                                for (int kx = 0; kx < 3; ++kx) {
                                    const int iy = y + ky - 1;
                                    const int ix = x + kx - 1;
                                    if (iy < 0 || iy >= in_height || ix < 0 || ix >= in_width) {
                                        continue;
                                    }
                                    const int w_idx = ((out_ch * InChannels + in_ch) * 3 + ky) * 3 + kx;
                                    acc += weight[w_idx] * input[idx3(in_ch, iy, ix, in_height, in_width)];
                                }
                            }
                        }
                        const float scale = gamma[out_ch] / std::sqrt(var[out_ch] + 1.0e-5f);
                        acc = acc * scale + (beta[out_ch] - mean[out_ch] * scale);
                        pooled = std::max(pooled, relu(acc));
                    }
                }
                output[idx3(out_ch, py, px, out_height, out_width)] = pooled;
            }
        }
    }
}

}  // namespace detail

template <int NumClasses, int InputBins, int MaxFrames, int C1, int C2, int C3>
void ThreeBlockCnnClassifier<NumClasses, InputBins, MaxFrames, C1, C2, C3>::process(
    const float* features,
    int frames,
    const Weights& weights,
    ClassifierOutput<NumClasses>& output) {
    const int used_frames = std::min(frames, MaxFrames);
    detail::conv2d_same_3x3_relu_bn_pool2<1, C1>(
        features,
        InputBins,
        used_frames,
        weights.conv1_weight,
        weights.conv1_bias,
        weights.bn1_gamma,
        weights.bn1_beta,
        weights.bn1_mean,
        weights.bn1_var,
        block1_.data());
    detail::conv2d_same_3x3_relu_bn_pool2<C1, C2>(
        block1_.data(),
        kPool1Bins,
        used_frames / 2,
        weights.conv2_weight,
        weights.conv2_bias,
        weights.bn2_gamma,
        weights.bn2_beta,
        weights.bn2_mean,
        weights.bn2_var,
        block2_.data());
    detail::conv2d_same_3x3_relu_bn_pool2<C2, C3>(
        block2_.data(),
        kPool2Bins,
        used_frames / 4,
        weights.conv3_weight,
        weights.conv3_bias,
        weights.bn3_gamma,
        weights.bn3_beta,
        weights.bn3_mean,
        weights.bn3_var,
        block3_.data());

    float pooled[C3] = {};
    const int spatial = kPool3Bins * (used_frames / 8);
    for (int ch = 0; ch < C3; ++ch) {
        for (int i = 0; i < spatial; ++i) {
            pooled[ch] += block3_[ch * spatial + i];
        }
        pooled[ch] /= spatial > 0 ? static_cast<float>(spatial) : 1.0f;
    }

    dense(pooled, weights.classifier_weight, weights.classifier_bias, output.logits, C3, NumClasses);
    softmax(output.logits, output.probabilities, NumClasses);
    output.predicted_class = 0;
    for (int i = 1; i < NumClasses; ++i) {
        if (output.probabilities[i] > output.probabilities[output.predicted_class]) {
            output.predicted_class = i;
        }
    }
}

}  // namespace mir_core_mcu::classifier
