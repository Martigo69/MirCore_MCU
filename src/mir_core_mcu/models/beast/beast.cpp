#include "beast.h"

#include <algorithm>
#include <cmath>

#include "../../runtime/tensor_ops.h"
#include "../../runtime/transformer_ops.h"

namespace mir_core_mcu::beast {
namespace {

int idx2(int t, int c, int channels) {
    return t * channels + c;
}

void dense_project_frames(
    const float* input,
    float* output,
    int frames,
    int dim,
    const float* weight,
    const float* bias) {
    for (int t = 0; t < frames; ++t) {
        dense(input + t * dim, weight, bias, output + t * dim, dim, dim);
    }
}

}  // namespace

void BeastMcu::convFrontend(
    const float features[kInputFrames][kInputBins],
    const BeastConvWeights& weights) {
    // This is the BEAST convolutional frontend shape path:
    // input [T=256, F=128]
    // conv1 pad=(2,0), crop last 2 time frames, pool freq /3 -> [256, 32, 42]
    // conv2 1x12 valid, pool freq /3 -> [256, 64, 10]
    // conv3 pad time +1, 2x6 valid, crop last time frame, pool freq /3 -> [256, 256, 1]
    std::array<float, 32 * kInputFrames * 42> c1{};
    std::array<float, 64 * kInputFrames * 10> c2{};

    for (int oc = 0; oc < 32; ++oc) {
        for (int t = 0; t < kInputFrames; ++t) {
            for (int fp = 0; fp < 42; ++fp) {
                float pooled = -3.402823466e+38f;
                for (int p = 0; p < 3; ++p) {
                    const int f = fp * 3 + p;
                    float acc = weights.conv1_bias ? weights.conv1_bias[oc] : 0.0f;
                    for (int kt = 0; kt < 3; ++kt) {
                        const int it = t + kt - 2;
                        if (it < 0 || it >= kInputFrames) {
                            continue;
                        }
                        for (int kf = 0; kf < 3; ++kf) {
                            acc += weights.conv1_weight[(oc * 3 + kt) * 3 + kf] * features[it][f + kf];
                        }
                    }
                    pooled = std::max(pooled, relu(acc));
                }
                c1[(oc * kInputFrames + t) * 42 + fp] = pooled;
            }
        }
    }

    for (int oc = 0; oc < 64; ++oc) {
        for (int t = 0; t < kInputFrames; ++t) {
            for (int fp = 0; fp < 10; ++fp) {
                float pooled = -3.402823466e+38f;
                for (int p = 0; p < 3; ++p) {
                    const int f = fp * 3 + p;
                    float acc = weights.conv2_bias ? weights.conv2_bias[oc] : 0.0f;
                    for (int ic = 0; ic < 32; ++ic) {
                        for (int kf = 0; kf < 12; ++kf) {
                            const int w = ((oc * 32 + ic) * 12) + kf;
                            acc += weights.conv2_weight[w] * c1[(ic * kInputFrames + t) * 42 + f + kf];
                        }
                    }
                    pooled = std::max(pooled, relu(acc));
                }
                c2[(oc * kInputFrames + t) * 10 + fp] = pooled;
            }
        }
    }

    for (int t = 0; t < kOutputFrames; ++t) {
        for (int oc = 0; oc < kModelDim; ++oc) {
            float pooled = -3.402823466e+38f;
            for (int pool = 0; pool < 3; ++pool) {
                float acc = weights.conv3_bias ? weights.conv3_bias[oc] : 0.0f;
                for (int ic = 0; ic < 64; ++ic) {
                    for (int kt = 0; kt < 2; ++kt) {
                        const int it = t + kt - 1;
                        if (it < 0 || it >= kInputFrames) {
                            continue;
                        }
                        for (int kf = 0; kf < 6; ++kf) {
                            const int f = pool + kf;
                            const int w = (((oc * 64 + ic) * 2 + kt) * 6) + kf;
                            acc += weights.conv3_weight[w] * c2[(ic * kInputFrames + it) * 10 + f];
                        }
                    }
                }
                pooled = std::max(pooled, relu(acc));
            }
            encoded_[idx2(t, oc, kModelDim)] = pooled;
            tempo_encoded_[idx2(t, oc, kModelDim)] = 0.0f;
        }
    }
}

void BeastMcu::encoderLayer(const BeastEncoderLayerWeights& weights, bool collect_tempo) {
    for (int t = 0; t < kOutputFrames; ++t) {
        layer_norm(
            encoded_.data() + t * kModelDim,
            weights.norm1_gamma,
            weights.norm1_beta,
            norm_.data() + t * kModelDim,
            kModelDim,
            1.0e-12f);
    }

    multi_head_attention(
        norm_.data(),
        norm_.data(),
        norm_.data(),
        kOutputFrames,
        kOutputFrames,
        kModelDim,
        kHeads,
        weights.q_weight,
        weights.q_bias,
        weights.k_weight,
        weights.k_bias,
        weights.v_weight,
        weights.v_bias,
        q_.data(),
        k_.data(),
        v_.data(),
        scores_.data(),
        attn_.data());

    for (int i = 0; i < kOutputFrames * kModelDim; ++i) {
        encoded_[i] += attn_[i];
        if (collect_tempo) {
            tempo_encoded_[i] += attn_[i];
        }
    }

    for (int t = 0; t < kOutputFrames; ++t) {
        layer_norm(
            encoded_.data() + t * kModelDim,
            weights.norm2_gamma,
            weights.norm2_beta,
            norm_.data() + t * kModelDim,
            kModelDim,
            1.0e-12f);
        positional_feed_forward(
            norm_.data() + t * kModelDim,
            weights.ff1_weight,
            weights.ff1_bias,
            weights.ff2_weight,
            weights.ff2_bias,
            ff_scratch_.data(),
            ff_.data() + t * kModelDim,
            kModelDim,
            kFeedForwardDim,
            true);
    }

    for (int i = 0; i < kOutputFrames * kModelDim; ++i) {
        encoded_[i] += ff_[i];
    }
}

void BeastMcu::processWindow(
    const float features[kInputFrames][kInputBins],
    const BeastWeights& weights,
    BeastFrameOutput output[kOutputFrames],
    float tempo[kTempoBins]) {
    convFrontend(features, weights.conv);

    for (int layer = 0; layer < kLayers; ++layer) {
        encoderLayer(weights.layers[layer], true);
    }

    for (int t = 0; t < kOutputFrames; ++t) {
        layer_norm(
            encoded_.data() + t * kModelDim,
            weights.after_norm_gamma,
            weights.after_norm_beta,
            norm_.data() + t * kModelDim,
            kModelDim,
            1.0e-12f);
        float logits[2] = {};
        dense(norm_.data() + t * kModelDim, weights.out_linear_weight, weights.out_linear_bias, logits, kModelDim, 2);
        output[t].beat = logits[0];
        output[t].downbeat = logits[1];
    }

    float pooled[kModelDim] = {};
    for (int t = 0; t < kOutputFrames; ++t) {
        layer_norm(
            tempo_encoded_.data() + t * kModelDim,
            weights.after_norm_t_gamma,
            weights.after_norm_t_beta,
            norm_.data() + t * kModelDim,
            kModelDim,
            1.0e-12f);
        for (int d = 0; d < kModelDim; ++d) {
            pooled[d] += relu(norm_[t * kModelDim + d]);
        }
    }
    for (float& v : pooled) {
        v /= static_cast<float>(kOutputFrames);
    }
    dense(pooled, weights.tempo_linear_weight, weights.tempo_linear_bias, tempo, kModelDim, kTempoBins);
}

}  // namespace mir_core_mcu::beast
