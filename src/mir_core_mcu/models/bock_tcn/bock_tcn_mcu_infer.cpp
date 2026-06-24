#include "bock_tcn_mcu_infer.h"

#include <algorithm>
#include <cmath>

#include "../../../../generated/bock_tcn/bock_tcn_mcu_model.h"

namespace mir_core_mcu {
namespace {

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

float elu(float x) {
    return x >= 0.0f ? x : std::exp(x) - 1.0f;
}

}  // namespace

BockTcnMcu::BockTcnMcu() {
    reset();
}

void BockTcnMcu::reset() {
    conv1_.fill(0.0f);
    conv2_.fill(0.0f);
    tcn_a_.fill(0.0f);
    tcn_b_.fill(0.0f);
    branch1_.fill(0.0f);
    branch2_.fill(0.0f);
    skip_.fill(0.0f);
}

int BockTcnMcu::idx3(int c, int t, int x, int t_size, int x_size) {
    return (c * t_size + t) * x_size + x;
}

int BockTcnMcu::idx2(int c, int t, int t_size) {
    return c * t_size + t;
}

void BockTcnMcu::processWindow(
    const float features[kInputFrames][kFreqBins],
    BockTcnFrameOutput output[kOutputFrames]) {
    using namespace bock_tcn_mcu_model;

    // mir-core BockTCN:
    // conv_1: Conv2d(1, 16, 3x3, valid) + ELU + MaxPool2d(1x3)
    for (int out_ch = 0; out_ch < kFilters; ++out_ch) {
        for (int t = 0; t < 126; ++t) {
            for (int f_pool = 0; f_pool < 26; ++f_pool) {
                float pooled = -3.402823466e+38f;
                for (int pool = 0; pool < 3; ++pool) {
                    const int f = f_pool * 3 + pool;
                    float acc = kConv1Bias[out_ch];
                    for (int kt = 0; kt < 3; ++kt) {
                        for (int kf = 0; kf < 3; ++kf) {
                            const int w_idx = ((out_ch * 3 + kt) * 3) + kf;
                            acc += kConv1Weight[w_idx] * features[t + kt][f + kf];
                        }
                    }
                    pooled = std::max(pooled, elu(acc));
                }
                conv1_[idx3(out_ch, t, f_pool, 126, 26)] = pooled;
            }
        }
    }

    // conv_2: Conv2d(16, 16, 3x3, valid) + ELU + MaxPool2d(1x3)
    for (int out_ch = 0; out_ch < kFilters; ++out_ch) {
        for (int t = 0; t < kOutputFrames; ++t) {
            for (int f_pool = 0; f_pool < 8; ++f_pool) {
                float pooled = -3.402823466e+38f;
                for (int pool = 0; pool < 3; ++pool) {
                    const int f = f_pool * 3 + pool;
                    float acc = kConv2Bias[out_ch];
                    for (int in_ch = 0; in_ch < kFilters; ++in_ch) {
                        for (int kt = 0; kt < 3; ++kt) {
                            for (int kf = 0; kf < 3; ++kf) {
                                const int w_idx = (((out_ch * kFilters + in_ch) * 3 + kt) * 3) + kf;
                                acc += kConv2Weight[w_idx] * conv1_[idx3(in_ch, t + kt, f + kf, 126, 26)];
                            }
                        }
                    }
                    pooled = std::max(pooled, elu(acc));
                }
                conv2_[idx3(out_ch, t, f_pool, kOutputFrames, 8)] = pooled;
            }
        }
    }

    // conv_3: Conv2d(16, 16, 1x8, valid) + ELU, no pooling.
    for (int out_ch = 0; out_ch < kFilters; ++out_ch) {
        for (int t = 0; t < kOutputFrames; ++t) {
            float acc = kConv3Bias[out_ch];
            for (int in_ch = 0; in_ch < kFilters; ++in_ch) {
                for (int kf = 0; kf < 8; ++kf) {
                    const int w_idx = (out_ch * kFilters + in_ch) * 8 + kf;
                    acc += kConv3Weight[w_idx] * conv2_[idx3(in_ch, t, kf, kOutputFrames, 8)];
                }
            }
            tcn_a_[idx2(out_ch, t, kOutputFrames)] = elu(acc);
            skip_[idx2(out_ch, t, kOutputFrames)] = 0.0f;
        }
    }

    const float* current = tcn_a_.data();
    float* next = tcn_b_.data();

    // Exact ResBlock sequence:
    // res 1x1 + conv_1(dilation) + conv_2(2*dilation), concat, ELU,
    // conv_3 1x1, residual add. PyTorch padding="same" is zero padding.
    for (int layer = 0; layer < kTcnLayers; ++layer) {
        const int dilation = 1 << layer;
        const int dilation2 = dilation * 2;
        const float* res_w = &kTcnResWeight[layer * kFilters * kFilters];
        const float* res_b = &kTcnResBias[layer * kFilters];
        const float* c1_w = &kTcnConv1Weight[layer * kFilters * kFilters * kTcnKernel];
        const float* c1_b = &kTcnConv1Bias[layer * kFilters];
        const float* c2_w = &kTcnConv2Weight[layer * kFilters * kFilters * kTcnKernel];
        const float* c2_b = &kTcnConv2Bias[layer * kFilters];
        const float* c3_w = &kTcnConv3Weight[layer * kFilters * (2 * kFilters)];
        const float* c3_b = &kTcnConv3Bias[layer * kFilters];

        for (int out_ch = 0; out_ch < kFilters; ++out_ch) {
            for (int t = 0; t < kOutputFrames; ++t) {
                float acc1 = c1_b[out_ch];
                float acc2 = c2_b[out_ch];
                for (int in_ch = 0; in_ch < kFilters; ++in_ch) {
                    for (int k = 0; k < kTcnKernel; ++k) {
                        const int centered = k - (kTcnKernel / 2);
                        const int t1 = t + centered * dilation;
                        const int t2 = t + centered * dilation2;
                        const int w_idx = (out_ch * kFilters + in_ch) * kTcnKernel + k;
                        if (t1 >= 0 && t1 < kOutputFrames) {
                            acc1 += c1_w[w_idx] * current[idx2(in_ch, t1, kOutputFrames)];
                        }
                        if (t2 >= 0 && t2 < kOutputFrames) {
                            acc2 += c2_w[w_idx] * current[idx2(in_ch, t2, kOutputFrames)];
                        }
                    }
                }
                branch1_[idx2(out_ch, t, kOutputFrames)] = acc1;
                branch2_[idx2(out_ch, t, kOutputFrames)] = acc2;
            }
        }

        for (int out_ch = 0; out_ch < kFilters; ++out_ch) {
            for (int t = 0; t < kOutputFrames; ++t) {
                float residual = res_b[out_ch];
                float combined = c3_b[out_ch];
                for (int in_ch = 0; in_ch < kFilters; ++in_ch) {
                    residual += res_w[out_ch * kFilters + in_ch] * current[idx2(in_ch, t, kOutputFrames)];

                    const float b1 = elu(branch1_[idx2(in_ch, t, kOutputFrames)]);
                    const float b2 = elu(branch2_[idx2(in_ch, t, kOutputFrames)]);
                    combined += c3_w[out_ch * (2 * kFilters) + in_ch] * b1;
                    combined += c3_w[out_ch * (2 * kFilters) + kFilters + in_ch] * b2;
                }

                const float y = residual + combined;
                next[idx2(out_ch, t, kOutputFrames)] = y;
                skip_[idx2(out_ch, t, kOutputFrames)] += combined;
            }
        }

        const float* old_current = current;
        current = next;
        next = (old_current == tcn_a_.data()) ? tcn_a_.data() : tcn_b_.data();
    }

    // mir-core applies ELU to final x, but the beat/downbeat heads use x, not
    // the summed skip tensor.
    for (int t = 0; t < kOutputFrames; ++t) {
        float beat_logit = kBeatDenseBias[0];
        float downbeat_logit = kDownbeatDenseBias[0];
        for (int ch = 0; ch < kFilters; ++ch) {
            const float x = elu(current[idx2(ch, t, kOutputFrames)]);
            beat_logit += kBeatDenseWeight[ch] * x;
            downbeat_logit += kDownbeatDenseWeight[ch] * x;
        }
        output[t].beat = sigmoid(beat_logit);
        output[t].downbeat = sigmoid(downbeat_logit);
    }
}

}  // namespace mir_core_mcu
