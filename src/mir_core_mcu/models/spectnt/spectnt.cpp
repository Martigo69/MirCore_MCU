#include "spectnt.h"

#include <algorithm>
#include <cmath>

#include "../../runtime/tensor_ops.h"
#include "../../runtime/transformer_ops.h"

namespace mir_core_mcu::spectnt {
namespace {

int idx3(int c, int f, int t, int freq, int frames) {
    return (c * freq + f) * frames + t;
}

int spec_idx(int t, int f, int c) {
    return (t * SpecTntMcu::kFreqWithToken + f) * SpecTntMcu::kChannels + c;
}

float batch_norm_value(float x, int ch, const float* gamma, const float* beta, const float* mean, const float* var) {
    const float scale = gamma[ch] / std::sqrt(var[ch] + 1.0e-5f);
    return x * scale + (beta[ch] - mean[ch] * scale);
}

float conv2d_same_value(
    const float* input,
    int in_channels,
    int in_freq,
    int in_frames,
    int out_ch,
    int f,
    int t,
    const float* weight,
    const float* bias) {
    float acc = bias ? bias[out_ch] : 0.0f;
    for (int ic = 0; ic < in_channels; ++ic) {
        for (int kf = 0; kf < 3; ++kf) {
            const int inf = f + kf - 1;
            if (inf < 0 || inf >= in_freq) {
                continue;
            }
            for (int kt = 0; kt < 3; ++kt) {
                const int intt = t + kt - 1;
                if (intt < 0 || intt >= in_frames) {
                    continue;
                }
                const int w = ((out_ch * in_channels + ic) * 3 + kf) * 3 + kt;
                acc += weight[w] * input[idx3(ic, inf, intt, in_freq, in_frames)];
            }
        }
    }
    return acc;
}

void res2d_maxpool_block(
    const float* input,
    float* output,
    int in_channels,
    int out_channels,
    int in_freq,
    int in_frames,
    int pool_freq,
    int pool_time,
    const Res2DLayerWeights& weights) {
    const int out_freq = in_freq / pool_freq;
    const int out_frames = in_frames / pool_time;

    for (int oc = 0; oc < out_channels; ++oc) {
        for (int pf = 0; pf < out_freq; ++pf) {
            for (int pt = 0; pt < out_frames; ++pt) {
                float pooled = -3.402823466e+38f;
                for (int df = 0; df < pool_freq; ++df) {
                    const int f = pf * pool_freq + df;
                    for (int dt = 0; dt < pool_time; ++dt) {
                        const int t = pt * pool_time + dt;

                        float conv2 = weights.conv2_bias ? weights.conv2_bias[oc] : 0.0f;
                        for (int mid = 0; mid < out_channels; ++mid) {
                            for (int kf = 0; kf < 3; ++kf) {
                                const int mf = f + kf - 1;
                                if (mf < 0 || mf >= in_freq) {
                                    continue;
                                }
                                for (int kt = 0; kt < 3; ++kt) {
                                    const int mt = t + kt - 1;
                                    if (mt < 0 || mt >= in_frames) {
                                        continue;
                                    }
                                    float conv1 = conv2d_same_value(
                                        input,
                                        in_channels,
                                        in_freq,
                                        in_frames,
                                        mid,
                                        mf,
                                        mt,
                                        weights.conv1_weight,
                                        weights.conv1_bias);
                                    conv1 = relu(batch_norm_value(
                                        conv1,
                                        mid,
                                        weights.bn1_gamma,
                                        weights.bn1_beta,
                                        weights.bn1_mean,
                                        weights.bn1_var));
                                    const int w = ((oc * out_channels + mid) * 3 + kf) * 3 + kt;
                                    conv2 += weights.conv2_weight[w] * conv1;
                                }
                            }
                        }
                        conv2 = batch_norm_value(
                            conv2,
                            oc,
                            weights.bn2_gamma,
                            weights.bn2_beta,
                            weights.bn2_mean,
                            weights.bn2_var);

                        float residual = 0.0f;
                        if (in_channels == out_channels) {
                            residual = input[idx3(oc, f, t, in_freq, in_frames)];
                        } else {
                            residual = conv2d_same_value(
                                input,
                                in_channels,
                                in_freq,
                                in_frames,
                                oc,
                                f,
                                t,
                                weights.conv3_weight,
                                weights.conv3_bias);
                            residual = batch_norm_value(
                                residual,
                                oc,
                                weights.bn3_gamma,
                                weights.bn3_beta,
                                weights.bn3_mean,
                                weights.bn3_var);
                        }

                        pooled = std::max(pooled, relu(residual + conv2));
                    }
                }
                output[idx3(oc, pf, pt, out_freq, out_frames)] = pooled;
            }
        }
    }
}

void transformer_encoder(
    float* x,
    int tokens,
    int model_dim,
    int heads,
    int ff_dim,
    const SpecTntTransformerWeights& weights,
    float* q,
    float* k,
    float* v,
    float* scores,
    float* attn,
    float* ff_scratch) {
    for (int tok = 0; tok < tokens; ++tok) {
        layer_norm(
            x + tok * model_dim,
            weights.norm1_gamma,
            weights.norm1_beta,
            attn + tok * model_dim,
            model_dim);
    }
    multi_head_attention(
        attn,
        attn,
        attn,
        tokens,
        tokens,
        model_dim,
        heads,
        weights.q_weight,
        weights.q_bias,
        weights.k_weight,
        weights.k_bias,
        weights.v_weight,
        weights.v_bias,
        q,
        k,
        v,
        scores,
        attn);
    for (int i = 0; i < tokens * model_dim; ++i) {
        x[i] += attn[i];
    }

    for (int tok = 0; tok < tokens; ++tok) {
        float ff_out[256] = {};
        layer_norm(
            x + tok * model_dim,
            weights.norm2_gamma,
            weights.norm2_beta,
            attn + tok * model_dim,
            model_dim);
        positional_feed_forward(
            attn + tok * model_dim,
            weights.ff1_weight,
            weights.ff1_bias,
            weights.ff2_weight,
            weights.ff2_bias,
            ff_scratch,
            ff_out,
            model_dim,
            ff_dim,
            true);
        for (int d = 0; d < model_dim; ++d) {
            x[tok * model_dim + d] += ff_out[d];
        }
    }
}

}  // namespace

void SpecTntMcu::frontend(
    const float features[kInputChannels][kInputFreq][kInputFrames],
    const SpecTntWeights& weights) {
    // This fixed frontend targets the released beat config:
    // input [6,128,312] -> pool (2,2), (2,2), (2,1) -> [256,16,78].
    // For compactness this runtime keeps the residual branch behavior, but uses
    // direct 3x3 same-convolution loops instead of a generic tensor class.
    std::array<float, kInputChannels * kInputFreq * kInputFrames> input{};
    for (int c = 0; c < kInputChannels; ++c) {
        const float scale = weights.input_bn_gamma[c] / std::sqrt(weights.input_bn_var[c] + 1.0e-5f);
        const float offset = weights.input_bn_beta[c] - weights.input_bn_mean[c] * scale;
        for (int f = 0; f < kInputFreq; ++f) {
            for (int t = 0; t < kInputFrames; ++t) {
                input[idx3(c, f, t, kInputFreq, kInputFrames)] = features[c][f][t] * scale + offset;
            }
        }
    }

    static std::array<float, kChannels * 64 * 156> layer1{};
    static std::array<float, kChannels * 32 * 78> layer2{};

    res2d_maxpool_block(
        input.data(),
        layer1.data(),
        kInputChannels,
        kChannels,
        kInputFreq,
        kInputFrames,
        2,
        2,
        weights.frontend_layers[0]);
    res2d_maxpool_block(
        layer1.data(),
        layer2.data(),
        kChannels,
        kChannels,
        64,
        156,
        2,
        2,
        weights.frontend_layers[1]);
    res2d_maxpool_block(
        layer2.data(),
        frontend_.data(),
        kChannels,
        kChannels,
        32,
        78,
        2,
        1,
        weights.frontend_layers[2]);
}

void SpecTntMcu::runBlock(const SpecTntBlockWeights& weights) {
    spec_next_.fill(0.0f);
    temp_next_.fill(0.0f);

    // spec_in = spec_in + pad(D_to_K(temp_in), frequency padding before).
    for (int t = 0; t < kTimes; ++t) {
        float projected_k[kChannels] = {};
        dense(temp_.data() + t * kEmbedDim, weights.d_to_k_weight, weights.d_to_k_bias, projected_k, kEmbedDim, kChannels);
        for (int c = 0; c < kChannels; ++c) {
            spec_[spec_idx(t, 0, c)] += projected_k[c];
        }
    }

    // Spectral transformer: for each time, tokens=channels, model_dim=F+1.
    for (int t = 0; t < kTimes; ++t) {
        float spectral_tokens[kChannels * kFreqWithToken] = {};
        for (int c = 0; c < kChannels; ++c) {
            float freq_vector[kFreqWithToken] = {};
            for (int f = 0; f < kFreqWithToken; ++f) {
                freq_vector[f] = spec_[spec_idx(t, f, c)];
            }
            dense(
                freq_vector,
                weights.spectral_linear_in_weight,
                weights.spectral_linear_in_bias,
                spectral_projected_.data() + c * kSpectralDim,
                kFreqWithToken,
                kSpectralDim);
        }
        transformer_encoder(
            spectral_projected_.data(),
            kChannels,
            kSpectralDim,
            4,
            64,
            weights.spectral_encoder,
            spectral_q_.data(),
            spectral_k_.data(),
            spectral_v_.data(),
            spectral_scores_.data(),
            spectral_attn_.data(),
            transformer_scratch_.data());
        for (int c = 0; c < kChannels; ++c) {
            dense(
                spectral_projected_.data() + c * kSpectralDim,
                weights.spectral_linear_out_weight,
                weights.spectral_linear_out_bias,
                spectral_tokens + c * kFreqWithToken,
                kSpectralDim,
                kFreqWithToken);
        }
        for (int f = 0; f < kFreqWithToken; ++f) {
            for (int c = 0; c < kChannels; ++c) {
                spec_next_[spec_idx(t, f, c)] = spectral_tokens[c * kFreqWithToken + f];
            }
        }
    }

    // temp_in = temp_in + K_to_D(spec_out[:, :, :1, :])
    for (int t = 0; t < kTimes; ++t) {
        float projected_d[kEmbedDim] = {};
        dense(&spec_next_[spec_idx(t, 0, 0)], weights.k_to_d_weight, weights.k_to_d_bias, projected_d, kChannels, kEmbedDim);
        for (int d = 0; d < kEmbedDim; ++d) {
            temp_[t * kEmbedDim + d] += projected_d[d];
        }
    }

    // Temporal transformer: tokens=embed_dim, model_dim=time.
    for (int d = 0; d < kEmbedDim; ++d) {
        float time_vector[kTimes] = {};
        for (int t = 0; t < kTimes; ++t) {
            time_vector[t] = temp_[t * kEmbedDim + d];
        }
        dense(
            time_vector,
            weights.temporal_linear_in_weight,
            weights.temporal_linear_in_bias,
            temporal_projected_.data() + d * kTemporalDim,
            kTimes,
            kTemporalDim);
    }
    transformer_encoder(
        temporal_projected_.data(),
        kEmbedDim,
        kTemporalDim,
        8,
        256,
        weights.temporal_encoder,
        temporal_q_.data(),
        temporal_k_.data(),
        temporal_v_.data(),
        temporal_scores_.data(),
        temporal_attn_.data(),
        transformer_scratch_.data());
    for (int d = 0; d < kEmbedDim; ++d) {
        float time_vector[kTimes] = {};
        dense(
            temporal_projected_.data() + d * kTemporalDim,
            weights.temporal_linear_out_weight,
            weights.temporal_linear_out_bias,
            time_vector,
            kTemporalDim,
            kTimes);
        for (int t = 0; t < kTimes; ++t) {
            temp_next_[t * kEmbedDim + d] = time_vector[t];
        }
    }

    spec_ = spec_next_;
    temp_ = temp_next_;
}

void SpecTntMcu::processWindow(
    const float features[kInputChannels][kInputFreq][kInputFrames],
    const SpecTntWeights& weights,
    SpecTntFrameOutput output[kTimes]) {
    frontend(features, weights);

    for (int t = 0; t < kTimes; ++t) {
        for (int c = 0; c < kChannels; ++c) {
            spec_[spec_idx(t, 0, c)] = weights.fct ? weights.fct[(t * kChannels) + c] : 0.0f;
        }
        for (int f = 0; f < kFreq; ++f) {
            for (int c = 0; c < kChannels; ++c) {
                spec_[spec_idx(t, f + 1, c)] = frontend_[idx3(c, f, t, kFreq, kTimes)];
            }
        }
        for (int f = 0; f < kFreqWithToken; ++f) {
            for (int c = 0; c < kChannels; ++c) {
                spec_[spec_idx(t, f, c)] += weights.fpe ? weights.fpe[(f * kChannels) + c] : 0.0f;
            }
        }
        for (int d = 0; d < kEmbedDim; ++d) {
            temp_[t * kEmbedDim + d] = weights.te ? weights.te[t * kEmbedDim + d] : 0.0f;
        }
    }

    for (int block = 0; block < kBlocks; ++block) {
        runBlock(weights.blocks[block]);
    }

    for (int t = 0; t < kTimes; ++t) {
        float logits[3] = {};
        dense(temp_.data() + t * kEmbedDim, weights.linear_out_weight, weights.linear_out_bias, logits, kEmbedDim, 3);
        float probs[3] = {};
        softmax(logits, probs, 3);
        output[t].beat = probs[0];
        output[t].downbeat = probs[1];
        output[t].nonbeat = probs[2];
    }
}

}  // namespace mir_core_mcu::spectnt
