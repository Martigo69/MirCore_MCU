#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace mir_core_mcu {

inline float relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

inline float elu(float x) {
    return x >= 0.0f ? x : std::exp(x) - 1.0f;
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float gelu(float x) {
    constexpr float kSqrt2 = 1.4142135623730951f;
    return 0.5f * x * (1.0f + std::erf(x / kSqrt2));
}

inline void softmax(const float* input, float* output, int size) {
    float max_value = input[0];
    for (int i = 1; i < size; ++i) {
        max_value = std::max(max_value, input[i]);
    }

    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        output[i] = std::exp(input[i] - max_value);
        sum += output[i];
    }

    const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int i = 0; i < size; ++i) {
        output[i] *= inv_sum;
    }
}

inline void dense(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int input_size,
    int output_size) {
    for (int out = 0; out < output_size; ++out) {
        float acc = bias ? bias[out] : 0.0f;
        for (int in = 0; in < input_size; ++in) {
            acc += weight[out * input_size + in] * input[in];
        }
        output[out] = acc;
    }
}

inline void batch_norm_1d_inference(
    float* values,
    int channels,
    int spatial_size,
    const float* gamma,
    const float* beta,
    const float* running_mean,
    const float* running_var,
    float eps = 1.0e-5f) {
    for (int ch = 0; ch < channels; ++ch) {
        const float scale = gamma[ch] / std::sqrt(running_var[ch] + eps);
        const float offset = beta[ch] - running_mean[ch] * scale;
        for (int i = 0; i < spatial_size; ++i) {
            values[ch * spatial_size + i] = values[ch * spatial_size + i] * scale + offset;
        }
    }
}

inline void max_pool_1d(
    const float* input,
    float* output,
    int channels,
    int input_width,
    int kernel,
    int stride) {
    const int output_width = (input_width - kernel) / stride + 1;
    for (int ch = 0; ch < channels; ++ch) {
        for (int x = 0; x < output_width; ++x) {
            float m = input[ch * input_width + x * stride];
            for (int k = 1; k < kernel; ++k) {
                m = std::max(m, input[ch * input_width + x * stride + k]);
            }
            output[ch * output_width + x] = m;
        }
    }
}

inline void conv1d_valid(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int in_channels,
    int out_channels,
    int input_width,
    int kernel) {
    const int output_width = input_width - kernel + 1;
    for (int out_ch = 0; out_ch < out_channels; ++out_ch) {
        for (int x = 0; x < output_width; ++x) {
            float acc = bias ? bias[out_ch] : 0.0f;
            for (int in_ch = 0; in_ch < in_channels; ++in_ch) {
                for (int k = 0; k < kernel; ++k) {
                    const int w_idx = (out_ch * in_channels + in_ch) * kernel + k;
                    acc += weight[w_idx] * input[in_ch * input_width + x + k];
                }
            }
            output[out_ch * output_width + x] = acc;
        }
    }
}

inline void lstm_step(
    const float* input,
    const float* weight_ih,
    const float* weight_hh,
    const float* bias_ih,
    const float* bias_hh,
    float* hidden,
    float* cell,
    int input_size,
    int hidden_size) {
    for (int h = 0; h < hidden_size; ++h) {
        float gates[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int gate = 0; gate < 4; ++gate) {
            const int row = gate * hidden_size + h;
            float acc = bias_ih ? bias_ih[row] : 0.0f;
            acc += bias_hh ? bias_hh[row] : 0.0f;
            for (int i = 0; i < input_size; ++i) {
                acc += weight_ih[row * input_size + i] * input[i];
            }
            for (int i = 0; i < hidden_size; ++i) {
                acc += weight_hh[row * hidden_size + i] * hidden[i];
            }
            gates[gate] = acc;
        }

        const float i_gate = sigmoid(gates[0]);
        const float f_gate = sigmoid(gates[1]);
        const float g_gate = std::tanh(gates[2]);
        const float o_gate = sigmoid(gates[3]);
        cell[h] = f_gate * cell[h] + i_gate * g_gate;
        hidden[h] = o_gate * std::tanh(cell[h]);
    }
}

}  // namespace mir_core_mcu
