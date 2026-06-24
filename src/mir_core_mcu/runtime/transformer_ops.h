#pragma once

#include <algorithm>
#include <cmath>

#include "tensor_ops.h"

namespace mir_core_mcu {

inline void layer_norm(
    const float* input,
    const float* gamma,
    const float* beta,
    float* output,
    int features,
    float eps = 1.0e-5f) {
    float mean = 0.0f;
    for (int i = 0; i < features; ++i) {
        mean += input[i];
    }
    mean /= static_cast<float>(features);

    float var = 0.0f;
    for (int i = 0; i < features; ++i) {
        const float d = input[i] - mean;
        var += d * d;
    }
    var /= static_cast<float>(features);

    const float inv_std = 1.0f / std::sqrt(var + eps);
    for (int i = 0; i < features; ++i) {
        output[i] = (input[i] - mean) * inv_std * gamma[i] + beta[i];
    }
}

inline void positional_feed_forward(
    const float* input,
    const float* w1,
    const float* b1,
    const float* w2,
    const float* b2,
    float* scratch,
    float* output,
    int model_dim,
    int hidden_dim,
    bool use_gelu) {
    dense(input, w1, b1, scratch, model_dim, hidden_dim);
    for (int i = 0; i < hidden_dim; ++i) {
        scratch[i] = use_gelu ? gelu(scratch[i]) : relu(scratch[i]);
    }
    dense(scratch, w2, b2, output, hidden_dim, model_dim);
}

inline void multi_head_attention(
    const float* query,
    const float* key,
    const float* value,
    int query_steps,
    int key_steps,
    int model_dim,
    int heads,
    const float* wq,
    const float* bq,
    const float* wk,
    const float* bk,
    const float* wv,
    const float* bv,
    float* q_proj,
    float* k_proj,
    float* v_proj,
    float* score,
    float* output) {
    const int head_dim = model_dim / heads;
    for (int t = 0; t < query_steps; ++t) {
        dense(query + t * model_dim, wq, bq, q_proj + t * model_dim, model_dim, model_dim);
    }
    for (int t = 0; t < key_steps; ++t) {
        dense(key + t * model_dim, wk, bk, k_proj + t * model_dim, model_dim, model_dim);
        dense(value + t * model_dim, wv, bv, v_proj + t * model_dim, model_dim, model_dim);
    }

    for (int t = 0; t < query_steps * model_dim; ++t) {
        output[t] = 0.0f;
    }

    for (int head = 0; head < heads; ++head) {
        for (int tq = 0; tq < query_steps; ++tq) {
            for (int tk = 0; tk < key_steps; ++tk) {
                float acc = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    const int q_idx = tq * model_dim + head * head_dim + d;
                    const int k_idx = tk * model_dim + head * head_dim + d;
                    acc += q_proj[q_idx] * k_proj[k_idx];
                }
                score[tq * key_steps + tk] = acc / std::sqrt(static_cast<float>(head_dim));
            }
            softmax(score + tq * key_steps, score + tq * key_steps, key_steps);
            for (int d = 0; d < head_dim; ++d) {
                float acc = 0.0f;
                for (int tk = 0; tk < key_steps; ++tk) {
                    const int v_idx = tk * model_dim + head * head_dim + d;
                    acc += score[tq * key_steps + tk] * v_proj[v_idx];
                }
                output[tq * model_dim + head * head_dim + d] = acc;
            }
        }
    }
}

}  // namespace mir_core_mcu
