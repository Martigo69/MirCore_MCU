#pragma once

#include <cstddef>

namespace beatnet_mcu_model {

constexpr int kModelId = 1;
constexpr int kInputSize = 272;
constexpr int kConvKernel = 10;
constexpr int kConvChannels = 2;
constexpr int kPooledLength = 131;
constexpr int kLinear0In = 262;
constexpr int kHiddenSize = 150;
constexpr int kLstmLayers = 2;
constexpr int kOutputSize = 3;

// conv1.weight, shape [2, 1, 10]
extern const float kConv1Weight[20];
// conv1.bias, shape [2]
extern const float kConv1Bias[2];
// linear0.weight, shape [150, 262]
extern const float kLinear0Weight[39300];
// linear0.bias, shape [150]
extern const float kLinear0Bias[150];
// lstm.weight_ih_l0, shape [600, 150]
extern const float kLstmWeightIhL0[90000];
// lstm.weight_hh_l0, shape [600, 150]
extern const float kLstmWeightHhL0[90000];
// lstm.bias_ih_l0, shape [600]
extern const float kLstmBiasIhL0[600];
// lstm.bias_hh_l0, shape [600]
extern const float kLstmBiasHhL0[600];
// lstm.weight_ih_l1, shape [600, 150]
extern const float kLstmWeightIhL1[90000];
// lstm.weight_hh_l1, shape [600, 150]
extern const float kLstmWeightHhL1[90000];
// lstm.bias_ih_l1, shape [600]
extern const float kLstmBiasIhL1[600];
// lstm.bias_hh_l1, shape [600]
extern const float kLstmBiasHhL1[600];
// linear.weight, shape [3, 150]
extern const float kLinearWeight[450];
// linear.bias, shape [3]
extern const float kLinearBias[3];

}  // namespace beatnet_mcu_model
