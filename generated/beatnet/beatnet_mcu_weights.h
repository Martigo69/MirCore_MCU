#pragma once

#include "../../src/mir_core_mcu/models/beatnet/beatnet.h"
#include "beatnet_mcu_model.h"

namespace mir_core_mcu::beatnet {

inline BeatNetCRNN::Weights baselineModel1Weights() {
    BeatNetCRNN::Weights weights;
    weights.conv1_weight = beatnet_mcu_model::kConv1Weight;
    weights.conv1_bias = beatnet_mcu_model::kConv1Bias;
    weights.linear0_weight = beatnet_mcu_model::kLinear0Weight;
    weights.linear0_bias = beatnet_mcu_model::kLinear0Bias;
    weights.lstm_weight_ih[0] = beatnet_mcu_model::kLstmWeightIhL0;
    weights.lstm_weight_hh[0] = beatnet_mcu_model::kLstmWeightHhL0;
    weights.lstm_bias_ih[0] = beatnet_mcu_model::kLstmBiasIhL0;
    weights.lstm_bias_hh[0] = beatnet_mcu_model::kLstmBiasHhL0;
    weights.lstm_weight_ih[1] = beatnet_mcu_model::kLstmWeightIhL1;
    weights.lstm_weight_hh[1] = beatnet_mcu_model::kLstmWeightHhL1;
    weights.lstm_bias_ih[1] = beatnet_mcu_model::kLstmBiasIhL1;
    weights.lstm_bias_hh[1] = beatnet_mcu_model::kLstmBiasHhL1;
    weights.output_weight = beatnet_mcu_model::kLinearWeight;
    weights.output_bias = beatnet_mcu_model::kLinearBias;
    return weights;
}

}  // namespace mir_core_mcu::beatnet
