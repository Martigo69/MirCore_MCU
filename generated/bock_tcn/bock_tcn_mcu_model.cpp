#include "bock_tcn_mcu_model.h"

namespace bock_tcn_mcu_model {

const float kConv1Weight[kFilters * 3 * 3] = {};
const float kConv1Bias[kFilters] = {};
const float kConv2Weight[kFilters * kFilters * 3 * 3] = {};
const float kConv2Bias[kFilters] = {};
const float kConv3Weight[kFilters * kFilters * 8] = {};
const float kConv3Bias[kFilters] = {};

const float kTcnResWeight[kTcnLayers * kFilters * kFilters] = {};
const float kTcnResBias[kTcnLayers * kFilters] = {};
const float kTcnConv1Weight[kTcnLayers * kFilters * kFilters * kTcnKernel] = {};
const float kTcnConv1Bias[kTcnLayers * kFilters] = {};
const float kTcnConv2Weight[kTcnLayers * kFilters * kFilters * kTcnKernel] = {};
const float kTcnConv2Bias[kTcnLayers * kFilters] = {};
const float kTcnConv3Weight[kTcnLayers * kFilters * (2 * kFilters)] = {};
const float kTcnConv3Bias[kTcnLayers * kFilters] = {};

const float kBeatDenseWeight[kFilters] = {};
const float kBeatDenseBias[1] = {};
const float kDownbeatDenseWeight[kFilters] = {};
const float kDownbeatDenseBias[1] = {};

}  // namespace bock_tcn_mcu_model
