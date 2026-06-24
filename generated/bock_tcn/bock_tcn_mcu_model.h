#pragma once

namespace bock_tcn_mcu_model {

constexpr int kInputFrames = 128;
constexpr int kOutputFrames = 124;
constexpr int kFreqBins = 81;
constexpr int kFilters = 16;
constexpr int kTcnLayers = 11;
constexpr int kTcnKernel = 5;

extern const float kConv1Weight[kFilters * 3 * 3];
extern const float kConv1Bias[kFilters];
extern const float kConv2Weight[kFilters * kFilters * 3 * 3];
extern const float kConv2Bias[kFilters];
extern const float kConv3Weight[kFilters * kFilters * 8];
extern const float kConv3Bias[kFilters];

extern const float kTcnResWeight[kTcnLayers * kFilters * kFilters];
extern const float kTcnResBias[kTcnLayers * kFilters];
extern const float kTcnConv1Weight[kTcnLayers * kFilters * kFilters * kTcnKernel];
extern const float kTcnConv1Bias[kTcnLayers * kFilters];
extern const float kTcnConv2Weight[kTcnLayers * kFilters * kFilters * kTcnKernel];
extern const float kTcnConv2Bias[kTcnLayers * kFilters];
extern const float kTcnConv3Weight[kTcnLayers * kFilters * (2 * kFilters)];
extern const float kTcnConv3Bias[kTcnLayers * kFilters];

extern const float kBeatDenseWeight[kFilters];
extern const float kBeatDenseBias[1];
extern const float kDownbeatDenseWeight[kFilters];
extern const float kDownbeatDenseBias[1];

}  // namespace bock_tcn_mcu_model
