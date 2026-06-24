#pragma once

#include <array>

namespace mir_core_mcu {

struct BockTcnFrameOutput {
    float beat = 0.0f;
    float downbeat = 0.0f;
};

class BockTcnMcu {
public:
    static constexpr int kInputFrames = 128;
    static constexpr int kFreqBins = 81;
    static constexpr int kOutputFrames = kInputFrames - 4;
    static constexpr int kFilters = 16;
    static constexpr int kTcnLayers = 11;
    static constexpr int kTcnKernel = 5;

    BockTcnMcu();

    void reset();

    // Faithful BockTCN forward pass for a fixed MCU window:
    // input shape:  (time=128, freq=81)
    // output shape: (time=124), matching mir-core's valid Conv2D frontend.
    void processWindow(
        const float features[kInputFrames][kFreqBins],
        BockTcnFrameOutput output[kOutputFrames]);

private:
    // Conv frontend buffers:
    // conv1: 128x81 -> 126x79 -> maxpool freq -> 126x26
    // conv2: 126x26 -> 124x24 -> maxpool freq -> 124x8
    // conv3: 124x8 -> 124x1
    std::array<float, kFilters * 126 * 26> conv1_{};
    std::array<float, kFilters * 124 * 8> conv2_{};
    std::array<float, kFilters * kOutputFrames> tcn_a_{};
    std::array<float, kFilters * kOutputFrames> tcn_b_{};
    std::array<float, kFilters * kOutputFrames> branch1_{};
    std::array<float, kFilters * kOutputFrames> branch2_{};
    std::array<float, kFilters * kOutputFrames> skip_{};

    static int idx3(int c, int t, int x, int t_size, int x_size);
    static int idx2(int c, int t, int t_size);
};

}  // namespace mir_core_mcu
