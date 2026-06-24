#pragma once

#include "beatnet.h"

namespace mir_core_mcu::beatnet {

template <int MaxHeads>
struct MultiHeadBeatNetWeights {
    const char* labels[MaxHeads] = {};
    BeatNetWeights<272, 150, 2> heads[MaxHeads] = {};
    int head_count = 0;
};

template <int MaxHeads>
class MultiHeadBeatNet {
public:
    void reset() {
        for (auto& model : models_) {
            model.reset();
        }
    }

    void processHead(
        int head_index,
        const float* features,
        int frames,
        const MultiHeadBeatNetWeights<MaxHeads>& weights,
        FrameClassOutput* output) {
        models_[head_index].processSequence(features, frames, weights.heads[head_index], output);
    }

private:
    BeatNetCRNN models_[MaxHeads];
};

}  // namespace mir_core_mcu::beatnet
