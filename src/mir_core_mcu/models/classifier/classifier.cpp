#include "classifier.h"

namespace mir_core_mcu::classifier {

template class ThreeBlockCnnClassifier<4, 128, 128, 32, 64, 128>;
template class ThreeBlockCnnClassifier<4, 60, 128, 16, 32, 64>;
template class BeatNetConvClassifier<4>;

}  // namespace mir_core_mcu::classifier
