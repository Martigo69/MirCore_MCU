#include "beatnet.h"

namespace mir_core_mcu::beatnet {

template class BeatNetCrnn<272, 150, 2>;
template class BeatNetCrnn<288, 150, 4>;

}  // namespace mir_core_mcu::beatnet
