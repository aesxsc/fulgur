#include "fulgur.h"

const char *fg_version_string(void) {
    return FULGUR_VERSION_STRING;
}

uint32_t fg_build_features(void) {
    uint32_t features = 0;
#ifdef FG_CUDA
    features |= FG_FEATURE_CUDA;
#endif
#ifdef FG_CUDA_DEVICE_API
    features |= FG_FEATURE_CUDA_DEVICE_API;
#endif
#ifdef FG_BWT
    features |= FG_FEATURE_CUDA_MAX_RATIO;
#endif
    return features;
}
