#pragma once

#include "LightFieldLoader.hpp"

#ifdef __cplusplus
extern "C" {
#endif


void apply_dct_gpu(double *data,
                    int U, int V, int S, int T);


#ifdef __cplusplus
}
#endif
