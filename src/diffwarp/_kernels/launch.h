// What the CUDA files share to launch a kernel.
#pragma once

#include <ATen/ATen.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace diffwarp {

const int THREADS = 256;  // of a block

inline unsigned blocks_for(const int64_t total) {
    const int64_t blocks = (total + THREADS - 1) / THREADS;
    TORCH_CHECK(blocks <= 2147483647LL, "diffwarp kernels: too many points for one call");
    return (unsigned)blocks;
}

inline void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    TORCH_CHECK(error == cudaSuccess, "diffwarp kernels: ", what, " failed: ", cudaGetErrorString(error));
}

}  // namespace diffwarp
