#include <cuda_runtime_api.h>

int main(void) {
    int devices = 0;
    const cudaError_t status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && devices == 0)) return 77;
    if (status != cudaSuccess) return 1;

    struct cudaDeviceProp properties;
    if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess) return 1;
    if (properties.major * 10 + properties.minor < 75) return 77;
    return 0;
}
