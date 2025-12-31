//#include <cstdio>
//#include <cuda_runtime.h>
//
//// 这是基于“边角料法”的，请把他改成基于“网格跨步循环”的：10 分
//__global__ void fill_sin(int* arr, int n) {
//    int i = blockIdx.x * blockDim.x + threadIdx.x;
//    if (i < n) return;
//    arr[i] = sinf(i);
//}
