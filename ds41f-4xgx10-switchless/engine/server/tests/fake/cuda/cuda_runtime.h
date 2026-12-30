#pragma once
// Just enough of CUDA for a host compiler to build the server (../../serve.cpp, cmd.cpp): no GPU, no toolkit.
#include <cstddef>
#include <cstdint>
typedef struct CUstream_st* cudaStream_t; typedef struct CUevent_st* cudaEvent_t;
typedef struct CUgraphExec_st* cudaGraphExec_t; typedef struct CUgraph_st* cudaGraph_t; typedef struct CUgraphNode_st* cudaGraphNode_t;
typedef unsigned long long cudaGraphConditionalHandle;
struct float2{float x,y;}; struct float4{float x,y,z,w;}; struct uint2{unsigned x,y;}; struct uint4{unsigned x,y,z,w;}; struct int2{int x,y;}; struct dim3{unsigned x,y,z;};
enum cudaError_t { cudaSuccess=0 };
enum { cudaDevAttrIntegrated=18, cudaDeviceScheduleMask=7, cudaDeviceScheduleYield=2 };
inline const char* cudaGetErrorString(cudaError_t){return "stub";}
inline cudaError_t cudaMemGetInfo(size_t* f,size_t* t){*f=*t=1ull<<36;return cudaSuccess;}
inline cudaError_t cudaDeviceGetAttribute(int* v,int,int){*v=1;return cudaSuccess;}
inline cudaError_t cudaGetDevice(int* d){*d=0;return cudaSuccess;} inline cudaError_t cudaSetDevice(int){return cudaSuccess;}
inline cudaError_t cudaGetDeviceFlags(unsigned* f){*f=0;return cudaSuccess;} inline cudaError_t cudaSetDeviceFlags(unsigned){return cudaSuccess;}
inline cudaError_t cudaFree(void*){return cudaSuccess;}
#define __host__
#define __device__
#define __global__
#define __forceinline__ inline
struct cudaLaunchAttribute { int id; union { int programmaticStreamSerializationAllowed; int sharedMemCarveout; } val; };
struct cudaLaunchConfig_t { dim3 gridDim, blockDim; size_t dynamicSmemBytes; cudaStream_t stream; cudaLaunchAttribute* attrs; unsigned numAttrs; };
enum { cudaLaunchAttributeProgrammaticStreamSerialization = 1, cudaLaunchAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared = 100 };
template <class... A> cudaError_t cudaLaunchKernelEx(A&&...) { return cudaSuccess; }
