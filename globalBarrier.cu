#include <stdio.h>
#include <cuda_runtime.h>

__device__ int barrierCount = 0;
__device__ int barrierFlag = 0;

__device__ void globalBarrier()
{
    // Step 1: Synchronize all threads within each block
    __syncthreads();

    // Only one thread from each block participates
    if (threadIdx.x == 0)
    {
        // Step 2: Increment the number of blocks that reached the barrier
        int count = atomicAdd(&barrierCount, 1);

        // Step 3: If this is the last block, release everyone
        if (count == gridDim.x - 1)
        {
            atomicExch(&barrierFlag, 1);
        }
    }

    // Step 4: Wait until the last block arrives
    while (barrierFlag == 0)
    {
        // Spin
    }

    // Step 5: Synchronize threads within each block again
    __syncthreads();
}

__global__ void kernel()
{
    printf("Before barrier: Block %d, Thread %d\n",
           blockIdx.x, threadIdx.x);

    // Our custom global barrier
    globalBarrier();

    printf("After barrier:  Block %d, Thread %d\n",
           blockIdx.x, threadIdx.x);
}

int main()
{
    int blocks = 4;
    int threadsPerBlock = 4;

    kernel<<<blocks, threadsPerBlock>>>();

    cudaDeviceSynchronize();

    return 0;
}