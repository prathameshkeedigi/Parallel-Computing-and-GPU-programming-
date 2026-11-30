
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#define TILE 32
#define BLK 16

#define CHECK(call) do { \
    cudaError_t cudaStatus = (call); \
    if (cudaStatus != cudaSuccess) { \
        fprintf(stderr, "CUDA error: %s (%s:%d)\n", \
                cudaGetErrorString(cudaStatus), __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

// PART A - UNCOALESCED MATRIX TRANSPOSE
__global__ void transposeNaive(const float *in, float *out, int N)
{
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    if (x < N && y < N)
        out[x * N + y] = in[y * N + x];
}

// PART A - COALESCED MATRIX TRANSPOSE
__global__ void transposeCoalesced(const float *in, float *out, int N)
{
    __shared__ float tile[TILE][TILE + 1];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    if (x < N && y < N)
        tile[threadIdx.y][threadIdx.x] = in[y * N + x];

    __syncthreads();

    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;

    if (x < N && y < N)
        out[y * N + x] = tile[threadIdx.x][threadIdx.y];
}

// PART B - NAIVE MATRIX MULTIPLICATION
__global__ void matMulNaive(const float *A, const float *B,
                            float *C, int N)
{
    int row = blockIdx.y * BLK + threadIdx.y;
    int col = blockIdx.x * BLK + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;

        for (int k = 0; k < N; k++)
            sum += A[row * N + k] * B[k * N + col];

        C[row * N + col] = sum;
    }
}

// TIME A TRANSPOSE KERNEL
float timeTranspose(bool coalesced, dim3 grid, dim3 block,
                    const float *input, float *output,
                    int N, int repetitions)
{
    cudaEvent_t startEvent, stopEvent;

    CHECK(cudaEventCreate(&startEvent));
    CHECK(cudaEventCreate(&stopEvent));

    if (coalesced)
        transposeCoalesced<<<grid, block>>>(input, output, N);
    else
        transposeNaive<<<grid, block>>>(input, output, N);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaEventRecord(startEvent));

    for (int r = 0; r < repetitions; r++) {
        if (coalesced)
            transposeCoalesced<<<grid, block>>>(input, output, N);
        else
            transposeNaive<<<grid, block>>>(input, output, N);
    }

    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stopEvent));
    CHECK(cudaEventSynchronize(stopEvent));

    float elapsedMs = 0.0f;
    CHECK(cudaEventElapsedTime(&elapsedMs, startEvent, stopEvent));

    CHECK(cudaEventDestroy(startEvent));
    CHECK(cudaEventDestroy(stopEvent));

    return elapsedMs / repetitions;
}

// VERIFY TRANSPOSE RESULT
bool checkTranspose(const float *input, const float *output, int N)
{
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            if (output[j * N + i] != input[i * N + j])
                return false;
        }
    }

    return true;
}

// VERIFY MATRIX MULTIPLICATION RESULT
bool checkMatMul(const float *A, const float *B,
                 const float *C, int N)
{
    for (int t = 0; t < 20; t++) {
        int i = rand() % N;
        int j = rand() % N;

        double reference = 0.0;

        for (int k = 0; k < N; k++)
            reference += (double)A[i * N + k] * B[k * N + j];

        double difference = fabs(reference - C[i * N + j]);

        if (difference > 1e-3 * fabs(reference) + 1e-3)
            return false;
    }

    return true;
}

// MAIN PROGRAM
int main(int argc, char **argv)
{
    int NT = 4096;
    int NM = 1024;

    if (argc > 1) NT = atoi(argv[1]);
    if (argc > 2) NM = atoi(argv[2]);

    if (NT <= 0 || NM <= 0) {
        fprintf(stderr, "Matrix sizes must be positive.\n");
        return EXIT_FAILURE;
    }

    cudaDeviceProp deviceProperties;
    CHECK(cudaGetDeviceProperties(&deviceProperties, 0));

    printf("GPU: %s (compute capability %d.%d)\n",
           deviceProperties.name,
           deviceProperties.major,
           deviceProperties.minor);

    // MATRIX TRANSPOSE

    size_t transposeBytes = (size_t)NT * NT * sizeof(float);

    float *hostInput = (float *)malloc(transposeBytes);
    float *hostOutput = (float *)malloc(transposeBytes);

    if (!hostInput || !hostOutput) {
        fprintf(stderr, "Host memory allocation failed.\n");
        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < (size_t)NT * NT; i++)
        hostInput[i] = (float)(i % 1000);

    float *deviceInput, *deviceOutput;

    CHECK(cudaMalloc(&deviceInput, transposeBytes));
    CHECK(cudaMalloc(&deviceOutput, transposeBytes));

    CHECK(cudaMemcpy(deviceInput, hostInput, transposeBytes,
                     cudaMemcpyHostToDevice));

    dim3 transposeBlock(TILE, TILE);
    dim3 transposeGrid((NT + TILE - 1) / TILE,
                       (NT + TILE - 1) / TILE);

    float naiveTime = timeTranspose(
        false, transposeGrid, transposeBlock,
        deviceInput, deviceOutput, NT, 20);

    CHECK(cudaMemcpy(hostOutput, deviceOutput, transposeBytes,
                     cudaMemcpyDeviceToHost));

    bool naivePass = checkTranspose(hostInput, hostOutput, NT);

    float coalescedTime = timeTranspose(
        true, transposeGrid, transposeBlock,
        deviceInput, deviceOutput, NT, 20);

    CHECK(cudaMemcpy(hostOutput, deviceOutput, transposeBytes,
                     cudaMemcpyDeviceToHost));

    bool coalescedPass = checkTranspose(hostInput, hostOutput, NT);

    double naiveBandwidth =
        2.0 * transposeBytes / (naiveTime * 1e6);

    double coalescedBandwidth =
        2.0 * transposeBytes / (coalescedTime * 1e6);

    printf("\n=== PART A: MATRIX TRANSPOSE (N = %d) ===\n", NT);

    printf("Uncoalesced : %8.3f ms | %7.1f GB/s | %s\n",
           naiveTime, naiveBandwidth,
           naivePass ? "PASS" : "FAIL");

    printf("Coalesced   : %8.3f ms | %7.1f GB/s | %s\n",
           coalescedTime, coalescedBandwidth,
           coalescedPass ? "PASS" : "FAIL");

    printf("Speedup (uncoalesced / coalesced) = %.2fx\n",
           naiveTime / coalescedTime);

    // NAIVE MATRIX MULTIPLICATION

    size_t matrixBytes = (size_t)NM * NM * sizeof(float);

    float *hostA = (float *)malloc(matrixBytes);
    float *hostB = (float *)malloc(matrixBytes);
    float *hostC = (float *)malloc(matrixBytes);

    if (!hostA || !hostB || !hostC) {
        fprintf(stderr, "Host memory allocation failed.\n");
        return EXIT_FAILURE;
    }

    srand(1234);

    for (size_t i = 0; i < (size_t)NM * NM; i++) {
        hostA[i] = rand() / (float)RAND_MAX;
        hostB[i] = rand() / (float)RAND_MAX;
    }

    float *deviceA, *deviceB, *deviceC;

    CHECK(cudaMalloc(&deviceA, matrixBytes));
    CHECK(cudaMalloc(&deviceB, matrixBytes));
    CHECK(cudaMalloc(&deviceC, matrixBytes));

    CHECK(cudaMemcpy(deviceA, hostA, matrixBytes,
                     cudaMemcpyHostToDevice));

    CHECK(cudaMemcpy(deviceB, hostB, matrixBytes,
                     cudaMemcpyHostToDevice));

    dim3 matrixBlock(BLK, BLK);
    dim3 matrixGrid((NM + BLK - 1) / BLK,
                    (NM + BLK - 1) / BLK);

    cudaEvent_t matrixStartEvent, matrixStopEvent;

    CHECK(cudaEventCreate(&matrixStartEvent));
    CHECK(cudaEventCreate(&matrixStopEvent));

    matMulNaive<<<matrixGrid, matrixBlock>>>(
        deviceA, deviceB, deviceC, NM);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    int repetitions = 5;

    CHECK(cudaEventRecord(matrixStartEvent));

    for (int r = 0; r < repetitions; r++)
        matMulNaive<<<matrixGrid, matrixBlock>>>(
            deviceA, deviceB, deviceC, NM);

    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(matrixStopEvent));
    CHECK(cudaEventSynchronize(matrixStopEvent));

    float totalMs = 0.0f;

    CHECK(cudaEventElapsedTime(
        &totalMs, matrixStartEvent, matrixStopEvent));

    float matrixTime = totalMs / repetitions;

    CHECK(cudaMemcpy(hostC, deviceC, matrixBytes,
                     cudaMemcpyDeviceToHost));

    bool matrixPass = checkMatMul(hostA, hostB, hostC, NM);

    double gflops =
        2.0 * NM * NM * (double)NM / (matrixTime * 1e6);

    printf("\n=== PART B: NAIVE MATRIX MULTIPLICATION (N = %d) ===\n",
           NM);

    printf("Naive matmul: %8.3f ms | %7.1f GFLOPS | %s\n",
           matrixTime, gflops,
           matrixPass ? "PASS" : "FAIL");

    // SUMMARY

    printf("\n=== SUMMARY ===\n");
    printf("Transpose uncoalesced : %.3f ms\n", naiveTime);
    printf("Transpose coalesced   : %.3f ms\n", coalescedTime);
    printf("Naive matmul          : %.3f ms\n", matrixTime);

    // CLEANUP

    CHECK(cudaEventDestroy(matrixStartEvent));
    CHECK(cudaEventDestroy(matrixStopEvent));

    CHECK(cudaFree(deviceInput));
    CHECK(cudaFree(deviceOutput));
    CHECK(cudaFree(deviceA));
    CHECK(cudaFree(deviceB));
    CHECK(cudaFree(deviceC));

    free(hostInput);
    free(hostOutput);
    free(hostA);
    free(hostB);
    free(hostC);

    return EXIT_SUCCESS;
}
