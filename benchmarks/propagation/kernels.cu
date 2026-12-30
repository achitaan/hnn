// Fixed-weight, unit-impulse sums only. No firing decisions or plasticity.
// Build with g++ -x c++ for CPU only, nvcc for both. See run.py.
#include <algorithm>
#include <cstdint>

extern "C" void fanout(int n, int batch, int active, const int *ids,
                       const int *start, const int *post, const float *weight, float *out) {
    for (int b = 0; b < batch; ++b) {
        float *y = out + b * n;
        std::fill_n(y, n, 0.0f);
        for (int i = 0; i < active; ++i) {
            int pre = ids[b * active + i];
            if (start) {
                for (int j = start[pre]; j < start[pre + 1]; ++j)
                    y[post[j]] += weight[j];
            } else {
                // Dense rows, but only for the sources that actually fired.
                const float *row = weight + pre * n;
                for (int j = 0; j < n; ++j) y[j] += row[j];
            }
        }
    }
}

#ifdef __CUDACC__
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cusparse.h>

#define CHECK(call) do { int status = int(call); if (status != 0) \
    throw std::runtime_error(std::string(#call) + " returned " + std::to_string(status)); } while (0)

namespace {
constexpr int BLOCK = 8;
constexpr int TILE = 256;
enum Method { DENSE, CSR, BSR, ACTIVE, ACTIVE_DENSE };

// A warp owns one disjoint range of destinations. Each source has at most
// one edge to each destination. Finish its additions before the next source
// can touch the same entries. No atomics or reordering of active sources.
__global__ void active_sparse(int n, int active, const int *ids, const int *start,
                              const int *post, const float *weight, float *out) {
    const int tile = blockIdx.x;
    const int lane = threadIdx.x;
    float *y = out + blockIdx.y * n;
    for (int j = tile * TILE + lane; j < (tile + 1) * TILE && j < n; j += 32)
        y[j] = 0;
    __syncwarp();
    for (int i = 0; i < active; ++i) {
        int row = ids[blockIdx.y * active + i] * gridDim.x + tile;
        for (int j = start[row] + lane; j < start[row + 1]; j += 32)
            y[post[j]] += weight[j];
        __syncwarp();
    }
}

__global__ void active_dense(int n, int active, const int *ids, const float *weight, float *out) {
    int post = blockIdx.x * blockDim.x + threadIdx.x;
    if (post >= n) return;
    float sum = 0;
    for (int i = 0; i < active; ++i)
        sum += weight[ids[blockIdx.y * active + i] * n + post];
    out[blockIdx.y * n + post] = sum;
}

template <class T> struct Buffer {
    T *p = nullptr;
    explicit Buffer(size_t count, const T *host = nullptr) {
        if (!count) return;
        CHECK(cudaMalloc(&p, count * sizeof(T)));
        if (host) CHECK(cudaMemcpy(p, host, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Buffer() { if (p) cudaFree(p); }
};

struct Handles {
    cublasHandle_t blas;
    cusparseHandle_t sparse;
    cudaEvent_t begin, end;
    Handles() {
        CHECK(cublasCreate(&blas));
        CHECK(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));  // no TF32
        CHECK(cusparseCreate(&sparse));
        CHECK(cudaEventCreate(&begin));
        CHECK(cudaEventCreate(&end));
    }
    ~Handles() {
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
        cusparseDestroy(sparse);
        cublasDestroy(blas);
    }
};

Handles &handles() {
    static Handles h;
    return h;
}

struct Descriptors {
    cusparseSpMatDescr_t w = nullptr;
    cusparseDnMatDescr_t x = nullptr, y = nullptr;
    cusparseMatDescr_t block = nullptr;
    ~Descriptors() {
        if (w) cusparseDestroySpMat(w);
        if (x) cusparseDestroyDnMat(x);
        if (y) cusparseDestroyDnMat(y);
        if (block) cusparseDestroyMatDescr(block);
    }
};

using Clock = std::chrono::steady_clock;
double elapsed_us(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}
}  // namespace

extern "C" int gpu_info(char *message) {
    try {
        handles();  // keep context and library startup out of per-matrix preparation
        cudaDeviceProp prop;
        int runtime, driver;
        CHECK(cudaGetDeviceProperties(&prop, 0));
        CHECK(cudaRuntimeGetVersion(&runtime));
        CHECK(cudaDriverGetVersion(&driver));
        std::snprintf(message, 512, "%s, SM %d.%d, CUDA runtime %d, driver API %d",
                      prop.name, prop.major, prop.minor, runtime, driver);
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(message, 512, "%s", e.what());
        return 1;
    }
}

// stats = setup, number of changed repeats, resident samples, round-trip samples.
// GPU matrices are column-major X[n,batch] and Y[n,batch]. Dense W is row-major.
extern "C" int gpu_bench(int method, int n, int batch, int active, int nnz,
                         const int *start, const int *index, const float *values,
                         const void *input, float *output, int samples, int repeats,
                         double *stats, char *message) {
    try {
        Handles &h = handles();
        const auto setup = Clock::now();
        const int tiles = (n + TILE - 1) / TILE;
        const int rows = method == ACTIVE ? n * tiles : method == BSR ? n / BLOCK : n;
        const int entries = method == BSR ? nnz * BLOCK * BLOCK : nnz;
        const int inputs = batch * (method >= ACTIVE ? active : n);
        const size_t xbytes = sizeof(float) * inputs, ybytes = sizeof(float) * batch * n;
        Buffer<int> ptr(start ? rows + 1 : 0, start), col(index ? nnz : 0, index);
        Buffer<float> w(entries, values), x(inputs), y(batch * n);
        const float alpha = 1.0f, beta = 0.0f;
        Descriptors d;
        size_t bytes = 0;
        if (method == CSR) {
            CHECK(cusparseCreateCsr(&d.w, n, n, nnz, ptr.p, col.p, w.p, CUSPARSE_INDEX_32I,
                                    CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
            CHECK(cusparseCreateDnMat(&d.x, n, batch, n, x.p, CUDA_R_32F, CUSPARSE_ORDER_COL));
            CHECK(cusparseCreateDnMat(&d.y, n, batch, n, y.p, CUDA_R_32F, CUSPARSE_ORDER_COL));
            CHECK(cusparseSpMM_bufferSize(h.sparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                  CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, d.w, d.x, &beta, d.y,
                  CUDA_R_32F, CUSPARSE_SPMM_CSR_ALG1, &bytes));
        } else if (method == BSR) {
            CHECK(cusparseCreateMatDescr(&d.block));  // general, zero-based
        }
        Buffer<char> workspace(bytes);
        CHECK(cudaDeviceSynchronize());
        stats[0] = elapsed_us(setup);

        auto compute = [&]() {
            switch (method) {
            case DENSE:
                CHECK(cublasSgemm(h.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, batch, n,
                                   &alpha, w.p, n, x.p, n, &beta, y.p, n));
                break;
            case CSR:
                CHECK(cusparseSpMM(h.sparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                      CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, d.w, d.x, &beta, d.y,
                      CUDA_R_32F, CUSPARSE_SPMM_CSR_ALG1, workspace.p));
                break;
            case BSR:
                CHECK(cusparseSbsrmm(h.sparse, CUSPARSE_DIRECTION_ROW,
                      CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                      rows, batch, rows, nnz, &alpha, d.block, w.p, ptr.p, col.p, BLOCK,
                      x.p, n, &beta, y.p, n));
                break;
            case ACTIVE:
                active_sparse<<<dim3(tiles, batch), 32>>>(n, active, reinterpret_cast<int *>(x.p),
                                                          ptr.p, col.p, w.p, y.p);
                break;
            case ACTIVE_DENSE:
                active_dense<<<dim3(tiles, batch), TILE>>>(n, active, reinterpret_cast<int *>(x.p), w.p, y.p);
                break;
            }
        };
        auto round_trip = [&]() {
            CHECK(cudaMemcpy(x.p, input, xbytes, cudaMemcpyHostToDevice));
            compute();
            CHECK(cudaMemcpy(output, y.p, ybytes, cudaMemcpyDeviceToHost));
        };
        for (int i = 0; i < 3; ++i) round_trip();
        const std::vector<float> first(output, output + batch * n);
        stats[1] = 0;
        for (int i = 0; i < samples; ++i) {
            CHECK(cudaEventRecord(h.begin));
            for (int r = 0; r < repeats; ++r) compute();
            CHECK(cudaEventRecord(h.end));
            CHECK(cudaEventSynchronize(h.end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, h.begin, h.end));
            stats[2 + i] = 1000.0 * ms / repeats;
            const auto wall = Clock::now();
            round_trip();
            stats[2 + samples + i] = elapsed_us(wall);
            stats[1] += std::memcmp(first.data(), output, ybytes) != 0;
        }
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(message, 512, "%s", e.what());
        return 1;
    }
}
#endif
