// cascade probe: per-card effective memory read bandwidth, and small-message copy latency
// (16 KB = one token's hidden state with 4 hyper-connection streams in bf16).
// Build: nvcc -O3 -arch=native bw_probe.cu -o bw_probe
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

__global__ void read_kernel(const float4* __restrict__ p, size_t n, float* out) {
    float acc = 0.f;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        float4 v = p[i]; acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 12345.f) *out = acc;   // keeps the loads live
}

static float median(std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main() {
    int nd = 0; CK(cudaGetDeviceCount(&nd));
    const size_t bytes = 1ull << 30, small = 16 << 10;
    printf("# read bandwidth (1 GiB buffer, median of 20)\n");
    for (int d = 0; d < nd; ++d) {
        cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, d)); CK(cudaSetDevice(d));
        float4* buf; float* out; CK(cudaMalloc(&buf, bytes)); CK(cudaMalloc(&out, 4)); CK(cudaMemset(buf, 0, bytes));
        int sms = pr.multiProcessorCount;
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        std::vector<float> t;
        for (int i = 0; i < 22; ++i) {
            cudaEventRecord(a); read_kernel<<<sms * 8, 256>>>(buf, bytes / 16, out); cudaEventRecord(b);
            CK(cudaEventSynchronize(b)); float ms; cudaEventElapsedTime(&ms, a, b); if (i >= 2) t.push_back(ms);
        }
        double peak = 2.0 * pr.memoryClockRate * 1e3 * (pr.memoryBusWidth / 8) / 1e9;   // GB/s
        double gbs = bytes / (median(t) * 1e-3) / 1e9;
        // empty-kernel launch time: the fixed cost each graph node pays
        std::vector<float> lt;
        for (int i = 0; i < 50; ++i) { cudaEventRecord(a); read_kernel<<<1, 32>>>(buf, 0, out); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); lt.push_back(ms); }
        printf("dev %d %-28s pcie bus %02x  read %6.1f GB/s  (spec ~%5.0f, %3.0f%%)  empty kernel %.1f us\n",
               d, pr.name, pr.pciBusID, gbs, peak, 100 * gbs / peak, median(lt) * 1e3);
        cudaFree(buf); cudaFree(out);
    }
    printf("# 16 KB copy latency, median of 200 (pinned host <-> device, device -> device)\n");
    void* host; CK(cudaMallocHost(&host, small));
    std::vector<void*> dbuf(nd);
    for (int d = 0; d < nd; ++d) { CK(cudaSetDevice(d)); CK(cudaMalloc(&dbuf[d], small)); }
    auto lat = [&](auto fn) { std::vector<float> v; for (int i = 0; i < 200; ++i) { cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a); fn(); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); v.push_back(ms * 1e3f); cudaEventDestroy(a); cudaEventDestroy(b);} return median(v); };
    for (int d = 0; d < nd; ++d) {
        CK(cudaSetDevice(d));
        printf("dev %d  H2D %.1f us  D2H %.1f us", d, lat([&]{ cudaMemcpyAsync(dbuf[d], host, small, cudaMemcpyHostToDevice); }),
                                                    lat([&]{ cudaMemcpyAsync(host, dbuf[d], small, cudaMemcpyDeviceToHost); }));
        for (int e = 0; e < nd; ++e) if (e != d) {
            int can = 0; cudaDeviceCanAccessPeer(&can, d, e);
            printf("  ->%d %.1f us%s", e, lat([&]{ cudaMemcpyPeerAsync(dbuf[e], e, dbuf[d], d, small); }), can ? " (p2p)" : "");
        }
        printf("\n");
    }
    return 0;
}
