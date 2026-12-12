#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

constexpr int GRID = 128;
constexpr int CELLS = GRID * GRID;
constexpr int WIDTH = 2 * CELLS;
constexpr double INV_DX2 = double((GRID - 1) * (GRID - 1)) / double(GRID * GRID);

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

template<int Stage>
__global__ void rk_stage(const double* base, const double* current, double* next,
                         double* accumulated, double dt) {
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = cell / GRID;
    const int col = cell % GRID;
    const int north = ((row + 1) & (GRID - 1)) * GRID + col;
    const int south = ((row - 1) & (GRID - 1)) * GRID + col;
    const int east = row * GRID + ((col + 1) & (GRID - 1));
    const int west = row * GRID + ((col - 1) & (GRID - 1));
    const double u = current[cell];
    const double v = current[cell + CELLS];
    const double du = (current[north] + current[south] + current[east] + current[west] - 4 * u)
                      * INV_DX2 + u - u * u * u - v;
    const double dv = (current[north + CELLS] + current[south + CELLS] + current[east + CELLS]
                       + current[west + CELLS] - 4 * v) * INV_DX2 + .5 * (u - v);
    if constexpr (Stage == 3) {
        next[cell] = base[cell] + dt / 6 * (accumulated[cell] + du);
        next[cell + CELLS] = base[cell + CELLS] + dt / 6 * (accumulated[cell + CELLS] + dv);
    } else {
        if constexpr (Stage == 0) {
            accumulated[cell] = du;
            accumulated[cell + CELLS] = dv;
        } else {
            accumulated[cell] += 2 * du;
            accumulated[cell + CELLS] += 2 * dv;
        }
        constexpr double fraction = Stage == 2 ? 1. : .5;
        next[cell] = base[cell] + fraction * dt * du;
        next[cell + CELLS] = base[cell + CELLS] + fraction * dt * dv;
    }
}

int main(int argc, char** argv) {
    if (argc != 8) {
        std::fprintf(stderr, "Expected start, frames, endpoint, step, burn steps, count, stride\n");
        return 1;
    }
    const double dt = std::atof(argv[4]);
    const int warmup = std::atoi(argv[5]);
    const int frames = std::atoi(argv[6]);
    const int stride = std::atoi(argv[7]);
    std::FILE* input = std::fopen(argv[1], "rb");
    std::FILE* output = std::fopen(argv[2], "wb");
    std::FILE* endpoint = std::fopen(argv[3], "wb");
    std::vector<double> host(WIDTH);
    std::vector<float> snapshot(WIDTH);
    if (!input || !output || !endpoint || dt <= 0 || stride <= 0 || frames < 1 || warmup < 0
        || std::fread(host.data(), sizeof(double), WIDTH, input) != WIDTH) return 1;
    std::fclose(input);

    constexpr size_t bytes = WIDTH * sizeof(double);
    double *state, *middle1, *middle2, *accumulated;
    check(cudaMalloc(&state, bytes));
    check(cudaMalloc(&middle1, bytes));
    check(cudaMalloc(&middle2, bytes));
    check(cudaMalloc(&accumulated, bytes));
    check(cudaMemcpy(state, host.data(), bytes, cudaMemcpyHostToDevice));
    const int last_step = warmup + (frames - 1) * stride;
    for (int step = 0; step <= last_step; ++step) {
        if (step >= warmup && (step - warmup) % stride == 0) {
            check(cudaMemcpy(host.data(), state, bytes, cudaMemcpyDeviceToHost));
            for (int i = 0; i < WIDTH; ++i) snapshot[i] = float(host[i]);
            if (std::fwrite(snapshot.data(), sizeof(float), WIDTH, output) != WIDTH) return 1;
        }
        if (step == last_step) break;
        rk_stage<0><<<CELLS / 128, 128>>>(state, state, middle1, accumulated, dt);
        rk_stage<1><<<CELLS / 128, 128>>>(state, middle1, middle2, accumulated, dt);
        rk_stage<2><<<CELLS / 128, 128>>>(state, middle2, middle1, accumulated, dt);
        rk_stage<3><<<CELLS / 128, 128>>>(state, middle1, middle2, accumulated, dt);
        std::swap(state, middle2);
    }
    check(cudaGetLastError());
    if (std::fwrite(host.data(), sizeof(double), WIDTH, endpoint) != WIDTH) return 1;
    std::fclose(output);
    std::fclose(endpoint);
    return 0;
}
