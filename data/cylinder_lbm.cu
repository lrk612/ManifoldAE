// Double-precision CUDA implementation of the D2Q9 update order in cy.py.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

constexpr int NX = 420, NY = 180, CELLS = NX * NY;
constexpr int CROPPED_X = NX - 40, CROPPED_CELLS = CROPPED_X * NY;
constexpr double PI = 3.1415926535897932384626433832795;
constexpr double INLET_SPEED = .04, OMEGA = 1. / (3. * INLET_SPEED * 20. / 200. + .5);

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

__device__ double inlet_velocity(int y) {
    return INLET_SPEED * (1. + 1.e-4 * sin(2. * PI * y / (NY - 1)));
}

__device__ double equilibrium(double rho, double ux, double uy, int q) {
    const int px = 1 - q / 3, py = 1 - q % 3;
    const double weight = (px == 0 ? 2. / 3. : 1. / 6.) * (py == 0 ? 2. / 3. : 1. / 6.);
    const double cu = 3. * (px * ux + py * uy);
    return rho * weight * (1. + cu + .5 * cu * cu - 1.5 * (ux * ux + uy * uy));
}

__global__ void initialize(double* populations, double perturbation) {
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= CELLS) return;
    const int x = cell / NY, y = cell % NY;
    const double ux = inlet_velocity(y);
    const double uy = INLET_SPEED * perturbation * sin(2. * PI * x / NX) * cos(2. * PI * y / NY);
    for (int q = 0; q < 9; ++q) populations[q * CELLS + cell] = equilibrium(1., ux, uy, q);
}

__global__ void step(const double* current, double* next, float* snapshot) {
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= CELLS) return;
    const int x = cell / NY, y = cell % NY;
    double f[9], rho = 0., ux = 0., uy = 0.;
    #pragma unroll
    for (int q = 0; q < 9; ++q) {
        const int px = 1 - q / 3, py = 1 - q % 3;
        const int source_cell = (x == NX - 1 && px == -1) ? cell - NY : cell;
        f[q] = current[q * CELLS + source_cell];
        rho += f[q];
        ux += px * f[q];
        uy += py * f[q];
    }
    ux /= rho;
    uy /= rho;
    if (x == 0) {
        ux = inlet_velocity(y);
        uy = 0.;
        rho = (1. / (1. - ux)) * (f[3] + f[4] + f[5] + 2. * (f[6] + f[7] + f[8]));
    }
    if (snapshot && x >= 40) {
        const int cropped = cell - 40 * NY;
        snapshot[cropped] = static_cast<float>(ux);
        snapshot[CROPPED_CELLS + cropped] = static_cast<float>(uy);
    }
    const int rx = x - NX / 4, ry = y - NY / 2;
    const bool solid = rx * rx + ry * ry < 20 * 20;
    double eq[9];
    #pragma unroll
    for (int q = 0; q < 9; ++q) eq[q] = equilibrium(rho, ux, uy, q);
    if (x == 0) {
        #pragma unroll
        for (int q = 0; q < 3; ++q) f[q] = eq[q] + f[8 - q] - eq[8 - q];
    }
    #pragma unroll
    for (int q = 0; q < 9; ++q) {
        int nx = x + 1 - q / 3, ny = y + 1 - q % 3;
        nx = nx < 0 ? nx + NX : (nx >= NX ? nx - NX : nx);
        ny = ny < 0 ? ny + NY : (ny >= NY ? ny - NY : ny);
        next[q * CELLS + nx * NY + ny] = solid ? f[8 - q] : f[q] - OMEGA * (f[q] - eq[q]);
    }
}

int main(int argc, char** argv) {
    if (argc != 6) return 2;
    const int samples = std::atoi(argv[2]), burn = std::atoi(argv[3]), stride = std::atoi(argv[4]);
    const double perturbation = std::atof(argv[5]);
    if (samples < 1 || burn < 0 || stride < 1) return 2;
    try {
        std::ofstream file(argv[1], std::ios::binary);
        if (!file) throw std::runtime_error("unable to open snapshot file");
        double *current, *next;
        float* snapshot;
        check(cudaMalloc(&current, 9 * CELLS * sizeof(double)));
        check(cudaMalloc(&next, 9 * CELLS * sizeof(double)));
        check(cudaMalloc(&snapshot, 2 * CROPPED_CELLS * sizeof(float)));
        std::vector<float> host(2 * CROPPED_CELLS);
        const int threads = 128, blocks = (CELLS + threads - 1) / threads;
        initialize<<<blocks, threads>>>(current, perturbation);
        for (int k = 0; k <= burn + (samples - 1) * stride; ++k) {
            const bool save = k >= burn && (k - burn) % stride == 0;
            step<<<blocks, threads>>>(current, next, save ? snapshot : nullptr);
            std::swap(current, next);
            if (save) {
                check(cudaMemcpy(host.data(), snapshot, host.size() * sizeof(float), cudaMemcpyDeviceToHost));
                file.write(reinterpret_cast<const char*>(host.data()), host.size() * sizeof(float));
                if (!file) throw std::runtime_error("unable to write snapshot");
                const int completed = 1 + (k - burn) / stride;
                if (completed == 1 || completed % 50 == 0 || completed == samples) {
                    std::cout << "Cylinder frames " << completed << '/' << samples << std::endl;
                }
            }
        }
        check(cudaGetLastError());
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << std::endl;
        return 1;
    }
}
