#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>

#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int skuCount = 128;

struct Total {
    int units;
    int events;
};

struct AddTotals {
    __host__ __device__ Total operator()(Total a, Total b) const {
        return {a.units + b.units, a.events + b.events};
    }
};

int main(int argc, char** argv) {
    try {
        std::size_t end = 0;
        const int count = argc == 2 ? std::stoi(argv[1], &end) : 262144;
        if (argc > 2 || (argc == 2 && argv[1][end]) || count < 1 || count > 1000000) {
            throw std::invalid_argument("Usage: ./stock-ledger [events from 1 to 1000000]");
        }
        std::mt19937 rng(31);
        std::uniform_int_distribution<int> warehouse(0, 15), sku(0, skuCount - 1);
        std::uniform_int_distribution<int> delta(-8, 8);
        std::vector<int> keys(count);
        std::vector<Total> values(count);
        std::map<int, Total> reference;
        std::ofstream preview("movements-preview.csv");
        preview << "warehouse,sku,delta\n";
        for (int i = 0; i < count; ++i) {
            const int site = warehouse(rng), item = sku(rng);
            int units;
            do { units = delta(rng); } while (units == 0);
            const int key = site * skuCount + item;
            keys[i] = key;
            values[i] = {units, 1};
            reference[key].units += units;
            ++reference[key].events;
            if (i < 32) preview << site << ',' << item << ',' << units << '\n';
        }

        thrust::device_vector<int> deviceKeys(keys.begin(), keys.end()), resultKeys(count);
        thrust::device_vector<Total> deviceValues(values.begin(), values.end()), resultValues(count);
        thrust::sort_by_key(deviceKeys.begin(), deviceKeys.end(), deviceValues.begin());
        const auto resultEnd = thrust::reduce_by_key(deviceKeys.begin(), deviceKeys.end(),
            deviceValues.begin(), resultKeys.begin(), resultValues.begin(),
            thrust::equal_to<int>{}, AddTotals{});
        const auto groups = resultEnd.first - resultKeys.begin();
        const thrust::host_vector<int> sortedKeys(resultKeys.begin(), resultEnd.first);
        const thrust::host_vector<Total> totals(resultValues.begin(), resultEnd.second);

        std::ofstream balances("balances.csv");
        balances << "warehouse,sku,net_units,events\n";
        int mismatches = 0;
        auto expected = reference.begin();
        for (decltype(resultKeys.size()) i = 0; i < sortedKeys.size(); ++i) {
            const int key = sortedKeys[i];
            const auto [units, events] = totals[i];
            if (expected == reference.end() || expected->first != key ||
                expected->second.units != units || expected->second.events != events) ++mismatches;
            if (expected != reference.end()) ++expected;
            balances << key / skuCount << ',' << key % skuCount << ',' << units << ',' << events << '\n';
        }
        mismatches += static_cast<int>(std::distance(expected, reference.end()));
        preview.close();
        balances.close();
        if (!preview || !balances) throw std::runtime_error("Could not write output files");
        int device;
        cudaDeviceProp gpu{};
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaGetDeviceProperties(&gpu, device) != cudaSuccess) throw std::runtime_error("Could not read GPU details");
        std::cout << "GPU: " << gpu.name << "\nStock movements: " << count
                  << "\nWarehouse/SKU groups: " << groups << "\nCPU mismatches: " << mismatches << '\n';
        return mismatches != 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
