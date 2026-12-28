// Standalone host timing diagnostic. No CUDA, model or timer configuration.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sys/prctl.h>
#include <time.h>
#endif

using namespace std::chrono;

static long long stamp_ns() {
#ifdef __linux__
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return -1;
    }
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
#else
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
#endif
}

int main() {
#ifdef __linux__
    timespec res{};
    if (clock_getres(CLOCK_MONOTONIC, &res) != 0) {
        return 1;
    }
    std::printf("clock=CLOCK_MONOTONIC resolution_ns=%lld slack_ns=%d\n",
                res.tv_sec * 1000000000LL + res.tv_nsec, prctl(PR_GET_TIMERSLACK, 0L, 0L, 0L, 0L));
#else
    std::puts("clock=steady_clock resolution_ns=unknown slack_ns=unknown");
#endif
    constexpr int rounds = 1000;
    constexpr std::array<int, 3> requests = {50, 100, 150};
    std::array<std::vector<long long>, 3> samples;
    for (auto & series : samples) {
        series.reserve(6 * rounds);
    }
    const auto cutoff = steady_clock::now() + seconds(10);
    // Each duration occurs twice in each position across the six permutations.
    for (int round = -10; round < rounds; ++round) {
        std::array<int, 3> order = {0, 1, 2};
        do {
            for (int i : order) {
                const int nap_us = requests[i];
                const auto start = stamp_ns();
                std::this_thread::sleep_for(std::chrono::microseconds(nap_us));
                const auto end = stamp_ns();
                if (start < 0 || end < start || steady_clock::now() >= cutoff) {
                    std::fputs("clock error or time budget exceeded\n", stderr);
                    return 1;
                }
                if (round >= 0) {
                    samples[i].push_back(end - start);
                }
            }
        } while (std::next_permutation(order.begin(), order.end()));
    }
    std::puts("request_us,count,median_us,p95_us,p99_us,max_us");
    for (size_t i = 0; i < samples.size(); ++i) {
        auto & v = samples[i];
        std::sort(v.begin(), v.end());
        const auto n = v.size();
        std::printf("%d,%zu,%.4f,%.3f,%.3f,%.3f\n", requests[i], n,
                    (v[n/2-1] + v[n/2])/2000.0, v[95*n/100-1]/1000.0,
                    v[99*n/100-1]/1000.0, v.back()/1000.0);
    }
}
