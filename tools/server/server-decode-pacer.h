#pragma once

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>

#if defined(__linux__) && !defined(__ANDROID__)
#include <dlfcn.h>
#endif

// Optional process-local pacing. Never changes platform power limits or
// fan settings. A missing sensor disables pacing, including on Windows.
class server_decode_pacer {
    using clock = std::chrono::steady_clock;
    std::string sensor;
    int target = 0;
    int gpu_target = 0;
#if defined(__linux__) && !defined(__ANDROID__)
    void * nvml = nullptr;
    void * device = nullptr;
    int (*temperature)(void *, int, unsigned *) = nullptr;
    int (*shutdown_nvml)() = nullptr;

    void init_gpu() {
        const char * value = std::getenv("TURINGSERVE_GPU_TARGET_C");
        if (!value) { return; }
        char * end = nullptr;
        const long degrees = std::strtol(value, &end, 10);
        if (*end || degrees < 50 || degrees > 95) { return; }
        nvml = dlopen("libnvidia-ml.so.1", RTLD_LOCAL | RTLD_LAZY);
        if (!nvml) { return; }
        auto init = reinterpret_cast<int (*)()>(dlsym(nvml, "nvmlInit_v2"));
        auto handle = reinterpret_cast<int (*)(unsigned, void **)>(dlsym(nvml, "nvmlDeviceGetHandleByIndex_v2"));
        auto stop = reinterpret_cast<int (*)()>(dlsym(nvml, "nvmlShutdown"));
        temperature = reinterpret_cast<decltype(temperature)>(dlsym(nvml, "nvmlDeviceGetTemperature"));
        if (init && stop && handle && temperature && init() == 0) {
            shutdown_nvml = stop;
            if (handle(0, &device) == 0) { gpu_target = int(degrees); }
        }
    }
#endif
    int delay_us = 0;
    clock::time_point next_poll{};

public:
    server_decode_pacer() {
#if defined(__linux__) && !defined(__ANDROID__)
        init_gpu();
        const char * value = std::getenv("TURINGSERVE_CPU_TARGET_C");
        if (!value) {
            return;
        }
        char * end = nullptr;
        const long degrees = std::strtol(value, &end, 10);
        if (*end || degrees < 50 || degrees > 100) {
            return;
        }
        for (int i = 0; i < 128; ++i) {
            const auto zone = "/sys/class/thermal/thermal_zone" + std::to_string(i);
            std::string name;
            if (std::ifstream(zone + "/type") >> name && name == "x86_pkg_temp") {
                sensor = zone + "/temp";
                target = int(degrees) * 1000;
                break;
            }
        }
#endif
    }

    server_decode_pacer(const server_decode_pacer &) = delete;
    server_decode_pacer & operator=(const server_decode_pacer &) = delete;
    ~server_decode_pacer() {
#if defined(__linux__) && !defined(__ANDROID__)
        if (shutdown_nvml) { shutdown_nvml(); }
        if (nvml) { dlclose(nvml); }
#endif
    }

    static int pause_us(int millidegrees, int target_milli) {
        if (millidegrees < 0 || millidegrees > 150000 || target_milli <= 0) {
            return 0;
        }
        return std::min(20000, std::max(0, millidegrees - target_milli) * 2);
    }

    void pace() {
        if (sensor.empty() && !gpu_target) {
            return;
        }
        const auto now = clock::now();
        if (now >= next_poll) {
            next_poll = now + std::chrono::milliseconds(200);
            int temp = 0;
            delay_us = !sensor.empty() && (std::ifstream(sensor) >> temp) ? pause_us(temp, target) : 0;
#if defined(__linux__) && !defined(__ANDROID__)
            unsigned gpu = 0;
            if (gpu_target && temperature(device, 0, &gpu) == 0 && gpu <= 150) {
                delay_us = std::max(delay_us, pause_us(int(gpu) * 1000, gpu_target * 1000));
            }
#endif
        }
        if (delay_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
        }
    }
};
