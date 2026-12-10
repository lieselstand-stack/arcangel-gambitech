#include <level_zero/ze_api.h>

#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void fail(const std::string &message) {
    throw std::runtime_error(message);
}

void check(ze_result_t result, const char *what) {
    if (result != ZE_RESULT_SUCCESS) {
        fail(std::string(what) + " failed with Level Zero result " +
             std::to_string(static_cast<unsigned int>(result)));
    }
}

double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

struct MemorySnapshot {
    long rssKb = -1;
    long pssKb = -1;
    long pinnedKb = -1;
    long minorFaults = 0;
    long majorFaults = 0;
};

long readStatusValue(const char *key) {
    std::ifstream input("/proc/self/status");
    std::string name;
    long value = -1;
    std::string unit;
    while (input >> name) {
        if (name == key) {
            input >> value >> unit;
            return value;
        }
        std::string rest;
        std::getline(input, rest);
    }
    return -1;
}

long readPssKb() {
    std::ifstream input("/proc/self/smaps_rollup");
    std::string name;
    while (input >> name) {
        if (name == "Pss:") {
            long value = -1;
            std::string unit;
            input >> value >> unit;
            return value;
        }
        std::string rest;
        std::getline(input, rest);
    }
    return -1;
}

MemorySnapshot snapshot() {
    MemorySnapshot result;
    result.rssKb = readStatusValue("VmRSS:");
    result.pinnedKb = readStatusValue("VmPin:");
    result.pssKb = readPssKb();
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        result.minorFaults = usage.ru_minflt;
        result.majorFaults = usage.ru_majflt;
    }
    return result;
}

void printSnapshot(const char *label) {
    const auto s = snapshot();
    std::cout << "[MEM] " << label
              << " VmRSS=" << s.rssKb << " kB"
              << " Pss=" << s.pssKb << " kB"
              << " VmPin=" << s.pinnedKb << " kB"
              << " minor_faults=" << s.minorFaults
              << " major_faults=" << s.majorFaults << '\n';
}

struct Options {
    size_t sizeMiB = 4;
    size_t windows = 2;
    size_t iterations = 20;
    size_t reuseCopies = 20;
};

size_t parseSize(const char *value, const char *name) {
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (!value[0] || !end || *end != '\0' || parsed == 0 ||
        parsed > static_cast<unsigned long long>(std::numeric_limits<size_t>::max())) {
        fail(std::string("invalid value for ") + name);
    }
    return static_cast<size_t>(parsed);
}

Options parseOptions(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (i + 1 >= argc) {
            fail("missing value after " + arg);
        }
        const size_t value = parseSize(argv[++i], arg.c_str());
        if (arg == "--size-mib") options.sizeMiB = value;
        else if (arg == "--windows") options.windows = value;
        else if (arg == "--iterations") options.iterations = value;
        else if (arg == "--reuse-copies") options.reuseCopies = value;
        else fail("unknown option: " + arg);
    }
    if (options.sizeMiB > 256 || options.windows > 4 ||
        options.iterations > 1000 || options.reuseCopies > 10000) {
        fail("limits: size <= 256 MiB, windows <= 4, iterations <= 1000, reuse-copies <= 10000");
    }
    return options;
}

bool driverHasExternalMemmap(ze_driver_handle_t driver) {
    uint32_t count = 0;
    check(zeDriverGetExtensionProperties(driver, &count, nullptr),
          "zeDriverGetExtensionProperties(count)");
    std::vector<ze_driver_extension_properties_t> extensions(count);
    if (count != 0) {
        check(zeDriverGetExtensionProperties(driver, &count, extensions.data()),
              "zeDriverGetExtensionProperties(list)");
    }
    constexpr const char *extensionName = "ZE_extension_external_memmap_sysmem";
    for (const auto &extension : extensions) {
        if (std::strcmp(extension.name, extensionName) == 0) {
            std::cout << "[OK] Extension advertised: " << extension.name
                      << " version=" << extension.version << '\n';
            return true;
        }
    }
    return false;
}

struct Runtime {
    ze_driver_handle_t driver = nullptr;
    ze_device_handle_t device = nullptr;
    ze_context_handle_t context = nullptr;
    ze_command_queue_handle_t queue = nullptr;
    ze_command_list_handle_t commandList = nullptr;
    void *deviceBuffer = nullptr;
    void *outputHost = nullptr;
    std::vector<void *> imports;

    void cleanup() {
        // The caller synchronizes successful work explicitly. On an error path,
        // try to drain the queue before releasing memory referenced by commands.
        if (queue) {
            zeCommandQueueSynchronize(queue, UINT64_MAX);
        }
        if (commandList) {
            zeCommandListDestroy(commandList);
            commandList = nullptr;
        }
        if (queue) {
            zeCommandQueueDestroy(queue);
            queue = nullptr;
        }
        if (deviceBuffer && context) {
            zeMemFree(context, deviceBuffer);
            deviceBuffer = nullptr;
        }
        if (outputHost && context) {
            zeMemFree(context, outputHost);
            outputHost = nullptr;
        }
        if (context) {
            for (void *&ptr : imports) {
                if (ptr) {
                    zeMemFree(context, ptr);
                    ptr = nullptr;
                }
            }
            zeContextDestroy(context);
            context = nullptr;
        }
    }

    ~Runtime() { cleanup(); }
};

void selectDriverAndDevice(Runtime &runtime) {
    check(zeInit(0), "zeInit");

    uint32_t driverCount = 0;
    check(zeDriverGet(&driverCount, nullptr), "zeDriverGet(count)");
    if (driverCount == 0) fail("no Level Zero drivers found");

    std::vector<ze_driver_handle_t> drivers(driverCount);
    check(zeDriverGet(&driverCount, drivers.data()), "zeDriverGet(list)");

    for (auto driver : drivers) {
        if (!driverHasExternalMemmap(driver)) continue;

        uint32_t deviceCount = 0;
        check(zeDeviceGet(driver, &deviceCount, nullptr), "zeDeviceGet(count)");
        if (deviceCount == 0) continue;

        std::vector<ze_device_handle_t> devices(deviceCount);
        check(zeDeviceGet(driver, &deviceCount, devices.data()), "zeDeviceGet(list)");

        for (auto device : devices) {
            ze_device_properties_t properties{};
            properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            check(zeDeviceGetProperties(device, &properties), "zeDeviceGetProperties");
            if (properties.type == ZE_DEVICE_TYPE_GPU) {
                runtime.driver = driver;
                runtime.device = device;
                std::cout << "[OK] Selected GPU: " << properties.name << '\n';
                return;
            }
        }
    }

    fail("no GPU Level Zero driver advertises External Memory Mapping");
}

uint32_t findComputeQueueGroup(ze_device_handle_t device) {
    uint32_t count = 0;
    check(zeDeviceGetCommandQueueGroupProperties(device, &count, nullptr),
          "zeDeviceGetCommandQueueGroupProperties(count)");
    std::vector<ze_command_queue_group_properties_t> groups(count);
    for (auto &group : groups) group.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    check(zeDeviceGetCommandQueueGroupProperties(device, &count, groups.data()),
          "zeDeviceGetCommandQueueGroupProperties(list)");
    for (uint32_t i = 0; i < count; ++i) {
        if (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) return i;
    }
    fail("GPU has no compute-capable command queue group");
}

void copyAndVerify(Runtime &runtime, const uint8_t *source, size_t size,
                   const uint8_t *expected) {
    check(zeCommandListAppendMemoryCopy(runtime.commandList, runtime.deviceBuffer,
                                        source, size, nullptr, 0, nullptr),
          "append host-to-device copy");
    check(zeCommandQueueExecuteCommandLists(runtime.queue, 1, &runtime.commandList, nullptr),
          "execute host-to-device copy");
    check(zeCommandQueueSynchronize(runtime.queue, UINT64_MAX),
          "synchronize host-to-device copy");
    check(zeCommandListReset(runtime.commandList), "reset command list");

    check(zeCommandListAppendMemoryCopy(runtime.commandList, runtime.outputHost,
                                        runtime.deviceBuffer, size, nullptr, 0, nullptr),
          "append device-to-host copy");
    check(zeCommandQueueExecuteCommandLists(runtime.queue, 1, &runtime.commandList, nullptr),
          "execute device-to-host copy");
    check(zeCommandQueueSynchronize(runtime.queue, UINT64_MAX),
          "synchronize device-to-host copy");
    check(zeCommandListReset(runtime.commandList), "reset command list");

    if (std::memcmp(runtime.outputHost, expected, size) != 0) {
        fail("GPU round-trip data verification failed");
    }
}

void run(const Options &options) {
    const long pageSizeRaw = sysconf(_SC_PAGESIZE);
    if (pageSizeRaw <= 0) fail("could not determine OS page size");
    const size_t pageSize = static_cast<size_t>(pageSizeRaw);
    const size_t windowSize = options.sizeMiB * 1024u * 1024u;
    if (windowSize % pageSize != 0) fail("window size is not page-aligned");
    const size_t totalSize = windowSize * options.windows;

    std::cout << "OS page size: " << pageSize << " bytes\n"
              << "Window size: " << windowSize / (1024u * 1024u) << " MiB\n"
              << "Windows: " << options.windows
              << " | import/free iterations: " << options.iterations
              << " | reuse copies/window: " << options.reuseCopies << '\n';

    char tempName[] = "/tmp/l0-extmap-probe-XXXXXX";
    const int fd = mkstemp(tempName);
    if (fd < 0) fail("mkstemp failed");
    unlink(tempName);
    if (ftruncate(fd, static_cast<off_t>(totalSize)) != 0) {
        close(fd);
        fail("ftruncate failed");
    }

    void *mapping = mmap(nullptr, totalSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (mapping == MAP_FAILED) fail("mmap failed");

    auto *bytes = static_cast<uint8_t *>(mapping);
    for (size_t i = 0; i < totalSize; ++i) {
        bytes[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xffu);
    }

    Runtime runtime;
    runtime.imports.resize(options.windows, nullptr);

    try {
        selectDriverAndDevice(runtime);

        ze_context_desc_t contextDesc{};
        contextDesc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
        check(zeContextCreate(runtime.driver, &contextDesc, &runtime.context),
              "zeContextCreate");

        ze_device_mem_alloc_desc_t deviceDesc{};
        deviceDesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        check(zeMemAllocDevice(runtime.context, &deviceDesc, windowSize, pageSize,
                               runtime.device, &runtime.deviceBuffer),
              "zeMemAllocDevice");

        ze_host_mem_alloc_desc_t outputDesc{};
        outputDesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
        check(zeMemAllocHost(runtime.context, &outputDesc, windowSize, pageSize,
                             &runtime.outputHost),
              "zeMemAllocHost(output)");

        const uint32_t queueOrdinal = findComputeQueueGroup(runtime.device);
        ze_command_queue_desc_t queueDesc{};
        queueDesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        queueDesc.ordinal = queueOrdinal;
        queueDesc.index = 0;
        queueDesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        queueDesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        check(zeCommandQueueCreate(runtime.context, runtime.device, &queueDesc,
                                   &runtime.queue),
              "zeCommandQueueCreate");

        ze_command_list_desc_t listDesc{};
        listDesc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
        listDesc.commandQueueGroupOrdinal = queueOrdinal;
        check(zeCommandListCreate(runtime.context, runtime.device, &listDesc,
                                  &runtime.commandList),
              "zeCommandListCreate");

        printSnapshot("after mmap + data initialization");

        auto importWindow = [&](size_t index) {
            auto *windowPtr = bytes + index * windowSize;
            ze_external_memmap_sysmem_ext_desc_t externalDesc{};
            externalDesc.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMMAP_SYSMEM_EXT_DESC;
            externalDesc.pSystemMemory = windowPtr;
            externalDesc.size = windowSize;

            ze_host_mem_alloc_desc_t hostDesc{};
            hostDesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
            hostDesc.pNext = &externalDesc;
            hostDesc.flags = ZE_HOST_MEM_ALLOC_FLAG_MEM_READ_ONLY;

            void *imported = nullptr;
            const auto start = Clock::now();
            check(zeMemAllocHost(runtime.context, &hostDesc, windowSize, pageSize,
                                 &imported),
                  "zeMemAllocHost(external mmap)");
            const double elapsed = milliseconds(Clock::now() - start);

            if (imported != windowPtr) {
                zeMemFree(runtime.context, imported);
                fail("imported pointer differs from original mmap pointer");
            }

            ze_memory_allocation_properties_t properties{};
            properties.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
            ze_device_handle_t allocationDevice = nullptr;
            check(zeMemGetAllocProperties(runtime.context, imported, &properties,
                                          &allocationDevice),
                  "zeMemGetAllocProperties(imported)");
            std::cout << "[OK] window " << index
                      << " pointer identity preserved"
                      << " | allocation type=" << static_cast<int>(properties.type)
                      << " | import=" << elapsed << " ms\n";
            return elapsed;
        };

        auto freeWindow = [&](size_t index) {
            if (runtime.imports[index]) {
                const auto start = Clock::now();
                check(zeMemFree(runtime.context, runtime.imports[index]),
                      "zeMemFree(external mmap)");
                runtime.imports[index] = nullptr;
                return milliseconds(Clock::now() - start);
            }
            return 0.0;
        };

        double importTotalMs = 0.0;
        double freeTotalMs = 0.0;
        size_t importCount = 0;

        for (size_t iteration = 0; iteration < options.iterations; ++iteration) {
            for (size_t w = 0; w < options.windows; ++w) {
                importTotalMs += importWindow(w);
                runtime.imports[w] = bytes + w * windowSize;
                ++importCount;
            }

            for (size_t w = 0; w < options.windows; ++w) {
                auto *source = static_cast<const uint8_t *>(runtime.imports[w]);
                copyAndVerify(runtime, source, windowSize, bytes + w * windowSize);
            }

            for (size_t w = 0; w < options.windows; ++w) {
                freeTotalMs += freeWindow(w);
            }
        }

        std::cout << "[RESULT] average import: "
                  << importTotalMs / static_cast<double>(importCount) << " ms/window\n"
                  << "[RESULT] average free: "
                  << freeTotalMs / static_cast<double>(importCount) << " ms/window\n"
                  << "[OK] repeated import/free + GPU copy round-trip verified\n";
        printSnapshot("after import/free cycles");

        // Keep all windows imported and reuse them for multiple transfers.
        for (size_t w = 0; w < options.windows; ++w) {
            importTotalMs += importWindow(w);
            runtime.imports[w] = bytes + w * windowSize;
        }
        printSnapshot("with persistent imports");

        const auto reuseStart = Clock::now();
        size_t reuseCount = 0;
        for (size_t repeat = 0; repeat < options.reuseCopies; ++repeat) {
            for (size_t w = 0; w < options.windows; ++w) {
                auto *source = static_cast<const uint8_t *>(runtime.imports[w]);
                copyAndVerify(runtime, source, windowSize, bytes + w * windowSize);
                ++reuseCount;
            }
        }
        const double reuseMs = milliseconds(Clock::now() - reuseStart);
        std::cout << "[RESULT] persistent-window GPU round-trip: "
                  << reuseMs / static_cast<double>(reuseCount)
                  << " ms/copy (includes queue synchronization)\n"
                  << "[OK] persistent window reuse verified\n";
        printSnapshot("after persistent reuse");

        for (size_t w = 0; w < options.windows; ++w) freeWindow(w);
        runtime.cleanup();
    } catch (...) {
        runtime.cleanup();
        munmap(mapping, totalSize);
        throw;
    }

    munmap(mapping, totalSize);
}

} // namespace

int main(int argc, char **argv) {
    try {
        const Options options = parseOptions(argc, argv);
        run(options);
        std::cout << "[PASS] External mmap registration and GPU copy probe completed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
}
