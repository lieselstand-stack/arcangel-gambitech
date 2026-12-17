#include "device.h"

#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <dlfcn.h>
#include <cstring>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

// the two Level Zero calls the engine makes directly, looked up at run time in the loader the SYCL runtime already
// uses (linking -lze_loader needs the unversioned libze_loader.so, which runtime-only installs such as the Docker
// image do not have; no Level Zero headers either: the C ABI is stable)
struct ink_ze_host_mem_alloc_desc {
    uint32_t stype;  // ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC = 0x16
    const void * pNext;
    uint32_t flags;
};
using ze_alloc_host_fn = int (*)(ze_context_handle_t, const ink_ze_host_mem_alloc_desc *, size_t, size_t, void **);
using ze_free_fn = int (*)(ze_context_handle_t, void *);

static void * ze_sym(const char * name) {
    static void * lib = [] {
        void * h = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_NOLOAD);
        return h ? h : dlopen("libze_loader.so.1", RTLD_NOW);
    }();
    return lib ? dlsym(lib, name) : nullptr;
}


// ArcAngel-LowRam: External Memory Mapping (Level Zero). Kept for reference; the fallback B
// path copies the pre-repacked payload into ordinary pinned host memory instead.
struct ink_ext_memmap_desc { uint32_t stype; const void* pNext; void* pSystemMemory; uint64_t size; };
using ze_get_ext_props_fn = int (*)(ze_driver_handle_t, uint32_t*, void*);
namespace ink {
void* external_mem_import(const sycl::context& ctx, void* ptr, size_t bytes) {
    static const auto alloc = (ze_alloc_host_fn) ze_sym("zeMemAllocHost");
    static const auto driver_get = (int (*)(uint32_t*, ze_driver_handle_t*)) ze_sym("zeDriverGet");
    static const auto ext_props = (ze_get_ext_props_fn) ze_sym("zeDriverGetExtensionProperties");
    if (!alloc || !driver_get || !ext_props) return nullptr;
    struct ExtProp { char name[256]; uint32_t version; };
    uint32_t nd = 0; if (driver_get(&nd, nullptr) != 0 || !nd) return nullptr;
    std::vector<ze_driver_handle_t> drv(nd); if (driver_get(&nd, drv.data()) != 0) return nullptr;
    bool found = false;
    for (auto d : drv) {
        uint32_t n = 0; if (ext_props(d, &n, nullptr) != 0 || !n) continue;
        std::vector<ExtProp> e(n); if (ext_props(d, &n, e.data()) != 0) continue;
        for (auto& x : e) if (!std::strcmp(x.name, "ZE_extension_external_memmap_sysmem")) found = true;
    }
    if (!found) return nullptr;
    ink_ext_memmap_desc ed{0x00020037, nullptr, ptr, (uint64_t)bytes};
    ink_ze_host_mem_alloc_desc hd{0x16, &ed, 1u << 4};
    void* out = nullptr;
    const int r = alloc(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx), &hd, bytes, 4096, &out);
    return (r == 0 && out == ptr) ? out : nullptr;
}
void external_mem_free(const sycl::context& ctx, void* ptr) {
    if (!ptr) return;
    static const auto release = (ze_free_fn) ze_sym("zeMemFree");
    if (release) release(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx), ptr);
}
}  // namespace ink

namespace ink {

void * host_alloc_uncached(const sycl::context & ctx, size_t bytes, unsigned flags) {
    static const auto alloc = (ze_alloc_host_fn) ze_sym("zeMemAllocHost");
    if (!alloc) return sycl::malloc_host(bytes, ctx);  // no loader symbol: ordinary pinned memory
    const ze_context_handle_t zc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx);
    const ink_ze_host_mem_alloc_desc desc{0x16, nullptr, flags};
    void * p = nullptr;
    const int r = alloc(zc, &desc, bytes, 64, &p);
    if (r != 0 || !p) throw std::runtime_error("zeMemAllocHost failed (" + std::to_string(r) + ")");
    return p;
}

void host_free_raw(const sycl::context & ctx, void * p) {
    if (!p) return;
    static const auto alloc = (ze_alloc_host_fn) ze_sym("zeMemAllocHost");
    static const auto release = (ze_free_fn) ze_sym("zeMemFree");
    if (!alloc || !release) sycl::free(p, ctx);  // it came from sycl::malloc_host
    else release(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx), p);
}

std::vector<sycl::device> level_zero_gpus() {
    // must be set before the runtime initialises Level Zero
    setenv("ZES_ENABLE_SYSMAN", "1", 0);
    std::vector<sycl::device> gpus;
    for (const auto & dev : sycl::device::get_devices(sycl::info::device_type::gpu))
        if (dev.get_backend() == sycl::backend::ext_oneapi_level_zero) gpus.push_back(dev);
    if (gpus.empty()) throw std::runtime_error("no Level Zero GPU found (is intel-compute-runtime installed?)");
    return gpus;
}

std::vector<int> tp_pick_devices() {
    const std::vector<sycl::device> gpus = level_zero_gpus();
    // Only discrete cards when there are any. An integrated GPU's global memory is the system's RAM (host unified),
    // so "the two with the most memory" would rank it above any card and split the model across iGPU + card; and the
    // engine is not built for desktop iGPUs anyway. Integrated GPUs count only on a machine with no card.
    std::vector<int> order;
    for (size_t i = 0; i < gpus.size(); ++i)
        if (!gpus[i].get_info<sycl::info::device::host_unified_memory>()) order.push_back((int) i);
    const bool cards = !order.empty();
    if (!cards)
        for (size_t i = 0; i < gpus.size(); ++i) order.push_back((int) i);
    if (order.size() < 2)
        throw std::runtime_error("tensor parallel needs two " + std::string(cards ? "discrete cards" : "GPUs") + ", Level Zero lists " +
                                 std::to_string(order.size()) + (cards && order.size() < gpus.size() ? " (and an integrated GPU, not used)" : "") +
                                 " (ARCANGEL_TP_DEVS=0,0 runs both halves on one card, a test mode)");
    auto mem = [&](int i) { return gpus[i].get_info<sycl::info::device::global_mem_size>(); };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return mem(a) > mem(b); });
    const std::string name = gpus[order[0]].get_info<sycl::info::device::name>();
    for (size_t k = 1; k < order.size(); ++k)
        if (gpus[order[k]].get_info<sycl::info::device::name>() == name) return {order[0], order[k]};
    return {order[0], order[1]};
}

sycl::queue make_queue_in(const sycl::context & ctx, const sycl::device & dev, bool profiling) {
    if (profiling) return sycl::queue(ctx, dev, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    return sycl::queue(ctx, dev, sycl::property::queue::in_order{});
}

sycl::queue make_queue(bool profiling) {
    // ARCANGEL_DEVICE=n picks the n-th Level Zero GPU; otherwise the one with the most memory (skips an
    // integrated GPU, and picks the Arc card on machines with several).
    const std::vector<sycl::device> gpus = level_zero_gpus();
    size_t pick = 0;
    if (const char * e = getenv("ARCANGEL_DEVICE")) {
        pick = (size_t) atoi(e);
        if (pick >= gpus.size()) throw std::runtime_error("ARCANGEL_DEVICE=" + std::string(e) + ": only " +
                                                          std::to_string(gpus.size()) + " Level Zero GPU(s)");
    } else {
        for (size_t i = 1; i < gpus.size(); ++i) {
            const bool u_i = gpus[i].get_info<sycl::info::device::host_unified_memory>();
            const bool u_p = gpus[pick].get_info<sycl::info::device::host_unified_memory>();
            if (u_p && !u_i) pick = i;  // any discrete card beats the integrated GPU (whose memory is the system's RAM)
            else if (!u_i && !u_p && gpus[i].get_info<sycl::info::device::global_mem_size>() >
                                 gpus[pick].get_info<sycl::info::device::global_mem_size>())
                pick = i;
        }
    }
    const sycl::device & dev = gpus[pick];
    if (profiling) return sycl::queue(dev, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    return sycl::queue(dev, sycl::property::queue::in_order{});
}

std::vector<int> auto_prompt_chunks(const sycl::device & dev) {
    const bool big = !dev.get_info<sycl::info::device::host_unified_memory>() &&
                     dev.get_info<sycl::info::device::max_compute_units>() >= 256;  // EUs: 8 a Xe-core
#ifdef INK_MKL
    // the library prompt path: 2048-token chunks, grouped into ~8k-token visit-major groups (FastEngine), read a long
    // prompt as fast as 4096 with half the per-chunk buffers (B580, 8k prompt: ~2,670 tok/s against ~1,000)
    (void) big;
    return {4096, 2048, 1024, 512, 256, 128};  // the chunk search scores each (FastEngine::plan_memory)
#else
    if (big) return {2048, 1024, 512, 256, 128};
    return {1024, 512, 256, 128};
#endif
}

DeviceInfo describe(const sycl::device & dev) {
    DeviceInfo d;
    d.name = dev.get_info<sycl::info::device::name>();
    d.backend = dev.get_backend() == sycl::backend::ext_oneapi_level_zero ? "level_zero" : "other";
    d.total_bytes = dev.get_info<sycl::info::device::global_mem_size>();
    d.max_alloc_bytes = dev.get_info<sycl::info::device::max_mem_alloc_size>();
    d.compute_units = dev.get_info<sycl::info::device::max_compute_units>();
    if (!dev.get_info<sycl::info::device::host_unified_memory>() && dev.has(sycl::aspect::ext_intel_free_memory)) {
        d.free_bytes = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    }
    for (size_t s : dev.get_info<sycl::info::device::sub_group_sizes>()) {
        d.sub_group_sizes += (d.sub_group_sizes.empty() ? "" : ",") + std::to_string(s);
    }
    return d;
}

}  // namespace ink
