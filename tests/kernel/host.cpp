// Extracted Neutrino-2 Vulkan registration and entire TB dispatch body, with CPU-only call recorders.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <type_traits>
#include "constants.inc"
#ifdef NDEBUG
#error Host checks require assertions
#endif
using Grid = std::array<uint32_t, 3>;
using Spec = std::array<uint32_t, 6>;
struct Pipeline { bool initialized = true; };
using vk_pipeline = Pipeline *;
constexpr uint32_t VK_VENDOR_ID_AMD = 0x1002;
namespace vk { enum class DriverId { eMoltenvk, other }; }
struct Device {
    bool subgroup_basic = true, subgroup_ballot = true, subgroup_shuffle = true, subgroup_arithmetic = false;
    vk::DriverId driver_id = vk::DriverId::eMoltenvk;
    uint32_t vendor_id = VK_VENDOR_ID_AMD, subgroup_size = 32;
    struct {
        uint32_t deviceID = 0x7340, driverVersion = 0x28a2;
        struct {
            char name[64] = "AMD Radeon Pro 5500 XT";
            const char *data() const { return name; }
        } deviceName;
        struct {
            uint32_t maxComputeSharedMemorySize = 32768, maxComputeWorkGroupInvocations = 768;
            uint32_t maxComputeWorkGroupSize[3] = {768,768,64};
        } limits;
    } properties;
    #include "members.inc"
};
Pipeline single[3], few[3], rotate[3], grouped, mid8, count;
int registrations;

void configure(Device * device, vk_pipeline requested, bool fail = false) {
    const uint32_t tb_rows = 64;
    const void * tb_spv_data = &mid8;
    const size_t tb_spv_len = 128;
    const auto ggml_vk_create_pipeline = [&](Device * dev, vk_pipeline & p, const char * name,
            size_t len, const void * data, const char * entry, unsigned bindings, size_t push,
            Grid grid, Spec spec, int align, bool disable_robustness) {
        assert(dev == device && data == tb_spv_data && len == tb_spv_len);
        assert(!strcmp(entry, "main") && bindings == 8 && push == 36 && align == 1 && disable_robustness);
        assert((grid == Grid{64, 1, 1}));
        if (!strcmp(name, "mul_mat_id_tb_grouped")) {
            assert((spec == Spec{1, 32, 1, 64, 4, 64}));
            p = &grouped;
        } else {
            assert(!strcmp(name, "mul_mat_id_tb_mid8") && &p == &device->pipeline_mul_mat_id_tb_mid8);
            assert((spec == Spec{1, 8, 1, 64, 2, 64}));
            ++registrations;
            if (!fail) p = &mid8;
        }
    };
    #include "registration.inc"
}

struct ggml_tensor {
    int64_t ne[3] = {};
    size_t nb[3] = {};
    ggml_tensor * src[8] = {};
};
struct vk_subbuffer { const void * buffer; size_t offset, size; };
struct vk_context {
    vk_pipeline last = nullptr, rot = nullptr;
    Grid dims = {}, rot_dims = {};
    vk_op_mul_mat_id_tb_push_constants tb = {};
    vk_op_count_experts_push_constants counter = {};
    size_t counter_bytes = 0, map_bytes = 0;
};
struct ggml_backend_vk_context {
    Device * device;
    const void * prealloc_y = &rotate;
    const void * prealloc_split_k = &count;
    size_t prealloc_size_split_k = 0, prealloc_size_y = 0;
    bool prealloc_y_need_sync = false, prealloc_split_k_need_sync = false;
    const void * prealloc_y_last_pipeline_used = nullptr, * prealloc_y_last_tensor_used = nullptr;
    int descriptors = 0;
};
vk_subbuffer ggml_vk_tensor_subbuffer(ggml_backend_vk_context *, const ggml_tensor * t) { return {t, 0, 0}; }
void ggml_pipeline_request_descriptor_sets(ggml_backend_vk_context * c, vk_pipeline p, int n) {
    assert(p && p->initialized && n == 1);
    c->descriptors += n;
}
void ggml_vk_preallocate_buffers(ggml_backend_vk_context *, vk_context &) {}
void ggml_vk_sync_buffers(ggml_backend_vk_context *, vk_context &) {}

template<class Push>
void ggml_vk_dispatch_pipeline(ggml_backend_vk_context * c, vk_context & r, vk_pipeline p,
                               std::initializer_list<vk_subbuffer> args, Push pc, Grid grid) {
    if constexpr (std::is_same_v<Push, vk_op_mul_mat_id_tb_rot_push_constants>) {
        assert(args.size() == 4 && args.begin()[3].buffer == c->prealloc_y);
        r.rot = p;
        r.rot_dims = grid;
    } else if constexpr (std::is_same_v<Push, vk_op_count_experts_push_constants>) {
        assert((args.size() == 3 && p == &count && grid == Grid{1,1,1}));
        assert(args.begin()[1].buffer == c->prealloc_split_k);
        r.counter = pc;
        r.counter_bytes = args.begin()[1].size;
    } else {
        assert(args.size() == 8 && args.begin()[1].buffer == c->prealloc_y);
        if (pc.map_rows) assert(args.begin()[7].buffer == c->prealloc_split_k);
        r.last = p;
        r.tb = pc;
        r.map_bytes = args.begin()[7].size;
        r.dims = grid;
    }
}
#include "dispatch.inc"

size_t cases, hits, rejects;
void exercise(Device & dev, bool enabled, uint32_t t, uint32_t idx, uint32_t experts, uint32_t used, uint32_t nb, int defect = -1) {
    ggml_tensor dst{}, inputs[8]{};
    for (int i=0; i<8; ++i) dst.src[i] = &inputs[i];
    const bool layout = defect >= 0;
    const uint32_t rows_out = layout ? (defect==1 ? 2272 : 2304) : 65;
    const uint32_t out_stride = layout ? rows_out+(defect==2 ? 4 : 0) : 68;
    const uint32_t batch_stride = out_stride*used + (!layout || defect==3 ? 4 : 0);
    dst.ne[0] = rows_out;
    dst.nb[1] = out_stride*4;
    dst.nb[2] = batch_stride*4;
    const uint32_t cols = 576u << idx;
    inputs[1].ne[0] = cols;
    inputs[1].ne[1] = nb;
    inputs[1].nb[1] = cols*4;
    inputs[1].nb[2] = cols*nb*4;
    inputs[2].ne[0] = used;
    inputs[2].ne[1] = t;
    const uint32_t ids_stride = layout ? (defect==4 ? 8 : defect==5 ? 132 : 128) : used+2;
    inputs[2].nb[0] = defect==6 ? 8 : 4;
    inputs[2].nb[1] = ids_stride*4;
    inputs[3].ne[1] = experts;
    ggml_backend_vk_context ctx{&dev};
    vk_context r;
    ggml_vk_mul_mat_id_tb(&ctx, r, &dst);

    // Use explicit positive cases below. Do not duplicate the production predicate.
    const bool want = enabled && defect==0;
    const unsigned nv = t <= 4 ? 4 : want ? 8 : 32;
    const unsigned rows = t*used;
    const unsigned g = t == 1 ? rows : std::min(rows, (rows-1)/nv + std::min(experts, rows));
    const unsigned offset = t == 1 ? 0 : 1+2*g;
    const size_t bytes = t == 1 ? 0 : 4*(offset + g*nv);
    assert(r.last == (t == 1 ? &single[idx] : t <= 4 ? &few[idx] : want ? &mid8 : &grouped));
    assert((r.rot == &rotate[idx] && r.rot_dims == Grid{nb*t,1,1} && r.dims == Grid{rows_out,g,1}));
    assert(r.tb.map_rows == offset && r.tb.n_tiles == (1u << idx) && r.tb.ids_stride == ids_stride);
    assert(r.tb.y_stride_token == nb*(16+cols)/4 && r.tb.y_stride_used == (nb == 1 ? 0 : (16+cols)/4));
    assert(ctx.prealloc_size_y == 4ull*(16+cols)*nb*t);
    assert(r.map_bytes == bytes && r.counter_bytes == bytes && ctx.prealloc_size_split_k == bytes);
    assert(ctx.prealloc_y_need_sync && ctx.prealloc_split_k_need_sync == (t > 1));
    assert(ctx.descriptors == (t > 1 ? 3 : 2));
    if (t > 1) {
        const auto & c = r.counter;
        assert(c.ne00 == used && c.ne01 == t && c.n_experts == experts && c.nb01 == ids_stride);
        assert(c.row_tile_size == nv && c.row_ids_offset == offset && c.ne0_dst == rows_out);
        assert(c.stride_dst == out_stride && c.batch_stride_dst == batch_stride);
    }
    if (want) {
        assert(g == 159 && offset == 319 && bytes == 6364);
        assert(r.tb.n_rows == 2304 && r.tb.n_used == 8 && r.counter.ne00mp==1 && r.counter.ne00L==3);
    }
    ++cases;
    hits += r.last == &mid8;
}

int main() {
    Device missing{};
    missing.subgroup_basic = false;
    setenv("GGML_VK_TB_MID8", "1", 1);
    configure(&missing, nullptr);
    assert(!missing.pipeline_mul_mat_id_tb_mid8 && !registrations);
    for (int i=0; i<12; ++i) {
        Device bad{};
        switch(i) {
            case 0: bad.subgroup_size = 64; break;
            case 1: bad.subgroup_shuffle = false; break;
            case 2: bad.subgroup_arithmetic = true; break;
            case 3: bad.subgroup_ballot = false; break;
            case 4: bad.vendor_id = 0x10de; break;
            case 5: bad.driver_id = vk::DriverId::other; break;
            case 6: bad.properties.deviceName.name[0] = 'Z'; break;
            case 7: bad.properties.deviceID = 0x7341; break;
            case 8: bad.properties.driverVersion = 0x28a1; break;
            case 9: bad.properties.limits.maxComputeSharedMemorySize = 12295; break;
            case 10: bad.properties.limits.maxComputeWorkGroupInvocations = 255; break;
            case 11: bad.properties.limits.maxComputeWorkGroupSize[0] = 255; break;
        }
        configure(&bad, nullptr);
        assert(!bad.pipeline_mul_mat_id_tb_mid8 && !registrations);
        ++rejects;
    }
    for (const char * flag : {"unset", "", "0", "01", "1 ", "yes", "1", "fail", "partial"}) {
        Device d{};
        d.pipeline_count_experts = &count;
        for (int j=0; j<3; ++j) {
            d.pipeline_mul_mat_id_tb[j] = &single[j];
            d.pipeline_mul_mat_id_tb_rot[j] = &rotate[j];
            d.pipeline_mul_mat_id_tb_few[j] = &few[j];
        }
        const bool fail = !strcmp(flag, "fail"), partial = !strcmp(flag, "partial");
        const bool enabled = !strcmp(flag, "1");
        if (!strcmp(flag, "unset")) unsetenv("GGML_VK_TB_MID8");
        else setenv("GGML_VK_TB_MID8", fail || partial ? "1" : flag, 1);
        registrations = 0;
        configure(&d, nullptr, fail);
        assert(registrations == int(enabled || fail || partial));
        assert(bool(d.pipeline_mul_mat_id_tb_mid8) == (enabled || partial));
        // A lazy shader walk must preserve the initial decision even if the process flag changes.
        setenv("GGML_VK_TB_MID8", enabled || partial ? "0" : "1", 1);
        configure(&d, enabled ? &mid8 : &grouped);
        assert(registrations == int(fail) + 2*int(enabled || partial));
        mid8.initialized = !partial;
        for (uint32_t j=0; j<3; ++j) {
            for (uint32_t t=1; t<=40; ++t) {
                exercise(d, enabled, t, j, 1, 1, 1);
                exercise(d, enabled, t, j, 7, 3, 1);
                exercise(d, enabled, t, j, 1025, 8, 8);
            }
            exercise(d, enabled, 65535, j, 65535, 1, 1);
        }
        for (uint32_t j : {1u,2u}) {
            const uint32_t n_b = j==1 ? 8 : 1;
            for (int defect=0; defect<=6; ++defect) exercise(d,enabled,32,j,128,8,n_b,defect);
            exercise(d,enabled,32,j,128,8,j==1 ? 1 : 8,7);
            for (uint32_t t : {1u,2u,3u,4u,5u,8u,16u,31u,33u,256u}) exercise(d,enabled,t,j,128,8,n_b,7);
            for (uint32_t e : {127u,129u}) exercise(d,enabled,32,j,e,8,n_b,7);
            for (uint32_t used : {7u,9u}) exercise(d,enabled,32,j,128,used,1,7);
        }
        exercise(d,enabled,32,0,128,8,1,7);
        mid8.initialized = true;
    }
    assert(cases == 3672 && hits == 2 && rejects == 12);
    std::printf("Rejected 13 unsupported device profiles.\n");
    std::printf("Host dispatches %zu, mid8 %zu, unchanged selections %zu\n", cases, hits, cases-hits);
}
