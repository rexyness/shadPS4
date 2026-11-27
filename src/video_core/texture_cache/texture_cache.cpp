// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <xxhash.h>

#include "common/assert.h"
#include "common/debug.h"
#include "common/div_ceil.h"
#include "common/hash.h"
#include "core/emulator_settings.h"
#include "core/memory.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/page_manager.h"
#include "video_core/renderer_vulkan/liverpool_to_vk.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/texture_cache/host_compatibility.h"
#include "video_core/texture_cache/texture_cache.h"
#include "video_core/texture_cache/tile_manager.h"

namespace VideoCore {

static constexpr u32 MAX_IMAGES = std::numeric_limits<u16>::max();
static constexpr u32 MAX_IMAGE_VIEWS = std::numeric_limits<u16>::max();
static constexpr u32 MAX_SAMPLERS = std::numeric_limits<u16>::max();

std::atomic<u32> g_lbp3ImageCreates{};
std::atomic<u32> g_lbp3ImageExpands{};
std::atomic<u32> g_lbp3ImageReadbacks{};  // images written back for the CPU (status line)
// LBP3: the game's "capture job queued" byte (eboot 0x132d699), from the time a capture is
// queued until its job has copied the pixels out four frames later. Set by the runtime when
// the eboot's code matches (gpu/renderer.cpp); null otherwise.
std::atomic<const volatile u8*> g_lbp3CaptureQueued{};
std::atomic<u32> g_lbp3Refreshes{}, g_lbp3RefreshesCpu{}, g_lbp3FillClears{}, g_lbp3PreSyncs{},
    g_lbp3PreSyncSkips{};
std::atomic<u64> g_lbp3RefreshBytes{}, g_lbp3FillClearBytes{}, g_lbp3PreSyncBytes{};

bool Lbp3FillLog() {
    static const bool on = [] {
        const char* v = std::getenv("LBP3_FILL_LOG");
        return v && *v && *v != '0';
    }();
    return on;
}

namespace {
// Prints `line` the first time `key` is seen (LBP3_FILL_LOG lines).
void Lbp3LogOnce(u64 key, const std::string& line) {
    static std::mutex mutex;
    static absl::flat_hash_set<u64> seen;
    std::scoped_lock lk{mutex};
    if (seen.insert(key).second) {
        std::fprintf(stderr, "%s\n", line.c_str());
    }
}

std::string Lbp3Describe(const Image& image) {
    char buf[200];
    std::snprintf(buf, sizeof(buf), "%llx+%llx %ux%ux%u L%u M%u %s %s%s",
                  (unsigned long long)image.info.guest_address,
                  (unsigned long long)image.info.guest_size, image.info.size.width,
                  image.info.size.height, image.info.size.depth, image.info.resources.layers,
                  image.info.resources.levels, vk::to_string(image.info.pixel_format).c_str(),
                  std::string(AmdGpu::NameOf(image.info.tile_mode)).c_str(),
                  image.info.props.is_depth ? " depth" : "");
    return buf;
}

// The clear value whose texels hold the 32-bit word `value` repeated, as the game's masked
// fill leaves them in memory, or false when a clear can't reproduce it exactly:
// - zero is all zero bits in every colour format, and depth 0.0 (the depth aspect only: the
//   re-upload doesn't write stencil either);
// - another word only in 32-bit RGBA8/BGRA8 formats, one texel per word: UNORM (byte / 255
//   converts back exactly) and sRGB when each colour byte is 00 or ff (0.0 and 1.0 encode
//   exactly; alpha is linear).
// Block-compressed and multisampled images, and other words, keep the re-upload.
bool Lbp3FillClearValue(const Image& image, u32 value, vk::ClearValue& out) {
    const auto& info = image.info;
    if (info.props.is_block || info.num_samples > 1 || !image.backing) {
        return false;
    }
    if (info.props.is_depth) {
        if (value != 0) {
            return false;
        }
        out.depthStencil = vk::ClearDepthStencilValue{0.0f, 0};
        return true;
    }
    if (value == 0) {
        out.color.uint32 = std::array<u32, 4>{0, 0, 0, 0};
        return true;
    }
    if (image.backing->image.image_ci.format != info.pixel_format) {
        return false; // created in a substitute format
    }
    const auto byte = [value](int i) { return (value >> (8 * i)) & 0xff; };
    const auto b = [&](int i) { return float(byte(i)) / 255.0f; };
    const auto srgb_exact = [&] {
        for (int i = 0; i < 3; ++i) {
            if (byte(i) != 0 && byte(i) != 0xff) {
                return false;
            }
        }
        return true;
    };
    switch (info.pixel_format) {
    case vk::Format::eR8G8B8A8Srgb:
    case vk::Format::eA8B8G8R8SrgbPack32:
        if (!srgb_exact()) {
            return false;
        }
        [[fallthrough]];
    case vk::Format::eR8G8B8A8Unorm:
    case vk::Format::eA8B8G8R8UnormPack32:
        out.color.float32 = std::array<float, 4>{b(0), b(1), b(2), b(3)};
        return true;
    case vk::Format::eB8G8R8A8Srgb:
        if (!srgb_exact()) {
            return false;
        }
        [[fallthrough]];
    case vk::Format::eB8G8R8A8Unorm:
        out.color.float32 = std::array<float, 4>{b(2), b(1), b(0), b(3)};
        return true;
    default:
        return false;
    }
}
} // namespace

TextureCache::TextureCache(const Vulkan::Instance& instance_, Vulkan::Scheduler& scheduler_,
                           Vulkan::Runtime& runtime_, AmdGpu::Liverpool* liverpool_,
                           BufferCache& buffer_cache_, PageManager& tracker_)
    : instance{instance_}, scheduler{scheduler_}, runtime{runtime_}, liverpool{liverpool_},
      buffer_cache{buffer_cache_}, tracker{tracker_}, slot_images{MAX_IMAGES},
      slot_image_views{MAX_IMAGE_VIEWS}, slot_samplers{MAX_SAMPLERS},
      blit_helper{instance, scheduler},
      tile_manager{instance, scheduler, runtime, buffer_cache.GetStreamBuffer()},
      readback_linear_images{EmulatorSettings.IsReadbackLinearImagesEnabled()} {

    u32 max_samplers = instance.GetMaxSamplerAllocationCount();
    trigger_gc_samplers = max_samplers * 3 / 4;
    pressure_gc_samplers = max_samplers * 7 / 8;
    critical_gc_samplers = max_samplers * 15 / 16;

    // Set up garbage collection parameters.
    if (!instance.CanReportMemoryUsage()) {
        trigger_gc_memory = 0;
        pressure_gc_memory = DEFAULT_PRESSURE_GC_MEMORY;
        critical_gc_memory = DEFAULT_CRITICAL_GC_MEMORY;
        return;
    }

    const s64 device_local_memory = static_cast<s64>(instance.GetTotalMemoryBudget());
    const s64 min_spacing_expected = device_local_memory - 1_GB;
    const s64 min_spacing_critical = device_local_memory - 512_MB;
    const s64 mem_threshold = std::min<s64>(device_local_memory, TARGET_GC_THRESHOLD);
    const s64 min_vacancy_expected = (6 * mem_threshold) / 10;
    const s64 min_vacancy_critical = (2 * mem_threshold) / 10;
    const s64 min_pressure_floor =
        std::clamp<s64>(device_local_memory / 4, 256_MB, DEFAULT_PRESSURE_GC_MEMORY);
    const s64 min_critical_floor =
        std::clamp<s64>(device_local_memory / 2, 512_MB, DEFAULT_CRITICAL_GC_MEMORY);
    pressure_gc_memory = static_cast<u64>(
        std::max<s64>(std::min(device_local_memory - min_vacancy_expected, min_spacing_expected),
                      min_pressure_floor));
    critical_gc_memory = static_cast<u64>(
        std::max<s64>(std::min(device_local_memory - min_vacancy_critical, min_spacing_critical),
                      min_critical_floor));
    trigger_gc_memory = static_cast<u64>((device_local_memory - mem_threshold) / 2);
}

TextureCache::~TextureCache() = default;

// LBP3: the fluid simulation's images the CPU reads (issue #27). The fire and gas jobs (spu.prx
// Flip_Alive, Flip_Apply_Boundary_Markers, Flip_Add_Wind) read a 64x512 R8 render target (the
// density volume reduced to one column per slice) and a 64x32x16 RGBA8 storage volume, both linear
// and 64 wide. Without them the flames drift sideways and the gas shows no cloud. Queued here and
// downloaded at the next submit or fence (ProcessDownloadImages), as the captures are; two a frame
// while fire or gas is on screen. LBP3_FLUID_READBACK=0: off (with the buffers, vk_rasterizer.cpp).
// shortcut: matched by shape (linear, 64 wide); another linear 64-wide image the game never reads
// would be downloaded for nothing. Upgrade to readbacks of what the CPU actually reads once
// precise readbacks work in this port.
static bool IsFluidCpuReadImage(const ImageInfo& info) {
    static const bool enabled = [] {
        const char* v = std::getenv("LBP3_FLUID_READBACK");
        return !(v && v[0] == '0');
    }();
    return enabled && !info.props.is_tiled && info.size.width == 64 && info.guest_address != 0;
}

// LBP3: the fluid images are copied without waiting for the GPU: the copy is recorded at the fence
// and written to guest memory once the GPU has done it (DownloadImageMemory's deferred path). The
// waiting copy (scheduler.Finish, the whole queue, twice a frame) cost 2.5-4 ms a frame at 4K with
// frame generation, where the queue also holds frame generation's work (Night Before Christmas level
// kit, perf/firegas.md); the fire sits in the same place either way (they're slow-changing fields:
// the density summary and the wind). The fluid buffers still wait: copied late, the fire floats off.
// LBP3_FLUID_IMG=wait: the waiting copy.
static bool FluidImagesWait() {
    static const bool wait = [] {
        const char* v = std::getenv("LBP3_FLUID_IMG");
        const bool on = v && std::string_view{v} == "wait";
        if (on) {
            std::fprintf(stderr, "[gpu] fluid images: copied waiting for the GPU (LBP3_FLUID_IMG=wait)\n");
        }
        return on;
    }();
    return wait;
}

void TextureCache::ProcessDownloadImages() {
    std::unique_lock lk{download_images_mutex};
    // Without readbackLinearImages the set holds only capture-target candidates (FindRenderTarget),
    // which are downloaded only while the game has a capture queued. Other linear 32-bit targets
    // stay on the GPU: a Bunkum cutscene draws one 1920x2160 over the pool the captures use, and
    // a synchronous download of it took 118 ms.
    const volatile u8* capture = g_lbp3CaptureQueued.load(std::memory_order_relaxed);
    const bool all = readback_linear_images || (capture && *capture != 0);
    for (const ImageId image_id : download_images) {
        if (!all && !IsFluidCpuReadImage(slot_images[image_id].info)) {
            continue;
        }
        if (True(slot_images[image_id].flags & ImageFlagBits::GpuModified)) {
            ++g_lbp3ImageReadbacks;
        }
        // A capture (the photos, level icons) still waits for every image it reads.
        DownloadImageMemory(image_id, all || FluidImagesWait());
    }
    download_images.clear();
}

void TextureCache::DownloadImageMemory(ImageId image_id, bool sync) {
    Image& image = slot_images[image_id];
    if (False(image.flags & ImageFlagBits::GpuModified)) {
        return;
    }
    const u32 download_size = image.info.pitch * image.info.size.height * image.info.size.depth *
                              image.info.resources.layers * (image.info.num_bits / 8);
    ASSERT(download_size <= image.info.guest_size);
    const auto download =
        runtime.GetStagingPool().Request(download_size, MemoryType::HostCached, 16, !sync);
    const vk::BufferImageCopy image_download = {
        .bufferOffset = download.offset,
        .bufferRowLength = image.info.pitch,
        .bufferImageHeight = image.info.size.height,
        .imageSubresource =
            {
                .aspectMask = image.info.props.is_depth ? vk::ImageAspectFlagBits::eDepth
                                                        : vk::ImageAspectFlagBits::eColor,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = image.info.resources.layers,
            },
        .imageOffset = {0, 0, 0},
        .imageExtent = {image.info.size.width, image.info.size.height, image.info.size.depth},
    };
    runtime.DownloadImage(&image, download.buffer, std::span{&image_download, 1});
    if (sync) {
        scheduler.Finish();
        download.Invalidate();
        Core::Memory::Instance()->TryWriteBacking(std::bit_cast<u8*>(image.info.guest_address),
                                                  download.mapped, download_size);
    } else {
        scheduler.DeferPriorityOperation(
            [this, device_addr = image.info.guest_address, download, download_size] {
                download.Invalidate();
                Core::Memory::Instance()->TryWriteBacking(std::bit_cast<u8*>(device_addr),
                                                          download.mapped, download_size);
                runtime.GetStagingPool().FreeDeferred(download);
            });
    }
}

void TextureCache::MarkAsMaybeDirty(ImageId image_id, Image& image) {
    if (image.hash == 0) {
        // Initialize hash
        const u8* addr = std::bit_cast<u8*>(image.info.guest_address);
        image.hash = XXH3_64bits(addr, image.info.guest_size);
    }
    image.flags |= ImageFlagBits::MaybeCpuDirty;
    UntrackImage(image_id);
}

void TextureCache::InvalidateMemory(VAddr addr, size_t size) {
    const auto pages_start = PageManager::GetPageAddr(addr);
    const auto pages_end = PageManager::GetNextPageAddr(addr + size - 1);

    SmallVector<ImageId, 8> image_ids;
    ForEachImageInRegion(pages_start, pages_end - pages_start,
                         [&](ImageId image_id, Image&) { image_ids.push_back(image_id); });

    for (const auto image_id : image_ids) {
        Image& image = slot_images[image_id];
        std::scoped_lock lk{image.mutex};

        const auto image_begin = image.info.guest_address;
        const auto image_end = image.info.guest_address + image.info.guest_size;
        if (image.Overlaps(addr, size)) {
            // Modified region overlaps image, so the image was definitely accessed by this fault.
            // Untrack the image, so that the range is unprotected and the guest can write freely.
            image.flags |= ImageFlagBits::CpuDirty;
            UntrackImage(image_id);
        } else if (pages_end < image_end) {
            // This page access may or may not modify the image.
            // We should not mark it as dirty now. If it really was modified
            // it will receive more invalidations on its other pages.
            // Remove tracking from this page only.
            UntrackImageHead(image_id);
        } else if (image_begin < pages_start) {
            // This page access does not modify the image but the page should be untracked.
            // We should not mark this image as dirty now. If it really was modified
            // it will receive more invalidations on its other pages.
            UntrackImageTail(image_id);
        } else {
            // Image begins and ends on this page so it can not receive any more invalidations.
            // We will check it's hash later to see if it really was modified.
            MarkAsMaybeDirty(image_id, image);
        }
    }
}

void TextureCache::InvalidateMemoryFromGPU(VAddr address, size_t max_size, u64 writer) {
    ForEachImageInRegion(address, max_size, [&](ImageId image_id, Image& image) {
        // Consider images that match base address or lie entirely inside the written range.
        // TODO: Maybe also consider subresources
        const bool contained = image.info.guest_address >= address &&
                               image.info.guest_address + image.info.guest_size <=
                                   address + max_size;
        if (image.info.guest_address != address && !contained) {
            return;
        }
        // Ensure image is reuploaded when accessed again.
        image.flags |= ImageFlagBits::GpuDirty;
        image.lbp3_writer = writer;
    });
}

void TextureCache::InvalidateMemoryFromFill(
    VAddr address, size_t max_size, size_t written, u32 value, u64 writer,
    std::vector<std::pair<ImageId, vk::ClearValue>>& clears) {
    const bool log = Lbp3FillLog();
    std::string line;
    ForEachImageInRegion(address, max_size, [&](ImageId image_id, Image& image) {
        const VAddr begin = image.info.guest_address;
        const VAddr end = begin + image.info.guest_size;
        const bool contained = begin >= address && end <= address + max_size;
        if (begin != address && !contained) {
            return;
        }
        // Wholly overwritten by the fill, no CPU write pending (its page tracking is left as
        // it is), and a clear reproduces the word: clear it; it then matches its memory.
        vk::ClearValue clear{};
        const bool cpu_dirty =
            True(image.flags & (ImageFlagBits::CpuDirty | ImageFlagBits::MaybeCpuDirty));
        if (begin >= address && end <= address + written && !cpu_dirty &&
            Lbp3FillClearValue(image, value, clear)) {
            clears.emplace_back(image_id, clear);
            if (log) {
                line += " clear " + Lbp3Describe(image) + ";";
            }
            return;
        }
        image.flags |= ImageFlagBits::GpuDirty;
        image.lbp3_writer = writer;
        if (log) {
            line += std::string(" re-upload") + (cpu_dirty ? " (cpu dirty) " : " ") +
                    Lbp3Describe(image) + ";";
        }
    });
    if (log) {
        char head[120];
        std::snprintf(head, sizeof(head), "[fills] fill %llx+%llx value %08x:",
                      (unsigned long long)address, (unsigned long long)written, value);
        Lbp3LogOnce(address * 31 + written * 7 + value + 1, head + line);
    }
}

void TextureCache::UnmapMemory(VAddr cpu_addr, size_t size) {
    SmallVector<ImageId, 16> deleted_images;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
    for (const ImageId id : deleted_images) {
        // TODO: Download image data back to host.
        FreeImage(id);
    }
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& requested_info, BindingType binding,
                                          ImageId cache_image_id) {
    auto& cache_image = slot_images[cache_image_id];

    if (!cache_image.info.props.is_depth && !requested_info.props.is_depth) {
        return {};
    }

    const bool stencil_match =
        requested_info.props.has_stencil == cache_image.info.props.has_stencil;
    const bool bpp_match = requested_info.num_bits == cache_image.info.num_bits;

    // If an image in the cache has less slices we need to expand it
    bool recreate = !cache_image.info.resources.Contains(requested_info.resources);  // sgdc3 80ffa53

    switch (binding) {
    case BindingType::Texture:
        // The guest requires a depth sampled texture, but cache can offer only Rxf. Need to
        // recreate the image.
        recreate |= requested_info.props.is_depth && !cache_image.info.props.is_depth;
        break;
    case BindingType::Storage:
        // If the guest is going to use previously created depth as storage, the image needs to be
        // recreated. (TODO: Probably a case with linear rgba8 aliasing is legit)
        recreate |= cache_image.info.props.is_depth;
        break;
    case BindingType::RenderTarget:
        // Render target can have only Rxf format. If the cache contains only Dx[S8] we need to
        // re-create the image.
        ASSERT(!requested_info.props.is_depth);
        recreate |= cache_image.info.props.is_depth;
        break;
    case BindingType::DepthTarget:
        // The guest has requested previously allocated texture to be bound as a depth target.
        // In this case we need to convert Rx float to a Dx[S8] as requested
        recreate |= !cache_image.info.props.is_depth;

        // The guest is trying to bind a depth target and cache has it. Need to be sure that aspects
        // and bpp match
        recreate |= cache_image.info.props.is_depth && !(stencil_match && bpp_match);
        break;
    default:
        break;
    }

    if (recreate) {
        auto new_info = requested_info;
        new_info.resources = std::max(requested_info.resources, cache_image.info.resources);
        new_info.UpdateSize();
        const auto new_image_id = slot_images.Insert(instance, runtime, slot_image_views, new_info);
        RegisterImage(new_image_id);

        // Inherit image usage
        auto& new_image = slot_images[new_image_id];
        new_image.usage = cache_image.usage;
        if (new_info.num_samples == 1 &&
            (new_info.resources.layers > cache_image.info.resources.layers ||
             new_info.resources.levels > cache_image.info.resources.levels)) {
            RefreshImage(new_image);
        }
        new_image.flags &= ~ImageFlagBits::Dirty;
        // When creating a depth buffer through overlap resolution don't clear it on first use.
        new_image.info.meta_info.htile_clear_mask = 0;
        runtime.CopyColorAndDepth(&cache_image, &new_image);

        // Free the cache image.
        FreeImage(cache_image_id);
        return new_image_id;
    }

    // Will be handled by view
    return cache_image_id;
}

std::tuple<ImageId, int, int> TextureCache::ResolveOverlap(const ImageInfo& image_info,
                                                           BindingType binding,
                                                           ImageId cache_image_id,
                                                           ImageId merged_image_id) {
    static constexpr u64 NUM_FRAMES_BEFORE_REMOVAL = 32;

    auto& cache_image = slot_images[cache_image_id];
    const bool safe_to_delete =
        scheduler.CurrentTick() - cache_image.tick_accessed_last > NUM_FRAMES_BEFORE_REMOVAL;

    // Equal address
    if (image_info.guest_address == cache_image.info.guest_address) {
        const u32 lhs_block_size = image_info.num_bits * image_info.num_samples;
        const u32 rhs_block_size = cache_image.info.num_bits * cache_image.info.num_samples;
        if (image_info.BlockDim() != cache_image.info.BlockDim() ||
            lhs_block_size != rhs_block_size) {
            // Very likely this kind of overlap is caused by allocation from a pool.
            if (safe_to_delete) {
                FreeImage(cache_image_id);
            }
            return {merged_image_id, -1, -1};
        }

        if (const auto depth_image_id = ResolveDepthOverlap(image_info, binding, cache_image_id)) {
            return {depth_image_id, -1, -1};
        }

        // Compressed view of uncompressed image with same block size.
        if (image_info.props.is_block && !cache_image.info.props.is_block) {
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        if (image_info.guest_size == cache_image.info.guest_size &&
            (image_info.type == AmdGpu::ImageType::Color3D ||
             cache_image.info.type == AmdGpu::ImageType::Color3D)) {
            const bool slices_of_volume =
                binding == BindingType::RenderTarget && cache_image.info.props.is_volume &&
                !image_info.props.is_volume &&
                image_info.size.width == cache_image.info.size.width &&
                image_info.size.height == cache_image.info.size.height &&
                image_info.resources.layers <= cache_image.info.size.depth;
            if (slices_of_volume) {
                return {cache_image_id, -1, -1};
            }
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        const bool pow2_padding_only =
            image_info.props.is_pow2 != cache_image.info.props.is_pow2 &&
            image_info.tile_mode == cache_image.info.tile_mode &&
            image_info.size == cache_image.info.size &&
            image_info.pitch == cache_image.info.pitch && image_info.resources.levels == 1 &&
            cache_image.info.resources.levels == 1 && image_info.resources.layers == 1 &&
            cache_image.info.resources.layers == 1;

        // Size and resources are less than or equal, use image view.
        if (image_info.pixel_format != cache_image.info.pixel_format ||
            image_info.guest_size <= cache_image.info.guest_size || pow2_padding_only) {
            auto result_id = merged_image_id ? merged_image_id : cache_image_id;
            const auto& result_image = slot_images[result_id];
            const bool is_compatible =
                IsVulkanFormatCompatible(result_image.info.pixel_format, image_info.pixel_format);
            return {is_compatible ? result_id : ImageId{}, -1, -1};
        }

        // Size and resources are greater, expand the image.
        if (image_info.type == cache_image.info.type &&
            !cache_image.info.resources.Contains(image_info.resources)) {  // sgdc3 80ffa53
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        // Size is greater but resources are not, because the tiling mode is different.
        // Likely the address is reused for a image with a different tiling mode.
        if (image_info.tile_mode != cache_image.info.tile_mode) {
            if (safe_to_delete) {
                FreeImage(cache_image_id);
            }
            return {merged_image_id, -1, -1};
        }

        // Enhanced debug logging for unreachable case
        // Calculate expected size based on format and dimensions
        u64 expected_size =
            (static_cast<u64>(image_info.size.width) * static_cast<u64>(image_info.size.height) *
             static_cast<u64>(image_info.size.depth) * static_cast<u64>(image_info.num_bits) / 8);
        LOG_ERROR(Render_Vulkan,
                  "Unresolvable image overlap with equal memory address:\n"
                  "=== OLD IMAGE (cached) ===\n"
                  "  Address:        {:#x}\n"
                  "  Size:           {:#x} bytes\n"
                  "  Format:         {}\n"
                  "  Type:           {}\n"
                  "  Width:          {}\n"
                  "  Height:         {}\n"
                  "  Depth:          {}\n"
                  "  Pitch:          {}\n"
                  "  Mip levels:     {}\n"
                  "  Array layers:   {}\n"
                  "  Samples:        {}\n"
                  "  Tile mode:      {:#x}\n"
                  "  Block size:     {} bits\n"
                  "  Is block-comp:  {}\n"
                  "  Guest size:     {:#x}\n"
                  "  Last accessed:  tick {}\n"
                  "  Safe to delete: {}\n"
                  "  isPow2:         {}\n"
                  "  Alt tile:       {}\n"
                  "\n"
                  "=== NEW IMAGE (requested) ===\n"
                  "  Address:        {:#x}\n"
                  "  Size:           {:#x} bytes\n"
                  "  Format:         {}\n"
                  "  Type:           {}\n"
                  "  Width:          {}\n"
                  "  Height:         {}\n"
                  "  Depth:          {}\n"
                  "  Pitch:          {}\n"
                  "  Mip levels:     {}\n"
                  "  Array layers:   {}\n"
                  "  Samples:        {}\n"
                  "  Tile mode:      {:#x}\n"
                  "  Block size:     {} bits\n"
                  "  Is block-comp:  {}\n"
                  "  Guest size:     {:#x}\n"
                  "  isPow2:         {}\n"
                  "  Alt tile:       {}\n"
                  "\n"
                  "=== COMPARISON ===\n"
                  "  Same format:           {}\n"
                  "  Same type:             {}\n"
                  "  Same tile mode:        {}\n"
                  "  Same block size:       {}\n"
                  "  Same BlockDim:         {}\n"
                  "  Same pitch:            {}\n"
                  "  Same pow2:             {}\n"
                  "  Same alt tile:         {}\n"
                  "  Old resources <= new:  {} (old: {}, new: {})\n"
                  "  Old size <= new size:  {}\n"
                  "  Expected size (calc):  {} bytes\n"
                  "  Size ratio (new/expected): {:.2f}x\n"
                  "  Size ratio (new/old):  {:.2f}x\n"
                  "  Old vs expected diff:  {} bytes ({:+.2f}%)\n"
                  "  New vs expected diff:  {} bytes ({:+.2f}%)\n"
                  "  Merged image ID:       {}\n"
                  "  Binding type:          {}\n"
                  "  Current tick:          {}\n"
                  "  Age (ticks since last access): {}",

                  // Old image details
                  cache_image.info.guest_address, cache_image.info.guest_size,
                  vk::to_string(cache_image.info.pixel_format),
                  static_cast<int>(cache_image.info.type), cache_image.info.size.width,
                  cache_image.info.size.height, cache_image.info.size.depth, cache_image.info.pitch,
                  cache_image.info.resources.levels, cache_image.info.resources.layers,
                  cache_image.info.num_samples, static_cast<u32>(cache_image.info.tile_mode),
                  cache_image.info.num_bits, +cache_image.info.props.is_block,
                  cache_image.info.guest_size, cache_image.tick_accessed_last, safe_to_delete,
                  bool(cache_image.info.props.is_pow2), cache_image.info.alt_tile,

                  // New image details
                  image_info.guest_address, image_info.guest_size,
                  vk::to_string(image_info.pixel_format), static_cast<int>(image_info.type),
                  image_info.size.width, image_info.size.height, image_info.size.depth,
                  image_info.pitch, image_info.resources.levels, image_info.resources.layers,
                  image_info.num_samples, static_cast<u32>(image_info.tile_mode),
                  image_info.num_bits, image_info.props.is_block, image_info.guest_size,
                  bool(image_info.props.is_pow2), image_info.alt_tile,

                  // Comparison
                  (image_info.pixel_format == cache_image.info.pixel_format),
                  (image_info.type == cache_image.info.type),
                  (image_info.tile_mode == cache_image.info.tile_mode),
                  (image_info.num_bits == cache_image.info.num_bits),
                  (image_info.BlockDim() == cache_image.info.BlockDim()),
                  (image_info.pitch == cache_image.info.pitch),
                  (image_info.props.is_pow2 == cache_image.info.props.is_pow2),
                  (image_info.alt_tile == cache_image.info.alt_tile),
                  (cache_image.info.resources <= image_info.resources),
                  cache_image.info.resources.levels, image_info.resources.levels,
                  (cache_image.info.guest_size <= image_info.guest_size), expected_size,

                  // Size ratios
                  static_cast<double>(image_info.guest_size) / expected_size,
                  static_cast<double>(image_info.guest_size) / cache_image.info.guest_size,

                  // Difference between actual and expected sizes with percentages
                  static_cast<s64>(cache_image.info.guest_size) - static_cast<s64>(expected_size),
                  (static_cast<double>(cache_image.info.guest_size) / expected_size - 1.0) * 100.0,

                  static_cast<s64>(image_info.guest_size) - static_cast<s64>(expected_size),
                  (static_cast<double>(image_info.guest_size) / expected_size - 1.0) * 100.0,

                  merged_image_id.index, static_cast<int>(binding), scheduler.CurrentTick(),
                  scheduler.CurrentTick() - cache_image.tick_accessed_last);

        UNREACHABLE_MSG("Encountered unresolvable image overlap with equal memory address.");
    }

    // Right overlap, the image requested is a possible subresource of the image from cache.
    if (image_info.guest_address > cache_image.info.guest_address) {
        if (auto mip = image_info.MipOf(cache_image.info); mip >= 0) {
            if (auto slice = image_info.SliceOf(cache_image.info, mip); slice >= 0) {
                return {cache_image_id, mip, slice};
            }
        }

        // Image isn't a subresource but a chance overlap.
        if (safe_to_delete) {
            FreeImage(cache_image_id);
        }

        return {{}, -1, -1};
    } else {
        // Left overlap, the image from cache is a possible subresource of the image requested
        if (auto mip = cache_image.info.MipOf(image_info); mip >= 0) {
            if (auto slice = cache_image.info.SliceOf(image_info, mip); slice >= 0) {
                // We have a larger image created and a separate one, representing a subres of it
                // bound as render target. In this case we need to rebind render target.
                if (cache_image.binding.is_target) {
                    cache_image.binding.needs_rebind = 1u;
                    if (merged_image_id) {
                        GetImage(merged_image_id).binding.is_target = 1u;
                    }

                    FreeImage(cache_image_id);
                    return {merged_image_id, -1, -1};
                }

                // We need to have a larger, already allocated image to copy this one into
                if (merged_image_id) {
                    auto& merged_image = slot_images[merged_image_id];
                    runtime.CopyMip(&cache_image, &merged_image, mip, slice);
                    FreeImage(cache_image_id);
                }
            }
        }
    }

    return {merged_image_id, -1, -1};
}

namespace {
// LBP3 debug: one-line description of an image for overlap diagnostics.
std::string DescribeInfo(const ImageInfo& i) {
    return fmt::format("{:#x} {}x{}x{} {} layers={} mips={} tile={} bits={} size={:#x} type={}", i.guest_address,
                       i.size.width, i.size.height, i.size.depth, vk::to_string(i.pixel_format),
                       i.resources.layers, i.resources.levels, static_cast<u32>(i.tile_mode), i.num_bits,
                       i.guest_size, static_cast<u32>(i.type));
}
} // namespace

namespace {
// LBP3 (milestone 5, perf/first_frame.md): LBP3 fills its lighting volumes (render-target
// arrays of 64, 64 and 16 slices) one slice at a time, and on the first frame each slice k asks
// for k+1 layers, so the array was expanded one layer at a time: 141 expansions in one frame,
// each re-uploading the whole grown image from guest memory (537 MB, 521 MB of it overwritten
// at once by the copy of the old layers) and creating, copying and freeing a new image: ~47 ms
// of the command processor and ~60 ms of GPU work. Now a layers-only growth is rounded up to a
// power of two (6 growths for 64 slices; 144 expansions on the Prologue route became 19) and,
// once whole groups of the volumes' thick tiling (4 slices) are added, uploads only the new
// layers. LBP3_EXPAND=old restores the old path.
bool ExpandOld() {
    static const bool old = [] {
        const char* v = std::getenv("LBP3_EXPAND");
        return v && std::string_view(v) == "old";
    }();
    return old;
}

// A growth in array layers only, of an image whose layers can be uploaded on their own: one
// mip level, 2D (not a volume), single-sample, not block-compressed or depth, the same
// per-layer layout in both. Returns nullptr for a layers-only growth, otherwise why not.
const char* NotLayerGrowth(const ImageInfo& from, const ImageInfo& to) {
    if (from.type != to.type) return "type";
    if (from.props.is_volume || to.props.is_volume || to.type == AmdGpu::ImageType::Color3D)
        return "volume";
    if (from.resources.levels != 1 || to.resources.levels != 1) return "mips";
    if (to.resources.layers <= from.resources.layers || from.resources.layers == 0) return "layers";
    if (!(from.size == to.size)) return "size";
    if (from.pitch != to.pitch) return "pitch";
    if (from.pixel_format != to.pixel_format) return "format";
    if (from.tile_mode != to.tile_mode || from.array_mode != to.array_mode) return "tiling";
    if (from.num_bits != to.num_bits) return "bits";
    if (from.num_samples != 1 || to.num_samples != 1) return "samples";
    if (from.alt_tile != to.alt_tile || from.bank_swizzle != to.bank_swizzle) return "swizzle";
    if (from.props.is_block || to.props.is_block) return "block";
    if (from.props.is_depth || to.props.is_depth) return "depth";
    if (from.props.is_pow2 != to.props.is_pow2 || from.props.is_tiled != to.props.is_tiled)
        return "props";
    // Thick tiling (LBP3's lighting volumes: 4 slices per micro tile) is fine: UploadLayers
    // only takes whole groups of slices and falls back to the whole image otherwise.
    if (from.guest_size % from.resources.layers != 0 || to.guest_size % to.resources.layers != 0)
        return "layer size";
    if (from.guest_size / from.resources.layers != to.guest_size / to.resources.layers)
        return "layer stride";
    return nullptr;
}

bool IsLayerGrowth(const ImageInfo& from, const ImageInfo& to) {
    const char* why = NotLayerGrowth(from, to);
    if (why) {
        // Once per reason and address: what keeps an expansion off the fast path (and, for a
        // grown array later used as a 3D image, its real depth).
        static std::mutex m;
        static std::set<std::pair<std::string, VAddr>> seen;
        std::lock_guard lk(m);
        if (seen.size() < 256 && seen.emplace(why, to.guest_address).second)
            std::fprintf(stderr, "[gpu] expand: not a layers-only growth (%s): %s -> %s\n", why,
                         DescribeInfo(from).c_str(), DescribeInfo(to).c_str());
    }
    return why == nullptr;
}
} // namespace

ImageInfo TextureCache::GrowLayers(const ImageInfo& requested, ImageId image_id) {
    constexpr u32 kMaxLayers = 256;  // Vulkan's guaranteed maxImageArrayLayers
    const u32 want = requested.resources.layers;
    const u32 grown_layers = std::bit_ceil(want);
    if (grown_layers == want || grown_layers > kMaxLayers) {
        return requested;
    }
    ImageInfo grown = requested;
    grown.resources.layers = grown_layers;
    grown.UpdateSize();
    if (grown.guest_size <= requested.guest_size ||
        grown.guest_size / grown_layers != requested.guest_size / want) {
        return requested;
    }
    // Only when no other image lives in the extra guest memory: the grown image claims it.
    bool free = true;
    ForEachImageInRegion(requested.guest_address + requested.guest_size,
                         grown.guest_size - requested.guest_size, [&](ImageId id, Image&) {
                             if (id != image_id) {
                                 free = false;
                             }
                         });
    // Every grow (a few per array): the final size per address, to check against the array's
    // real size when the game later uses it whole.
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1) < 512)
        std::fprintf(stderr, "[gpu] expand: %#llx %u -> %u layers%s\n",
                     static_cast<unsigned long long>(requested.guest_address), want,
                     free ? grown_layers : want, free ? " (grown ahead)" : " (another image in the way)");
    return free ? grown : requested;
}

bool TextureCache::UploadLayers(Image& image, u32 first, u32 count) {
    const ImageInfo& info = image.info;
    if (count == 0 || info.resources.levels != 1 || info.num_samples != 1 ||
        first + count > info.resources.layers || info.guest_size % info.resources.layers != 0) {
        return false;
    }
    // Thick tiling interleaves `thickness` slices in each micro tile, so only whole groups of
    // them can be detiled on their own (offsets inside the buffer stay group-aligned, and the
    // detiler adds the absolute base slice for the pipe and bank rotations).
    const u32 thickness = AmdGpu::GetMicroTileThickness(info.array_mode);
    if (thickness == 0 || first % thickness != 0 || count % thickness != 0) {
        return false;
    }
    const u32 slice_bytes = info.guest_size / info.resources.layers;
    ImageInfo sub = info;
    sub.resources.layers = count;
    sub.guest_address = info.guest_address + VAddr(first) * slice_bytes;
    sub.UpdateSize();
    if (sub.guest_size != slice_bytes * count) {
        return false;
    }

    const u32 width = info.size.width;
    const u32 height = info.size.height;
    const auto [mip_size, mip_pitch, mip_height, mip_offset] = sub.mips_layout[0];
    vk::BufferImageCopy copy{
        .bufferOffset = mip_offset,
        .bufferRowLength = mip_pitch,
        .bufferImageHeight = mip_height,
        .imageSubresource{
            .aspectMask = image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil,
            .mipLevel = 0,
            .baseArrayLayer = first,
            .layerCount = count,
        },
        .imageOffset = {0, 0, 0},
        .imageExtent = {mip_pitch ? std::min<u32>(mip_pitch, width) : width,
                        mip_height ? std::min<u32>(mip_height, height) : height, 1},
    };

    scheduler.EndRendering();
    const auto [in_buffer, in_offset] =
        buffer_cache.ObtainBufferForImage(sub.guest_address, sub.guest_size);
    const auto [buffer, offset] = tile_manager.DetileImage(in_buffer, in_offset, sub, first);
    copy.bufferOffset += offset;
    runtime.UploadImage(&image, buffer, {&copy, 1});
    return true;
}

ImageId TextureCache::ExpandImage(const ImageInfo& info, ImageId image_id) {
    LOG_WARNING(Render_Vulkan, "ExpandImage: {} -> {}", DescribeInfo(slot_images[image_id].info),
                DescribeInfo(info));
    ++g_lbp3ImageExpands;
    const ImageInfo old_info = slot_images[image_id].info;
    const bool layer_growth = !ExpandOld() && IsLayerGrowth(old_info, info);
    const ImageInfo new_info = layer_growth ? GrowLayers(info, image_id) : info;
    const auto new_image_id = slot_images.Insert(instance, runtime, slot_image_views, new_info);
    RegisterImage(new_image_id);

    auto& src_image = slot_images[image_id];
    auto& new_image = slot_images[new_image_id];

    // A layers-only growth uploads just the new layers; the old ones come from the copy below.
    const u32 old_layers = old_info.resources.layers;
    const bool uploaded =
        layer_growth && UploadLayers(new_image, old_layers, new_info.resources.layers - old_layers);
    if (layer_growth && !uploaded) {
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1) < 3)
            std::fprintf(stderr, "[gpu] expand: new-layer upload refused, whole image uploaded: %s\n",
                         DescribeInfo(new_info).c_str());
    }
    if (!uploaded) {
        RefreshImage(new_image);
    }
    runtime.CopyImage(&src_image, &new_image);

    if (src_image.binding.is_bound || src_image.binding.is_target) {
        src_image.binding.needs_rebind = 1u;
    }

    FreeImage(image_id);
    TrackImage(new_image_id);
    return new_image_id;
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_fmt) {
    const auto& info = desc.info;
    ASSERT(info.guest_address != 0);

    SmallVector<ImageId, 8> image_ids;
    ForEachImageInRegion(info.guest_address, info.guest_size,
                         [&](ImageId image_id, Image& image) { image_ids.push_back(image_id); });

    ImageId image_id{};

    // Check for a perfect match first
    for (const auto& cache_id : image_ids) {
        auto& cache_image = slot_images[cache_id];
        if (cache_image.info.guest_address != info.guest_address) {
            continue;
        }
        if (cache_image.info.guest_size != info.guest_size) {
            continue;
        }
        if (cache_image.info.size != info.size) {
            continue;
        }
        if (!IsVulkanFormatCompatible(cache_image.info.pixel_format, info.pixel_format) ||
            (cache_image.info.type != info.type && info.size != Extent3D{1, 1, 1})) {
            continue;
        }
        if (exact_fmt && info.pixel_format != cache_image.info.pixel_format) {
            continue;
        }
        image_id = cache_id;
    }

    // Try to resolve overlaps (if any)
    int view_mip{-1};
    int view_slice{-1};
    if (!image_id) {
        for (const auto& cache_id : image_ids) {
            view_mip = -1;
            view_slice = -1;

            const auto& merged_info = image_id ? slot_images[image_id].info : info;
            auto [overlap_image_id, overlap_view_mip, overlap_view_slice] =
                ResolveOverlap(merged_info, desc.type, cache_id, image_id);
            if (overlap_image_id) {
                image_id = overlap_image_id;
                view_mip = overlap_view_mip;
                view_slice = overlap_view_slice;
            }
        }
    }

    if (image_id) {
        Image& image_resolved = slot_images[image_id];
        if (exact_fmt && info.pixel_format != image_resolved.info.pixel_format) {
            // Cannot reuse this image as we need the exact requested format.
            image_id = {};
        } else if (!image_resolved.info.resources.Contains(info.resources) &&  // sgdc3 80ffa53
                   !(image_resolved.info.props.is_volume && !info.props.is_volume &&
                     image_resolved.info.size.width == info.size.width &&
                     image_resolved.info.size.height == info.size.height &&
                     info.resources.levels <= image_resolved.info.resources.levels &&
                     info.resources.layers <= image_resolved.info.size.depth)) {
            // (LBP3: a render target that is a slice of a cached 3D image - the game
            // fills 256x128x64 lighting volumes one slice at a time - asks for
            // "slice + 1" layers. The volume's depth provides those; it is created
            // 2D-array compatible, so slice views of it can be rendered to. Freeing it
            // here rebuilt the volume layer by layer every frame and lost its contents.)
            // The image was clearly picked up wrong.
            LOG_WARNING(Render_Vulkan, "Image overlap resolve failed: have {}, want {}",
                        DescribeInfo(image_resolved.info), DescribeInfo(info));
            FreeImage(image_id);
            image_id = {};
        }
    }
    // Create and register a new image
    if (!image_id) {
        ++g_lbp3ImageCreates;
        image_id = slot_images.Insert(instance, runtime, slot_image_views, info);
        RegisterImage(image_id);
    }

    Image& image = slot_images[image_id];
    image.tick_accessed_last = scheduler.CurrentTick();
    TouchImage(image);

    // If the image requested is a subresource of the image from cache record its location.
    if (view_mip > 0) {
        desc.view_info.range.base.level = view_mip;
    }
    if (view_slice > 0) {
        desc.view_info.range.base.layer = view_slice;
    }

    return image_id;
}

ImageId TextureCache::FindImageFromRange(VAddr address, size_t size, bool ensure_valid) {
    SmallVector<ImageId, 4> image_ids;
    ForEachImageWithAddress(address, [&](ImageId image_id, Image& image) {
        if (ensure_valid && !image.SafeToDownload()) {
            return;
        }
        image_ids.push_back(image_id);
    });
    if (image_ids.size() == 1) {
        // Sometimes image size might not exactly match with requested buffer size
        // If we only found 1 candidate image use it without too many questions.
        return image_ids.back();
    }
    if (!image_ids.empty()) {
        for (s32 i = 0; i < image_ids.size(); ++i) {
            Image& image = slot_images[image_ids[i]];
            if (image.info.guest_size == size) {
                return image_ids[i];
            }
        }
        LOG_WARNING(Render_Vulkan,
                    "Failed to find exact image match for copy addr={:#x}, size={:#x}", address,
                    size);
    }
    return {};
}

// LBP3: the game draws its lights into 16 colour targets of 512x256, back to back in memory, then
// samples that memory as one 512x4096 texture. On the PS4 that is one block of memory; here each
// target is its own image, so the tall texture held memory the GPU never wrote and placed lights lit
// nothing once the level had loaded. Each target lying whole rows inside a taller sampled image of
// the same width, pitch and format, and holding what the GPU drew, is copied into those rows before
// the texture is read. From LBPPC 0.1.4 (emurphy04, c333f27: GatherStackedTargets).
// LBP3_STACKED_TARGETS=0: not copied (as before).
void TextureCache::GatherStackedTargets(ImageId image_id) {
    static const bool enabled = [] {
        const char* v = std::getenv("LBP3_STACKED_TARGETS");
        const bool on = !(v && v[0] == '0');
        if (!on) {
            std::fprintf(stderr, "[gpu] stacked targets: off (LBP3_STACKED_TARGETS=0)\n");
        }
        return on;
    }();
    if (!enabled) {
        return;
    }
    Image& image = slot_images[image_id];
    const ImageInfo& info = image.info;
    if (info.props.is_depth || info.props.is_block || info.type != AmdGpu::ImageType::Color2D ||
        info.resources.levels != 1 || info.resources.layers != 1 || info.num_samples != 1 ||
        info.guest_address == 0) {
        return;
    }
    const u64 row_bytes = u64(info.pitch) * info.num_bits / 8;
    if (row_bytes == 0) {
        return;
    }
    SmallVector<std::pair<ImageId, u32>, 16> parts;
    ForEachImageInRegion(info.guest_address, info.guest_size, [&](ImageId part_id, Image& part) {
        const ImageInfo& p = part.info;
        if (part_id == image_id || p.guest_address < info.guest_address ||
            p.size.width != info.size.width || p.pitch != info.pitch ||
            p.size.height >= info.size.height || p.pixel_format != info.pixel_format ||
            p.type != info.type || p.resources.levels != 1 || p.resources.layers != 1 ||
            p.num_samples != 1 || p.props.is_depth || !part.SafeToDownload()) {
            return;
        }
        const u64 offset = p.guest_address - info.guest_address;
        if (offset % row_bytes != 0) {
            return;
        }
        const u64 y = offset / row_bytes;
        if (y + p.size.height > info.size.height ||
            ((info.props.is_tiled || p.props.is_tiled) && y % 8 != 0)) {
            return;
        }
        parts.emplace_back(part_id, static_cast<u32>(y));
    });
    if (parts.size() < 2) {
        return;
    }
    const ImageInfo& first = slot_images[parts[0].first].info;
    char line[200];
    std::snprintf(line, sizeof(line),
                  "[gpu] stacked targets: %zu targets of %ux%u copied into the %ux%u texture at %#llx",
                  parts.size(), first.size.width, first.size.height, info.size.width,
                  info.size.height, static_cast<unsigned long long>(info.guest_address));
    Lbp3LogOnce(info.guest_address * 977 + parts.size(), line);
    for (const auto& [part_id, y] : parts) {
        runtime.CopyIntoRows(&slot_images[part_id], &image, y);
    }
}

ImageView& TextureCache::FindTexture(ImageId image_id, const ImageDesc& desc) {
    Image& image = slot_images[image_id];
    if (desc.type == BindingType::Storage) {
        image.flags |= ImageFlagBits::GpuModified;
        if ((readback_linear_images && (!image.info.props.is_tiled || image.info.size.width <= 8) &&
             image.info.guest_address != 0) ||
            IsFluidCpuReadImage(image.info)) {
            std::unique_lock lk{download_images_mutex};
            download_images.emplace(image_id);
        }
    }
    UpdateImage(image_id);
    if (desc.type != BindingType::Storage) {
        GatherStackedTargets(image_id);
    }
    return image.FindView(desc.view_info);
}

// LBP3: render targets the game reads back on the CPU. Its captures (Take A Photo, Capture
// Object, the save icon, level thumbnails) render the scene into linear 32-bit colour targets
// (1280x720, 640x360 and 320x180 at a 720p render size), and the game copies them out with a
// plain memcpy a few frames later (eboot 0x4014f0), with no fence or label in between. Unless
// the image is written back to guest memory, that copy reads zeros and the photo is black.
// Such targets are queued here and downloaded (synchronously, at the submit or fence after the
// draw) while the game has a capture job queued (ProcessDownloadImages), even without
// LBP3_READBACK_IMAGES. The fluid's 64-wide linear images are downloaded every time
// (IsFluidCpuReadImage); LBP3_READBACK_IMAGES downloads every linear target.
static bool IsCpuReadRenderTarget(const ImageInfo& info) {
    return !info.props.is_tiled && !info.props.is_depth && info.num_bits == 32 &&
           info.num_samples == 1 && info.size.depth == 1 && info.resources.layers == 1 &&
           info.guest_address != 0;
}

ImageView& TextureCache::FindRenderTarget(ImageId image_id, const ImageDesc& desc) {
    Image& image = slot_images[image_id];
    image.flags |= ImageFlagBits::GpuModified;
    if ((readback_linear_images && (!image.info.props.is_tiled || image.info.size.width <= 8)) ||
        IsCpuReadRenderTarget(image.info) || IsFluidCpuReadImage(image.info)) {
        std::unique_lock lk{download_images_mutex};
        download_images.emplace(image_id);
    }
    image.usage.render_target = 1u;
    UpdateImage(image_id);

    // Register meta data for this color buffer
    if (desc.info.meta_info.cmask_addr) {
        surface_metas.emplace(desc.info.meta_info.cmask_addr,
                              MetaDataInfo{.type = MetaType::CMask});
        image.info.meta_info.cmask_addr = desc.info.meta_info.cmask_addr;
    }

    if (desc.info.meta_info.fmask_addr) {
        surface_metas.emplace(desc.info.meta_info.fmask_addr,
                              MetaDataInfo{.type = MetaType::FMask});
        image.info.meta_info.fmask_addr = desc.info.meta_info.fmask_addr;
    }

    return image.FindView(desc.view_info, false);
}

ImageView& TextureCache::FindDepthTarget(ImageId image_id, const ImageDesc& desc) {
    Image& image = slot_images[image_id];
    image.flags |= ImageFlagBits::GpuModified;
    image.usage.depth_target = 1u;
    UpdateImage(image_id);

    // Register meta data for this depth buffer
    if (desc.info.meta_info.htile_addr) {
        surface_metas.emplace(desc.info.meta_info.htile_addr,
                              MetaDataInfo{.type = MetaType::HTile,
                                           .clear_mask = image.info.meta_info.htile_clear_mask});
        image.info.meta_info.htile_addr = desc.info.meta_info.htile_addr;
    }

    AssociateStencil(image_id, desc.info);

    return image.FindView(desc.view_info, false);
}

void TextureCache::AssociateStencil(ImageId depth_id, const ImageInfo& depth_info) {
    if (depth_info.stencil_addr == 0) {
        return;
    }
    ImageId stencil_id{};
    ForEachImageInRegion(
        depth_info.stencil_addr, depth_info.stencil_size, [&](ImageId image_id, Image& image) {
            if (image.info.guest_address != depth_info.stencil_addr) {
                return;
            }
            if (image.info.pixel_format == vk::Format::eUndefined ||
                Vulkan::LiverpoolToVK::IsFormatStencilCompatible(image.info.pixel_format)) {
                stencil_id = image_id;
            }
        });
    if (!stencil_id) {
        ImageInfo info{};
        info.guest_address = depth_info.stencil_addr;
        info.guest_size = depth_info.stencil_size;
        info.size = depth_info.size;
        stencil_id = slot_images.Insert(instance, runtime, slot_image_views, info);
        RegisterImage(stencil_id);
    }
    Image& stencil_image = slot_images[stencil_id];
    TouchImage(stencil_image);
    stencil_image.AssociateDepth(depth_id, slot_images[depth_id].image_uid);
}

void TextureCache::RefreshImage(Image& image) {
    if (False(image.flags & ImageFlagBits::Dirty) || image.info.num_samples > 1) {
        return;
    }

    RENDERER_TRACE;
    TRACE_HINT(fmt::format("{:x}:{:x}", image.info.guest_address, image.info.guest_size));

    if (True(image.flags & ImageFlagBits::MaybeCpuDirty) &&
        False(image.flags & ImageFlagBits::CpuDirty)) {
        // The image size should be less than page size to be considered MaybeCpuDirty
        // So this calculation should be very uncommon and reasonably fast
        // For now we'll just check up to 64 first pixels
        const auto addr = std::bit_cast<u8*>(image.info.guest_address);
        const u32 w = std::min(image.info.size.width, u32(8));
        const u32 h = std::min(image.info.size.height, u32(8));

        const u32 s_w = image.info.props.is_block ? Common::DivCeil(w, 4u) : w;
        const u32 s_h = image.info.props.is_block ? Common::DivCeil(h, 4u) : h;
        const u32 size = s_w * s_h * (image.info.num_bits / 8);
        const u64 hash = XXH3_64bits(addr, size);
        if (image.hash == hash) {
            image.flags &= ~ImageFlagBits::MaybeCpuDirty;
            return;
        }
        image.hash = hash;
    }

    const u32 num_layers = image.info.resources.layers;
    const u32 num_mips = image.info.resources.levels;
    const bool is_gpu_modified = True(image.flags & ImageFlagBits::GpuModified);
    const bool is_gpu_dirty = True(image.flags & ImageFlagBits::GpuDirty);

    // LBP3: count the refresh ([fills] status line) and, with LBP3_FILL_LOG, name it once.
    ++g_lbp3Refreshes;
    g_lbp3RefreshBytes += image.info.guest_size;
    if (True(image.flags & (ImageFlagBits::CpuDirty | ImageFlagBits::MaybeCpuDirty))) {
        ++g_lbp3RefreshesCpu;
    }
    if (Lbp3FillLog()) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), " flags %x writer %016llx", u32(image.flags),
                      (unsigned long long)image.lbp3_writer);
        Lbp3LogOnce(image.info.guest_address * 131 + image.info.guest_size * 17 +
                        u64(image.info.pixel_format) * 3 + image.lbp3_writer + u32(image.flags),
                    "[fills] refresh " + Lbp3Describe(image) + buf);
    }

    SmallVector<vk::BufferImageCopy, 14> image_copies;
    for (u32 m = 0; m < num_mips; m++) {
        const u32 width = std::max(image.info.size.width >> m, 1u);
        const u32 height = std::max(image.info.size.height >> m, 1u);
        const u32 depth =
            image.info.props.is_volume ? std::max(image.info.size.depth >> m, 1u) : 1u;
        const auto [mip_size, mip_pitch, mip_height, mip_offset] = image.info.mips_layout[m];
        const u32 extent_width = mip_pitch ? std::min<u32>(mip_pitch, width) : width;
        const u32 extent_height = mip_height ? std::min<u32>(mip_height, height) : height;
        image_copies.push_back({
            .bufferOffset = mip_offset,
            .bufferRowLength = mip_pitch,
            .bufferImageHeight = mip_height,
            .imageSubresource{
                .aspectMask = image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil,
                .mipLevel = m,
                .baseArrayLayer = 0,
                .layerCount = num_layers,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = {extent_width, extent_height, depth},
        });
    }

    if (image_copies.empty()) {
        image.flags &= ~ImageFlagBits::Dirty;
        return;
    }

    scheduler.EndRendering();

    const auto [in_buffer, in_offset] =
        buffer_cache.ObtainBufferForImage(image.info.guest_address, image.info.guest_size);
    const auto [buffer, offset] = tile_manager.DetileImage(in_buffer, in_offset, image.info);
    for (auto& copy : image_copies) {
        copy.bufferOffset += offset;
    }

    runtime.UploadImage(&image, buffer, image_copies);
}

vk::Sampler TextureCache::GetSampler(const AmdGpu::Sampler& sharp,
                                     AmdGpu::BorderColorBuffer border_color_base,
                                     const bool is_depth) {
    // Compare and plain uses of one S# need separate samplers.
    const u64 hash = HashCombine(XXH3_64bits(&sharp, sizeof(sharp)), is_depth);
    const auto [it, new_sampler] = samplers.try_emplace(hash);
    if (new_sampler) {
        it->second = slot_samplers.Insert(instance, sharp, border_color_base, is_depth);
        Sampler& sampler = slot_samplers[it->second];
        sampler.hash = hash;
        sampler_lru_cache.Insert(sampler, gc_tick);
    }

    Sampler& sampler = slot_samplers[it->second];
    sampler_lru_cache.Touch(sampler, gc_tick);
    return sampler.Handle();
}

void TextureCache::RegisterImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered),
               "Trying to register an already registered image");
    image.flags |= ImageFlagBits::Registered;
    total_used_memory += Common::AlignUp(image.info.guest_size, 1024);
    image_lru_cache.Insert(image, gc_tick);
    const auto& info = image.info;
    ASSERT_MSG((info.guest_address & 0xff) == 0, "Trying to register an unaligned image");
    ForEachPage(info.guest_address, info.guest_size, [this, image_id, info](u64 page) {
        page_table[page].entries.emplace_back(BucketEntry{
            .key = u32(info.guest_address >> 8),
            .size = info.guest_size,
            .id = image_id,
        });
    });
}

void TextureCache::UnregisterImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(True(image.flags & ImageFlagBits::Registered),
               "Trying to unregister an already unregistered image");
    image.flags &= ~ImageFlagBits::Registered;
    image_lru_cache.Free(image);
    total_used_memory -= Common::AlignUp(image.info.guest_size, 1024);
    ForEachPage(image.info.guest_address, image.info.guest_size, [this, image_id](u64 page) {
        const auto page_it = page_table.find(page);
        ASSERT_MSG(page_it, "Unregistering unregistered page={:#x}", page << Traits::PAGE_BITS);
        auto& entries = page_it->entries;
        const auto vector_it = std::ranges::find(entries, image_id, &BucketEntry::id);
        ASSERT_MSG(vector_it != entries.end(), "Unregistering unregistered image in page={:#x}",
                   page << Traits::PAGE_BITS);
        entries.erase(vector_it);
    });
}

void TextureCache::TrackImage(ImageId image_id) {
    auto& image = slot_images[image_id];
    if (False(image.flags & ImageFlagBits::Registered)) {
        return;
    }
    const auto image_begin = image.info.guest_address;
    const auto image_end = image.info.guest_address + image.info.guest_size;
    if (image_begin == image.track_addr && image_end == image.track_addr_end) {
        return;
    }

    std::scoped_lock lk{image.mutex};
    if (image.IsUntracked()) {
        tracker.UpdatePageWatchers(image_begin, image.info.guest_size, PageOp::Track);
    } else {
        if (image_begin < image.track_addr) {
            tracker.UpdatePageWatchers(image_begin, image.track_addr - image_begin, PageOp::Track);
        }
        if (image.track_addr_end < image_end) {
            tracker.UpdatePageWatchers(image.track_addr_end, image_end - image.track_addr_end,
                                       PageOp::Track);
        }
    }
    image.track_addr = image_begin;
    image.track_addr_end = image_end;
}

void TextureCache::UntrackImage(ImageId image_id) {
    auto& image = slot_images[image_id];
    if (image.IsUntracked()) {
        return;
    }
    const auto addr = image.track_addr;
    const auto size = image.track_addr_end - image.track_addr;
    if (size != 0) {
        tracker.UpdatePageWatchers(addr, size, PageOp::Untrack);
    }
    image.track_addr = 0;
    image.track_addr_end = 0;
}

void TextureCache::UntrackImageHead(ImageId image_id) {
    auto& image = slot_images[image_id];
    const auto image_begin = image.info.guest_address;
    if (image.IsUntracked() || image_begin < image.track_addr) {
        return;
    }
    const auto addr = tracker.GetNextPageAddr(image_begin);
    const auto size = addr - image_begin;
    tracker.UpdatePageWatchers(image_begin, size, PageOp::Untrack);

    image.track_addr = addr;
    if (image.track_addr == image.track_addr_end) {
        // This image spans only 2 pages and both are modified,
        // but the image itself was not directly affected.
        // Cehck its hash later.
        MarkAsMaybeDirty(image_id, image);
    }
}

void TextureCache::UntrackImageTail(ImageId image_id) {
    auto& image = slot_images[image_id];
    const auto image_end = image.info.guest_address + image.info.guest_size;
    if (image.IsUntracked() || image.track_addr_end < image_end) {
        return;
    }
    ASSERT(image.track_addr_end != 0);
    const auto addr = tracker.GetPageAddr(image_end);
    const auto size = image_end - addr;
    image.track_addr_end = addr;
    if (image.track_addr == image.track_addr_end) {
        // This image spans only 2 pages and both are modified,
        // but the image itself was not directly affected.
        // Cehck its hash later.
        MarkAsMaybeDirty(image_id, image);
    }
    tracker.UpdatePageWatchers(addr, size, PageOp::Untrack);
}

void TextureCache::GarbageCollectImages() {
    if (instance.CanReportMemoryUsage()) {
        total_used_memory = instance.GetDeviceMemoryUsage();
    }
    if (total_used_memory < trigger_gc_memory) {
        return;
    }
    bool pressured = false;
    bool aggresive = false;
    u64 ticks_to_destroy = 0;
    size_t num_deletions = 0;

    const auto configure = [&](bool allow_aggressive) {
        pressured = total_used_memory >= pressure_gc_memory;
        aggresive = allow_aggressive && total_used_memory >= critical_gc_memory;
        ticks_to_destroy = aggresive ? 160 : pressured ? 80 : 16;
        ticks_to_destroy = std::min(ticks_to_destroy, gc_tick);
        num_deletions = aggresive ? 40 : pressured ? 20 : 10;
    };
    const auto clean_up = [&](Image& image) {
        if (num_deletions == 0) {
            return true;
        }
        --num_deletions;
        const bool download = image.SafeToDownload();
        const bool tiled = image.info.IsTiled();
        if (tiled && download) {
            // This is a workaround for now. We can't handle non-linear image downloads.
            return false;
        }
        if (download && !pressured) {
            return false;
        }
        const auto image_id = slot_images.GetSlotId(image);
        if (download) {
            DownloadImageMemory(image_id);
        }
        FreeImage(image_id);
        if (total_used_memory < critical_gc_memory) {
            if (aggresive) {
                num_deletions >>= 2;
                aggresive = false;
                return false;
            }
            if (pressured && total_used_memory < pressure_gc_memory) {
                num_deletions >>= 1;
                pressured = false;
            }
        }
        return false;
    };

    // Try to remove anything old enough and not high priority.
    configure(false);
    image_lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up);

    if (total_used_memory >= critical_gc_memory) {
        // If we are still over the critical limit, run an aggressive GC
        configure(true);
        image_lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up);
    }
}

void TextureCache::GarbageCollectSamplers() {
    total_used_samplers = samplers.size();
    if (total_used_samplers < trigger_gc_samplers) {
        return;
    }
    bool pressured = false;
    bool aggresive = false;
    u64 ticks_to_destroy = 0;
    size_t num_deletions = 0;

    const auto configure = [&](bool allow_aggressive) {
        pressured = total_used_samplers >= pressure_gc_samplers;
        aggresive = allow_aggressive && total_used_samplers >= critical_gc_samplers;
        ticks_to_destroy = aggresive ? 160 : pressured ? 80 : 16;
        ticks_to_destroy = std::min(ticks_to_destroy, gc_tick);
        num_deletions = aggresive ? 40 : pressured ? 20 : 10;
    };
    const auto clean_up = [&](Sampler& sampler) {
        if (num_deletions == 0) {
            return true;
        }
        --num_deletions;
        sampler_lru_cache.Free(sampler);
        samplers.erase(sampler.hash);
        const auto sampler_id = slot_samplers.GetSlotId(sampler);
        slot_samplers.Erase(sampler_id);
        return false;
    };

    // Try to remove anything old enough and not high priority.
    configure(false);
    sampler_lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up);

    if (total_used_samplers >= critical_gc_samplers) {
        // If we are still over the critical limit, run an aggressive GC
        configure(true);
        sampler_lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up);
    }
}

void TextureCache::RunGarbageCollector() {
    GarbageCollectImages();
    GarbageCollectSamplers();
    ++gc_tick;
}

void TextureCache::DeleteImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(image.IsUntracked(), "Image was not untracked");
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered), "Image was not unregistered");

    // Remove any registered meta areas.
    const auto& meta_info = image.info.meta_info;
    if (meta_info.cmask_addr) {
        surface_metas.erase(meta_info.cmask_addr);
    }
    if (meta_info.fmask_addr) {
        surface_metas.erase(meta_info.fmask_addr);
    }
    if (meta_info.htile_addr) {
        surface_metas.erase(meta_info.htile_addr);
    }

    {
        std::unique_lock lk{download_images_mutex};
        if (download_images.contains(image_id)) {
            download_images.erase(image_id);
        }
    }

    // Reclaim image and any image views it references.
    scheduler.DeferOperation([this, image_id] {
        Image& image = slot_images[image_id];
        for (auto& backing : image.backing_images) {
            for (const ImageViewId image_view_id : backing.image_view_ids) {
                slot_image_views.Erase(image_view_id);
            }
        }
        slot_images.Erase(image_id);
    });
}

} // namespace VideoCore
