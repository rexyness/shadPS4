// SPDX-FileCopyrightText: Copyright 2025-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <thread>
#include "common/lbp3_boot.h"
#include "common/lbp3_game_files.h"
#include "common/serdes.h"
#include "core/emulator_settings.h"
#include "shader_recompiler/frontend/fetch_shader.h"
#include "shader_recompiler/info.h"
#include "video_core/cache_storage.h"
#include "video_core/renderer_vulkan/lbp3_shader_refresh.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"

namespace Serialization {
/* You should increment versions below once corresponding serialization scheme is changed. */
// LBP3: 8 = v_rsq_clamp/v_rcp_clamp clamp to FLT_MAX and v_writelane_b32 writes one lane (sgdc3
// eb51f01), and s_and_b64 exec opens an exec scope (sethlikepie's F91): nearly every LBP3 shader
// translates differently, so a warm cache must not keep the old SPIR-V (sgdc3 174a8f4's rule).
static constexpr u32 ShaderBinaryVersion = 8u;
static constexpr u32 ShaderMetaVersion = 6u;
static constexpr u32 PipelineKeyVersion = 3u;
} // namespace Serialization

namespace Vulkan {

void RegisterPipelineData(const ComputePipelineKey& key,
                          ComputePipeline::SerializationSupport& sdata) {
    if (!Storage::DataBase::Instance().IsOpened()) {
        return;
    }

    Serialization::Archive ar{};
    Serialization::Writer pldata{ar};

    pldata.Write(Serialization::PipelineKeyVersion);
    pldata.Write(u32{1}); // compute

    key.Serialize(ar);
    sdata.Serialize(ar);

    Storage::DataBase::Instance().Save(Storage::BlobType::PipelineKey,
                                       fmt::format("c_{:#018x}", key.value), ar.TakeOff());
}

void RegisterPipelineData(const GraphicsPipelineKey& key, u64 hash,
                          GraphicsPipeline::SerializationSupport& sdata) {
    if (!Storage::DataBase::Instance().IsOpened()) {
        return;
    }

    Serialization::Archive ar{};
    Serialization::Writer pldata{ar};

    pldata.Write(Serialization::PipelineKeyVersion);
    pldata.Write(u32{0}); // graphics

    key.Serialize(ar);
    sdata.Serialize(ar);

    Storage::DataBase::Instance().Save(Storage::BlobType::PipelineKey,
                                       fmt::format("g_{:#018x}", hash), ar.TakeOff());
}

void RegisterShaderMeta(const Shader::Info& info,
                        const std::optional<Shader::Gcn::FetchShaderData>& fetch_shader_data,
                        const Shader::StageSpecialization& spec, size_t perm_hash,
                        size_t perm_idx) {
    if (!Storage::DataBase::Instance().IsOpened()) {
        return;
    }

    Serialization::Archive ar;
    Serialization::Writer meta{ar};

    meta.Write(Serialization::ShaderMetaVersion);
    meta.Write(Serialization::ShaderBinaryVersion);

    meta.Write(perm_hash);
    meta.Write(perm_idx);

    spec.Serialize(ar);
    info.Serialize(ar);

    Storage::DataBase::Instance().Save(Storage::BlobType::ShaderMeta,
                                       fmt::format("{:#018x}", perm_hash), ar.TakeOff());
}

u32 Lbp3ShaderMetaVersion() {
    return Serialization::ShaderMetaVersion;
}

u32 Lbp3ShaderBinaryVersion() {
    return Serialization::ShaderBinaryVersion;
}

void RegisterShaderBinary(std::vector<u32>&& spv, u64 pgm_hash, size_t perm_idx) {
    if (!Storage::DataBase::Instance().IsOpened()) {
        return;
    }

    Storage::DataBase::Instance().Save(Storage::BlobType::ShaderBinary,
                                       fmt::format("{:#018x}_{}", pgm_hash, perm_idx),
                                       std::move(spv));
}

bool LoadShaderMeta(Serialization::Archive& ar, Shader::Info& info,
                    Shader::StageSpecialization& spec, size_t& perm_idx) {
    Serialization::Reader meta{ar};

    u32 meta_version{};
    meta.Read(meta_version);
    if (meta_version != Serialization::ShaderMetaVersion) {
        return false;
    }

    u32 binary_version{};
    meta.Read(binary_version);
    if (binary_version != Serialization::ShaderBinaryVersion) {
        return false;
    }

    u64 perm_hash_ar{};
    meta.Read(perm_hash_ar);
    meta.Read(perm_idx);

    spec.Deserialize(ar);
    info.Deserialize(ar);
    return true;
}

void ComputePipelineKey::Serialize(Serialization::Archive& ar) const {
    Serialization::Writer key{ar};
    key.Write(value);
}

bool ComputePipelineKey::Deserialize(Serialization::Archive& ar) {
    Serialization::Reader key{ar};
    key.Read(value);
    return true;
}

void ComputePipeline::SerializationSupport::Serialize(Serialization::Archive& ar) const {
    // Nothing here yet
    return;
}

bool ComputePipeline::SerializationSupport::Deserialize(Serialization::Archive& ar) {
    // Nothing here yet
    return true;
}

// LBP3 Recompiled: a cached pipeline read at boot, built later on one of several threads.
// Ported from LBPPC (emurphy04), GPL-2.0-or-later, commit aad6a91
// (vk_pipeline_serialization.cpp: PipelineCache::PreloadJob). Our fetch shader is a pointer into
// a Program's permutation list, which later reads may grow (and move), so the job keeps a copy.
struct PipelineCache::PreloadJob {
    bool compute{};
    ComputePipelineKey compute_key{};
    GraphicsPipelineKey graphics_key{};
    std::array<const Shader::Info*, MaxShaderStages> infos{};
    std::array<Shader::RuntimeInfo, MaxShaderStages> runtime_infos{};
    std::array<vk::ShaderModule, MaxShaderStages> modules{};
    std::optional<Shader::Gcn::FetchShaderData> fetch_shader{};
    GraphicsPipeline::SerializationSupport graphics_sdata{};
    ComputePipeline::SerializationSupport compute_sdata{};
    std::unique_ptr<GraphicsPipeline> graphics;
    std::unique_ptr<ComputePipeline> compute_pipeline;
};

bool PipelineCache::LoadComputePipeline(Serialization::Archive& ar) {
    compute_key.Deserialize(ar);

    ComputePipeline::SerializationSupport sdata{};
    sdata.Deserialize(ar);

    std::vector<u8> meta_blob;
    Storage::DataBase::Instance().Load(Storage::BlobType::ShaderMeta,
                                       fmt::format("{:#018x}", compute_key.value), meta_blob);
    if (meta_blob.empty()) {
        return false;
    }

    Serialization::Archive meta_ar{std::move(meta_blob)};

    if (!LoadPipelineStage(meta_ar, 0)) {
        return false;
    }

    const auto [it, is_new] = compute_pipelines.try_emplace(compute_key);
    ASSERT(is_new);

    if (preload_jobs) {
        // LBP3 Recompiled: built later by BuildPreloaded (ported from LBPPC, see PreloadJob).
        auto& job = preload_jobs->emplace_back();
        job.compute = true;
        job.compute_key = compute_key;
        job.infos = infos;
        job.modules = modules;
        job.compute_sdata = sdata;
        infos.fill(nullptr);
        modules.fill(nullptr);
        return true;
    }

    it.value() =
        std::make_unique<ComputePipeline>(instance, scheduler, desc_heap, profile, *pipeline_cache,
                                          compute_key, *infos[0], modules[0], sdata, true);

    infos.fill(nullptr);
    modules.fill(nullptr);

    return true;
}

void GraphicsPipelineKey::Serialize(Serialization::Archive& ar) const {
    Serialization::Writer key{ar};

    key.Write(this, sizeof(*this));
}

bool GraphicsPipelineKey::Deserialize(Serialization::Archive& ar) {
    Serialization::Reader key{ar};

    key.Read(this, sizeof(*this));
    return true;
}

void GraphicsPipeline::SerializationSupport::Serialize(Serialization::Archive& ar) const {
    Serialization::Writer sdata{ar};

    sdata.Write(&vertex_attributes, sizeof(vertex_attributes));
    sdata.Write(&vertex_bindings, sizeof(vertex_bindings));
    sdata.Write(&divisors, sizeof(divisors));
    sdata.Write(multisampling);
    sdata.Write(tcs);
    sdata.Write(tes);
}

bool GraphicsPipeline::SerializationSupport::Deserialize(Serialization::Archive& ar) {
    Serialization::Reader sdata{ar};

    sdata.Read(&vertex_attributes, sizeof(vertex_attributes));
    sdata.Read(&vertex_bindings, sizeof(vertex_bindings));
    sdata.Read(&divisors, sizeof(divisors));
    sdata.Read(multisampling);
    sdata.Read(tcs);
    sdata.Read(tes);
    return true;
}

bool PipelineCache::LoadGraphicsPipeline(Serialization::Archive& ar) {
    // These are shared by every preloaded pipeline, and the early returns below (a missing meta
    // blob, a stage that fails to load) leave the previous pipeline's stages and fetch shader
    // behind for the next one: clear them on entry. (sgdc3 7184f52, via sethlikepie's
    // littlebigplanet3-pc 07cc7e7.)
    fetch_shader = nullptr;
    infos.fill(nullptr);
    modules.fill(nullptr);

    graphics_key.Deserialize(ar);

    GraphicsPipeline::SerializationSupport sdata{};
    sdata.Deserialize(ar);

    for (int stage_idx = 0; stage_idx < MaxShaderStages; ++stage_idx) {
        const auto& hash = graphics_key.stage_hashes[stage_idx];
        if (!hash) {
            continue;
        }

        std::vector<u8> meta_blob;
        Storage::DataBase::Instance().Load(Storage::BlobType::ShaderMeta,
                                           fmt::format("{:#018x}", hash), meta_blob);
        if (meta_blob.empty()) {
            return false;
        }

        Serialization::Archive meta_ar{std::move(meta_blob)};

        if (!LoadPipelineStage(meta_ar, stage_idx)) {
            return false;
        }
    }

    const auto [it, is_new] = graphics_pipelines.try_emplace(graphics_key);
    ASSERT(is_new);

    if (preload_jobs) {
        // LBP3 Recompiled: built later by BuildPreloaded (ported from LBPPC, see PreloadJob).
        auto& job = preload_jobs->emplace_back();
        job.graphics_key = graphics_key;
        job.infos = infos;
        job.runtime_infos = runtime_infos;
        job.modules = modules;
        if (fetch_shader) {
            job.fetch_shader = *fetch_shader;
        }
        job.graphics_sdata = sdata;
        infos.fill(nullptr);
        modules.fill(nullptr);
        fetch_shader = nullptr;
        return true;
    }

    it.value() = std::make_unique<GraphicsPipeline>(
        instance, scheduler, desc_heap, profile, graphics_key, *pipeline_cache, infos,
        runtime_infos, fetch_shader, modules, sdata, true);

    infos.fill(nullptr);
    modules.fill(nullptr);
    fetch_shader = nullptr;

    return true;
}

bool PipelineCache::LoadPipelineStage(Serialization::Archive& ar, size_t stage) {
    auto program = std::make_unique<Program>();
    Shader::StageSpecialization spec{};
    spec.info = &program->info;
    size_t perm_idx{};
    if (!LoadShaderMeta(ar, program->info, spec, perm_idx)) {
        return false;
    }

    std::vector<u32> spv{};
    Storage::DataBase::Instance().Load(Storage::BlobType::ShaderBinary,
                                       fmt::format("{:#018x}_{}", program->info.pgm_hash, perm_idx),
                                       spv);
    if (spv.empty()) {
        return false;
    }

    // Permutation hash depends on shader variation index. To prevent collisions, we need insert it
    // at the exact position rather than append

    vk::ShaderModule module{};

    auto [it_pgm, new_program] = program_cache.try_emplace(program->info.pgm_hash);
    if (new_program) {
        module = CompileSPV(spv, instance.GetDevice());
        it_pgm.value() = std::move(program);
    } else {
        const auto& it = std::ranges::find(it_pgm.value()->modules, spec, &Program::Module::spec);
        if (it != it_pgm.value()->modules.end()) {
            // A matching permutation is valid only at its original index. A different index means
            // the store holds entries from more than one cache generation, so this pipeline is
            // left to compile at runtime.
            const auto idx = std::distance(it_pgm.value()->modules.begin(), it);
            if (perm_idx != idx) {
                LOG_WARNING(Render_Vulkan,
                            "Cached permutation {} of {}_{:x} conflicts with index {}, skipping "
                            "preload",
                            perm_idx, program->info.hw_stage, program->info.pgm_hash, idx);
                return false;
            }
            module = it->module;
        } else {
            module = CompileSPV(spv, instance.GetDevice());
        }
    }
    it_pgm.value()->InsertPermut(module, std::move(spec), perm_idx);

    infos[stage] = &it_pgm.value()->info;
    modules[stage] = module;
    if (auto& fetch = it_pgm.value()->modules[perm_idx].spec.fetch_shader_data; !fetch.Empty()) {
        fetch_shader = &fetch;
    }

    return true;
}

void PipelineCache::WarmUp() {
    if (!EmulatorSettings.IsPipelineCacheEnabled()) {
        return;
    }

    Storage::DataBase::Instance().Open();

    // Check if cache is compatible
    std::vector<u8> profile_data{};
    Storage::DataBase::Instance().Load(Storage::BlobType::ShaderProfile, "profile", profile_data);
    if (profile_data.empty()) {
        Storage::DataBase::Instance().FinishPreload();

        profile_data.resize(sizeof(profile));
        std::memcpy(profile_data.data(), &profile, sizeof(profile));
        Storage::DataBase::Instance().Save(Storage::BlobType::ShaderProfile, "profile",
                                           std::move(profile_data));
        return;
    }
    if (profile_data.size() != sizeof(Shader::Profile)) {
        LOG_WARNING(Render,
                    "Pipeline cache profile has unexpected size ({} != {}). Ignoring the cache",
                    profile_data.size(), sizeof(Shader::Profile));
        Storage::DataBase::Instance().Close();
        return;
    }

    Shader::Profile cached_profile{};
    std::memcpy(&cached_profile, profile_data.data(), sizeof(cached_profile));
    if (cached_profile != profile) {
        LOG_WARNING(Render,
                    "Pipeline cache isn't compatible with current system. Ignoring the cache");
        Storage::DataBase::Instance().Close();
        return;
    }

    // LBP3 Recompiled: after an update that changed shader translation, translate the stale
    // entries again from the game's own shader code, so the preload below finds them current
    // instead of every place freezing again on its next visit (lbp3_shader_refresh.h).
    Lbp3ShaderRefresh::RunAndLog(profile, Lbp3GameFiles::Roots());

    u32 num_pipelines{};
    u32 num_total_pipelines{};

    // LBP3 Recompiled: the stages are read here, one after the other; the pipelines are then
    // built on several threads (BuildPreloaded), where the driver spends nearly all of the
    // preload's time. Ported from LBPPC (emurphy04), GPL-2.0-or-later, commit aad6a91
    // (PipelineCache::WarmUp). LBP3_PIPELINE_THREADS=1 is the old serial preload.
    u32 threads = std::clamp(std::thread::hardware_concurrency(), 2u, 17u) - 1;
    if (const char* env = std::getenv("LBP3_PIPELINE_THREADS"); env && *env) {
        threads = std::clamp<u32>(u32(std::strtoul(env, nullptr, 10)), 1u, 64u);
    }
    const auto preload_start = std::chrono::steady_clock::now();
    std::vector<PreloadJob> jobs;
    preload_jobs = threads > 1 ? &jobs : nullptr;

    // LBP3 Recompiled: progress for the boot loading screen (common/lbp3_boot.h). The count is
    // a listing of the cache folder, no file reads. LBP3_PRELOAD_DELAY_US=<n> (tests only) waits
    // n microseconds per pipeline, to stand in for a cold start after a reboot (25-40 s).
    Lbp3Boot::Enter(Lbp3Boot::kReading,
                    Storage::DataBase::Instance().CountBlobs(Storage::BlobType::PipelineKey));
    u32 delay_us = 0;
    if (const char* env = std::getenv("LBP3_PRELOAD_DELAY_US"); env && *env) {
        delay_us = std::min<u32>(u32(std::strtoul(env, nullptr, 10)), 100000u);
    }
    // LBP3 Recompiled: when the loop below finds the files slow to read (a cold start: files not
    // yet cached or scanned cost milliseconds each to open), the rest of the cache is read ahead
    // on `threads` threads (DataBase::StartPrefetch; 11x faster than one at a time in a test).
    // Warm starts read a pipeline in ~0.7 ms and never start it (it cost them 0.55 s). Checked
    // every 128 pipelines: slower than 2 ms each starts it. Stopped and joined once the loop is
    // done. LBP3_PRELOAD_PREFETCH=0: never; =1: from the start.
    const char* prefetch_env = std::getenv("LBP3_PRELOAD_PREFETCH");
    const int prefetch_mode =
        !prefetch_env || !*prefetch_env ? 2 : (prefetch_env[0] == '0' ? 0 : 1);
    std::vector<std::jthread> prefetch;
    u32 prefetch_at = 0; // the pipeline count when it started
    const auto start_prefetch = [&] {
        prefetch = Storage::DataBase::Instance().StartPrefetch(std::max(threads, 2u));
        prefetch_at = num_total_pipelines;
    };
    if (prefetch_mode == 1) {
        start_prefetch();
    }
    auto window_start = std::chrono::steady_clock::now();

    Storage::DataBase::Instance().ForEachBlob(
        Storage::BlobType::PipelineKey, [&](std::vector<u8>&& data) {
            ++num_total_pipelines;
            Lbp3Boot::Step();
            if (delay_us) {
                std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
            }
            if (prefetch_mode == 2 && prefetch.empty() && num_total_pipelines % 128 == 0) {
                const auto now = std::chrono::steady_clock::now();
                if (now - window_start > std::chrono::milliseconds(128 * 2)) {
                    start_prefetch();
                }
                window_start = now;
            }

            Serialization::Archive ar{std::move(data)};
            Serialization::Reader pldata{ar};

            u32 version{};
            pldata.Read(version);
            if (version != Serialization::PipelineKeyVersion) {
                return;
            }

            u32 is_compute{};
            pldata.Read(is_compute);

            bool result{};
            if (is_compute) {
                result = LoadComputePipeline(ar);
            } else {
                result = LoadGraphicsPipeline(ar);
            }

            if (result) {
                ++num_pipelines;
            }
        });

    preload_jobs = nullptr;
    if (!prefetch.empty()) {
        std::fprintf(stderr,
                     "[gpu] pipeline preload: slow reads, the cache was read ahead on %zu threads "
                     "from pipeline %u on\n",
                     prefetch.size(), prefetch_at);
    }
    prefetch.clear(); // stop and join the read-ahead threads before the builds start
    // Reading (keys, metas, SPIR-V, shader modules) is serial; with threads > 1 the pipelines
    // are built afterwards, else they were built while reading.
    const auto read_end = std::chrono::steady_clock::now();
    BuildPreloaded(jobs, threads);
    const auto build_end = std::chrono::steady_clock::now();
    const auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    std::fprintf(stderr,
                 "[gpu] pipeline preload: %u of %u cached pipelines in %.2f s (reading %.2f s, "
                 "building %.2f s on %u thread%s)\n",
                 num_pipelines, num_total_pipelines, secs(preload_start, build_end),
                 secs(preload_start, read_end), secs(read_end, build_end),
                 threads > 1 ? std::min<u32>(threads, u32(std::max<size_t>(jobs.size(), 1))) : 1u,
                 threads > 1 && jobs.size() > 1 ? "s" : "");

    LOG_INFO(Render, "Preloaded {} pipelines", num_pipelines);
    if (num_total_pipelines > num_pipelines) {
        LOG_WARNING(Render, "{} stale pipelines were found. Consider re-generating the cache",
                    num_total_pipelines - num_pipelines);
    }

    Storage::DataBase::Instance().FinishPreload();
}

// LBP3 Recompiled: builds the preload's pipelines on `threads` threads (the calling one
// included), then files them in the maps. Ported from LBPPC (emurphy04), GPL-2.0-or-later,
// commit aad6a91 (PipelineCache::BuildPreloaded). Thread safety: the builds only call into the
// device (vkCreate*; the VkPipelineCache is synchronized by the driver) and read the job's own
// data and the Programs' Info, which no other thread touches during WarmUp. WarmUp runs in the
// PipelineCache constructor, before the rasterizer draws anything, and the maps are only
// written here, after every thread has joined. A pipeline the driver refuses asserts as it did
// in the serial preload.
void PipelineCache::BuildPreloaded(std::vector<PreloadJob>& jobs, u32 threads) {
    if (jobs.empty()) {
        return;
    }
    threads = std::min<u32>(threads, u32(jobs.size()));
    Lbp3Boot::Enter(Lbp3Boot::kBuilding, u32(jobs.size()));
    std::atomic<size_t> next{0};
    const auto build = [&] {
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < jobs.size();
             Lbp3Boot::Step()) {
            auto& job = jobs[i];
            if (job.compute) {
                job.compute_pipeline = std::make_unique<ComputePipeline>(
                    instance, scheduler, desc_heap, profile, *pipeline_cache, job.compute_key,
                    *job.infos[0], job.modules[0], job.compute_sdata, true);
            } else {
                job.graphics = std::make_unique<GraphicsPipeline>(
                    instance, scheduler, desc_heap, profile, job.graphics_key, *pipeline_cache,
                    job.infos, job.runtime_infos,
                    job.fetch_shader ? &*job.fetch_shader : nullptr, job.modules,
                    job.graphics_sdata, true);
            }
        }
    };
    {
        std::vector<std::jthread> pool;
        pool.reserve(threads > 0 ? threads - 1 : 0);
        for (u32 t = 1; t < threads; ++t) {
            pool.emplace_back(build);
        }
        build();
    } // joins the pool
    for (auto& job : jobs) {
        if (job.compute) {
            compute_pipelines[job.compute_key] = std::move(job.compute_pipeline);
        } else {
            graphics_pipelines[job.graphics_key] = std::move(job.graphics);
        }
    }
}

void PipelineCache::Sync() {
    Storage::DataBase::Instance().Close();
}

} // namespace Vulkan

namespace Shader {

void Info::Serialize(Serialization::Archive& ar) const {
    Serialization::Writer info{ar};

    info.Write(this, sizeof(InfoPersistent));
    info.Write(flattened_ud_buf);
    srt_info.Serialize(ar);
}

bool Info::Deserialize(Serialization::Archive& ar) {
    Serialization::Reader info{ar};

    info.Read(this, sizeof(Shader::InfoPersistent));
    info.Read(flattened_ud_buf);

    return srt_info.Deserialize(ar);
}

void Gcn::FetchShaderData::Serialize(Serialization::Archive& ar) const {
    Serialization::Writer fetch{ar};
    ar.Grow(6 + attributes.size() * sizeof(VertexAttribute));

    fetch.Write(size);
    fetch.Write(vertex_offset_sgpr);
    fetch.Write(instance_offset_sgpr);
    fetch.Write(attributes);
}

bool Gcn::FetchShaderData::Deserialize(Serialization::Archive& ar) {
    Serialization::Reader fetch{ar};

    fetch.Read(size);
    fetch.Read(vertex_offset_sgpr);
    fetch.Read(instance_offset_sgpr);
    fetch.Read(attributes);

    return true;
}

void PersistentSrtInfo::Serialize(Serialization::Archive& ar) const {
    Serialization::Writer srt{ar};

    srt.Write(this, sizeof(*this));
    if (walker_func_size) {
        srt.Write(reinterpret_cast<void*>(walker_func), walker_func_size);
    }
}

bool PersistentSrtInfo::Deserialize(Serialization::Archive& ar) {
    Serialization::Reader srt{ar};

    srt.Read(this, sizeof(*this));

    if (walker_func_size) {
        walker_func = RegisterWalkerCode(ar.CurrPtr(), walker_func_size);
        ar.Advance(walker_func_size);
    }

    return true;
}

void StageSpecialization::Serialize(Serialization::Archive& ar) const {
    Serialization::Writer spec{ar};

    spec.Write(start);
    spec.Write(runtime_info);

    spec.Write(bitset.to_string());

    if (!fetch_shader_data.Empty()) {
        spec.Write(sizeof(fetch_shader_data));
        fetch_shader_data.Serialize(ar);
    } else {
        spec.Write(size_t{0});
    }

    spec.Write(vs_attribs);
    spec.Write(buffers);
    spec.Write(images);
    spec.Write(fmasks);
    spec.Write(samplers);
}

bool StageSpecialization::Deserialize(Serialization::Archive& ar) {
    Serialization::Reader spec{ar};

    spec.Read(start);
    spec.Read(runtime_info);

    std::string bits{};
    spec.Read(bits);
    bitset = std::bitset<MaxStageResources>(bits);

    u64 fetch_data_size{};
    spec.Read(fetch_data_size);

    if (fetch_data_size) {
        Gcn::FetchShaderData fetch_data;
        fetch_data.Deserialize(ar);
        fetch_shader_data = fetch_data;
    }

    spec.Read(vs_attribs);
    spec.Read(buffers);
    spec.Read(images);
    spec.Read(fmasks);
    spec.Read(samplers);

    return true;
}

} // namespace Shader
