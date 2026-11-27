// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "video_core/renderer_vulkan/lbp3_shader_refresh.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <miniz.h>

#include "common/lbp3_boot.h"
#include "common/lbp3_res.h"
#include "common/serdes.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/lbp3_saved_state.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/recompiler.h"
#include "shader_recompiler/specialization.h"
#include "video_core/cache_storage.h"
#include "video_core/renderer_vulkan/vk_pipeline_serialization.h"

namespace Vulkan::Lbp3ShaderRefresh {

namespace {

namespace fs = std::filesystem;

constexpr std::string_view kFooterSignature{"OrbShdr"};
constexpr u32 kMovVccHi = 0xBEEB03FF; // s_mov_b32 vcc_hi, <literal>: how most shaders start
constexpr u32 kEndPgm = 0xBF810000;   // s_endpgm

double SecondsSince(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

u16 Be16(const u8* p) {
    return u16(p[0] << 8 | p[1]);
}

u32 Be32(const u8* p) {
    return u32(p[0]) << 24 | u32(p[1]) << 16 | u32(p[2]) << 8 | u32(p[3]);
}

template <typename T>
T Le(const u8* p) {
    T v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// An LBP resource's data, decompressed. The compressed form is a chunk table (u16 1, u16 count,
// count x (u16 packed, u16 unpacked), big-endian) followed by the chunks, each a zlib stream or,
// when its two sizes are equal, stored as is. Resources have a header before the table; the
// shader containers (.vpo/.fpo) are stored with none.
bool Decompress(const std::vector<u8>& in, std::vector<u8>& out) {
    for (size_t off = 0; off <= 48 && off + 4 <= in.size(); ++off) {
        if (Be16(&in[off]) != 1) {
            continue;
        }
        const u32 count = Be16(&in[off + 2]);
        const size_t table = off + 4;
        if (count == 0 || count > 8192 || table + count * 4 > in.size()) {
            continue;
        }
        size_t packed_total = 0;
        for (u32 i = 0; i < count; ++i) {
            packed_total += Be16(&in[table + i * 4]);
        }
        size_t pos = table + count * 4;
        if (pos + packed_total > in.size()) {
            continue;
        }
        out.clear();
        bool ok = true;
        for (u32 i = 0; i < count && ok; ++i) {
            const u32 packed = Be16(&in[table + i * 4]);
            const u32 unpacked = Be16(&in[table + i * 4 + 2]);
            if (packed == unpacked) {
                out.insert(out.end(), in.begin() + pos, in.begin() + pos + packed);
            } else {
                const size_t at = out.size();
                mz_ulong size = unpacked ? unpacked : 0x10000;
                out.resize(at + size);
                ok = mz_uncompress(out.data() + at, &size, in.data() + pos, packed) == MZ_OK &&
                     (unpacked == 0 || size == unpacked);
                out.resize(at + size);
            }
            pos += packed;
        }
        if (ok && !out.empty()) {
            return true;
        }
    }
    return false;
}

// Every shader in `buf` (found by its "OrbShdr" footer) whose hash is wanted, as code words.
void CollectShaders(const std::vector<u8>& buf, const std::unordered_set<u64>& wanted,
                    std::unordered_map<u64, std::vector<u32>>& found) {
    const auto* data = buf.data();
    const size_t size = buf.size();
    for (size_t j = 0; j + 32 <= size; ++j) {
        if (std::memcmp(data + j, kFooterSignature.data(), kFooterSignature.size()) != 0) {
            continue;
        }
        const u32 length = (Le<u32>(data + j + 8) >> 8) & 0xFFFFFF; // code bytes
        const u64 hash = Le<u64>(data + j + 16);
        if (length == 0 || length % 4 != 0 || !wanted.contains(hash) || found.contains(hash)) {
            continue;
        }
        // Most shaders start with s_mov_b32 vcc_hi whose literal points at the footer (as
        // AmdGpu::SearchBinaryInfo reads it).
        size_t start = SIZE_MAX;
        const size_t lowest = j > length + 0x400 ? j - length - 0x400 : j % 4;
        for (size_t k = j >= 8 ? j - 8 : 0; k >= lowest && k + 8 <= j; k -= 4) {
            if (Le<u32>(data + k) == kMovVccHi && k + (u64(Le<u32>(data + k + 4)) + 1) * 8 == j) {
                start = k;
                break;
            }
            if (k < 4) {
                break;
            }
        }
        // A shader container's (Shdr header) code starts at Shdr + 16 + the u32 at Shdr + 24.
        // Checked: the code then ends on s_endpgm.
        if (start == SIZE_MAX) {
            const std::string_view view{reinterpret_cast<const char*>(data), j};
            const size_t shdr = view.rfind("Shdr");
            if (shdr != std::string_view::npos && shdr + 28 <= j) {
                const size_t s = shdr + 16 + Le<u32>(data + shdr + 24);
                if (s + length <= j && Le<u32>(data + s + length - 4) == kEndPgm) {
                    start = s;
                }
            }
        }
        if (start == SIZE_MAX) {
            continue;
        }
        std::vector<u32> code(length / 4);
        std::memcpy(code.data(), data + start, length);
        found.emplace(hash, std::move(code));
    }
}

struct GameFile {
    fs::path path;
    bool farc{};
    std::vector<std::pair<u32, u32>> entries; // offset, size (archives only)
};

bool ReadFarcTable(GameFile& file) {
    std::ifstream in(file.path, std::ios::binary);
    if (!in) {
        return false;
    }
    in.seekg(0, std::ios::end);
    const u64 size = u64(in.tellg());
    if (size < 8) {
        return false;
    }
    u8 tail[8];
    in.seekg(std::streamoff(size - 8));
    in.read(reinterpret_cast<char*>(tail), 8);
    if (std::memcmp(tail + 4, "FARC", 4) != 0) {
        return false;
    }
    const u32 count = Be32(tail);
    if (u64(count) * 28 + 8 > size) {
        return false;
    }
    std::vector<u8> table(size_t(count) * 28);
    in.seekg(std::streamoff(size - 8 - table.size()));
    in.read(reinterpret_cast<char*>(table.data()), std::streamsize(table.size()));
    file.entries.reserve(count);
    for (u32 i = 0; i < count; ++i) {
        file.entries.emplace_back(Be32(&table[i * 28 + 20]), Be32(&table[i * 28 + 24]));
    }
    return true;
}

bool IsFarc(const fs::path& p) {
    auto ext = p.extension().string();
    std::ranges::transform(ext, ext.begin(), [](char c) { return char(std::tolower(c)); });
    return ext == ".farc";
}

struct Entry {
    u64 perm_hash{};
    u64 perm_idx{};
    u64 pgm{};
    Shader::HwStage hw{};
    Shader::SwStage sw{};
    bool stale{};
    Shader::StageSpecialization spec{};
    std::vector<u32> flat; // the flattened user data saved with the entry
};

// The parts of a meta the refresh uses. The layout is RegisterShaderMeta's: versions, perm hash
// and index, the specialization, then the info (InfoPersistent, flattened user data, SRT walker).
// The walker isn't read: translation makes it again.
bool ReadEntry(std::vector<u8>&& data, Entry& e) {
    Serialization::Archive ar{std::move(data)};
    Serialization::Reader rd{ar};
    u32 meta_version{};
    u32 binary_version{};
    size_t perm_idx{};
    rd.Read(meta_version);
    rd.Read(binary_version);
    rd.Read(e.perm_hash);
    rd.Read(perm_idx);
    e.perm_idx = perm_idx;
    e.stale = binary_version != Lbp3ShaderBinaryVersion();
    e.spec.Deserialize(ar);
    Shader::InfoPersistent persistent{};
    rd.Read(&persistent, sizeof(persistent));
    e.pgm = persistent.pgm_hash;
    e.hw = persistent.hw_stage;
    e.sw = persistent.sw_stage;
    decltype(Shader::Info::flattened_ud_buf) flat{};
    rd.Read(flat);
    e.flat.assign(flat.begin(), flat.end());
    return true;
}

// The hash the game files know a shader by: the rescaled shaders' cache names are salted for
// the render size (common/lbp3_res.h).
u64 CodeHash(u64 pgm) {
    u64 original = pgm;
    return Lbp3Res::IsListed(pgm, &original, Lbp3Res::Current()) ? original : pgm;
}

// Whether translating this shader now would rescale it the way its entry was made. The 1440p
// rescale (common/lbp3_res.h) changes a listed shader's code whenever it's on, whatever the
// cache entry's name; in the shared cache the scaled ones are under a salted hash for their
// render size and the unscaled ones (made at 1080p) under the original hash, and in a separate
// cache (LBP3_RES_CACHE=separate) every entry was made scaled. An entry this can't redo exactly
// stays stale.
bool RescaleMatches(u64 pgm) {
    u64 original = pgm;
    if (!Lbp3Res::IsListed(pgm, &original, Lbp3Res::Current())) {
        return true; // not a rescaled shader (or salted for another size: its code isn't found)
    }
    const bool salted = original != pgm;
    const bool was_scaled = salted || (Lbp3Res::ShadersOn() && Lbp3Res::SeparateCache());
    return was_scaled == Lbp3Res::ShadersOn();
}

bool OtherStage(Shader::SwStage sw) {
    return sw != Shader::SwStage::Vertex && sw != Shader::SwStage::Fragment &&
           sw != Shader::SwStage::Compute;
}

} // namespace

std::unordered_map<u64, std::vector<u32>> FindShaderCode(const std::vector<fs::path>& roots,
                                                         const std::unordered_set<u64>& wanted) {
    std::vector<GameFile> files;
    std::error_code ec;
    for (const auto& root : roots) {
        if (!fs::is_directory(root, ec)) {
            continue;
        }
        if (fs::is_regular_file(root / "eboot.bin", ec)) {
            files.push_back({root / "eboot.bin", false, {}});
        }
        for (const auto& it : fs::directory_iterator(root, ec)) {
            if (it.is_regular_file(ec) && IsFarc(it.path())) {
                files.push_back({it.path(), true, {}});
            }
        }
        if (fs::is_directory(root / "gamedata", ec)) {
            for (const auto& it : fs::recursive_directory_iterator(root / "gamedata", ec)) {
                if (it.is_regular_file(ec) && IsFarc(it.path())) {
                    files.push_back({it.path(), true, {}});
                }
            }
        }
    }

    // Work items: a run of entries of one archive, or a whole raw file.
    struct Task {
        size_t file;
        size_t first;
        size_t last;
    };
    std::vector<Task> tasks;
    for (size_t f = 0; f < files.size(); ++f) {
        if (!files[f].farc) {
            tasks.push_back({f, 0, 0});
            continue;
        }
        if (!ReadFarcTable(files[f])) {
            continue;
        }
        constexpr size_t kRun = 256;
        for (size_t i = 0; i < files[f].entries.size(); i += kRun) {
            tasks.push_back({f, i, std::min(i + kRun, files[f].entries.size())});
        }
    }

    std::unordered_map<u64, std::vector<u32>> found;
    std::mutex found_mutex;
    std::atomic<size_t> next{0};
    const auto worker = [&] {
        std::unordered_map<u64, std::vector<u32>> mine;
        std::vector<u8> raw;
        std::vector<u8> unpacked;
        size_t open_file = SIZE_MAX;
        std::ifstream in;
        for (size_t t; (t = next.fetch_add(1)) < tasks.size();) {
            const auto& task = tasks[t];
            const auto& file = files[task.file];
            if (open_file != task.file) {
                in = std::ifstream(file.path, std::ios::binary);
                open_file = task.file;
            }
            if (!in) {
                continue;
            }
            if (!file.farc) {
                in.seekg(0, std::ios::end);
                raw.resize(size_t(in.tellg()));
                in.seekg(0);
                in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
                CollectShaders(raw, wanted, mine);
                continue;
            }
            for (size_t i = task.first; i < task.last; ++i) {
                const auto [offset, size] = file.entries[i];
                if (size < 8) {
                    continue;
                }
                // Shaders are in the materials (GMTb) and in the shader containers, which are
                // stored with no resource header, the chunk table first (00 01).
                u8 magic[4];
                in.seekg(offset);
                in.read(reinterpret_cast<char*>(magic), 4);
                if (!in || (std::memcmp(magic, "GMTb", 4) != 0 && Be16(magic) != 1)) {
                    in.clear();
                    continue;
                }
                raw.resize(size);
                in.seekg(offset);
                in.read(reinterpret_cast<char*>(raw.data()), size);
                if (!in) {
                    in.clear();
                    continue;
                }
                if (Decompress(raw, unpacked)) {
                    CollectShaders(unpacked, wanted, mine);
                } else {
                    CollectShaders(raw, wanted, mine);
                }
            }
        }
        std::scoped_lock lock{found_mutex};
        for (auto& [hash, code] : mine) {
            found.try_emplace(hash, std::move(code));
        }
    };
    const u32 threads = std::clamp(std::thread::hardware_concurrency(), 2u, 17u) - 1;
    {
        std::vector<std::jthread> pool;
        for (u32 i = 0; i < threads; ++i) {
            pool.emplace_back(worker);
        }
    }
    return found;
}

Result Run(const Shader::Profile& profile, const std::vector<fs::path>& roots) {
    Result r;
    if (const char* env = std::getenv("LBP3_SHADER_REFRESH"); env && std::string_view{env} == "0") {
        r.skipped = "off (LBP3_SHADER_REFRESH=0)";
        return r;
    }
    auto& db = Storage::DataBase::Instance();
    const fs::path folder = db.IsOpened() ? db.FolderPath() : fs::path{};
    if (folder.empty()) {
        r.skipped = "the shader cache isn't a folder";
        return r;
    }

    std::vector<std::unique_ptr<Entry>> entries;
    db.ForEachBlob(Storage::BlobType::ShaderMeta, [&](std::vector<u8>&& data) {
        ++r.metas;
        if (data.size() < 24) {
            return;
        }
        const bool current_layout = Le<u32>(data.data()) == Lbp3ShaderMetaVersion();
        const bool current_binary = Le<u32>(data.data() + 4) == Lbp3ShaderBinaryVersion();
        if (!current_layout || !current_binary) {
            ++r.stale;
        }
        if (!current_layout) {
            ++r.unreadable;
            return;
        }
        auto e = std::make_unique<Entry>();
        if (ReadEntry(std::move(data), *e)) {
            entries.push_back(std::move(e));
        }
    });
    if (r.stale == 0) {
        return r;
    }
    // A refresh that started for this translator and never finished (the game was closed or
    // crashed while it ran) isn't tried again; a later update's translator tries afresh.
    std::error_code ec;
    const fs::path marker = folder / "lbp3_refresh.started";
    if (fs::exists(marker, ec)) {
        u32 version = 0;
        std::ifstream(marker) >> version;
        if (version == Lbp3ShaderBinaryVersion()) {
            r.skipped = "an earlier refresh didn't finish (delete lbp3_refresh.started to try again)";
            return r;
        }
        fs::remove(marker, ec);
    }

    // What the preload would do with a refreshed entry: a shader's entry whose draw state equals
    // a current entry's at another index is skipped as a conflict (LoadPipelineStage), so there
    // is no point redoing it. The comparison is StageSpecialization's own, which needs an info.
    static const Shader::Info compare_info{};
    std::unordered_map<u64, std::vector<const Entry*>> current_by_shader;
    for (auto& e : entries) {
        e->spec.info = &compare_info;
        if (!e->stale) {
            current_by_shader[e->pgm].push_back(e.get());
        }
    }
    std::vector<Entry*> todo;
    std::unordered_set<u64> wanted;
    for (auto& e : entries) {
        if (!e->stale) {
            continue;
        }
        if (OtherStage(e->sw)) {
            ++r.other_stage;
            continue;
        }
        if (!RescaleMatches(e->pgm)) {
            ++r.other_rescale;
            continue;
        }
        const auto it = current_by_shader.find(e->pgm);
        if (it != current_by_shader.end() &&
            std::ranges::any_of(it->second, [&](const Entry* c) { return c->spec == e->spec; })) {
            ++r.duplicate;
            continue;
        }
        todo.push_back(e.get());
        wanted.insert(CodeHash(e->pgm));
    }
    if (todo.empty()) {
        return r;
    }

    const auto find_start = std::chrono::steady_clock::now();
    const auto code = FindShaderCode(roots, wanted);
    r.find_seconds = SecondsSince(find_start);

    // The translator's version first, then a note for whoever finds the file.
    std::ofstream(marker) << Lbp3ShaderBinaryVersion()
                          << "\nLBP3 Recompiled: a shader refresh for this shader version is "
                             "running. If this file is still here, it didn't finish and isn't "
                             "tried again for this version.\n";
    const auto translate_start = std::chrono::steady_clock::now();
    Lbp3Boot::Enter(Lbp3Boot::kRefreshing, u32(todo.size()));
    for (Entry* e : todo) {
        Lbp3Boot::Step();
        const auto found = code.find(CodeHash(e->pgm));
        if (found == code.end()) {
            ++r.no_code;
            continue;
        }
        const std::span<const u32> words{found->second};
        std::array<u32, Shader::ShaderParams::NumShaderUserData> user_data{};
        std::copy_n(e->flat.begin(), std::min(e->flat.size(), user_data.size()),
                    user_data.begin());
        const Shader::ShaderParams params{.user_data = user_data, .code = words, .hash = e->pgm};
        Shader::Info info(e->hw, e->sw, params);

        // The vertex inputs' V#s: the meta keeps each one's number class and swizzle, which is
        // what translation takes from them.
        std::vector<AmdGpu::Buffer> attribs;
        for (const auto& a : e->spec.vs_attribs) {
            AmdGpu::Buffer b{};
            b.data_format = u32(AmdGpu::DataFormat::Format32_32_32_32);
            b.num_format = a.num_class == AmdGpu::NumberClass::Sint ? u32(AmdGpu::NumberFormat::Sint)
                           : a.num_class == AmdGpu::NumberClass::Uint
                               ? u32(AmdGpu::NumberFormat::Uint)
                               : u32(AmdGpu::NumberFormat::Float);
            b.dst_sel_x = u32(a.dst_select.r);
            b.dst_sel_y = u32(a.dst_select.g);
            b.dst_sel_z = u32(a.dst_select.b);
            b.dst_sel_w = u32(a.dst_select.a);
            attribs.push_back(b);
        }
        Shader::Lbp3SavedState::State saved{};
        saved.flat_buf = &e->flat;
        if (!e->spec.fetch_shader_data.Empty()) {
            saved.fetch = &e->spec.fetch_shader_data;
            saved.attribs = &attribs;
        }

        auto runtime_info = e->spec.runtime_info;
        auto binding = e->spec.start;
        Shader::Pools pools;
        Shader::Lbp3SavedState::g_state = &saved;
        const auto program = Shader::TranslateProgram(words, pools, info, runtime_info, profile);
        auto spv = Shader::Backend::SPIRV::EmitSPIRV(profile, runtime_info, program, binding);
        Shader::Lbp3SavedState::g_state = nullptr;
        if (info.translation_failed || spv.empty()) {
            ++r.failed;
            continue;
        }
        info.flattened_ud_buf.assign(e->flat.begin(), e->flat.end());
        RegisterShaderBinary(std::move(spv), e->pgm, e->perm_idx);
        RegisterShaderMeta(info, e->spec.fetch_shader_data, e->spec, e->perm_hash, e->perm_idx);
        ++r.refreshed;
    }
    db.WaitForWrites();
    r.translate_seconds = SecondsSince(translate_start);
    fs::remove(marker, ec);
    r.ran = true;
    return r;
}

void RunAndLog(const Shader::Profile& profile, const std::vector<fs::path>& roots) {
    const Result r = Run(profile, roots);
    if (!r.skipped.empty()) {
        std::fprintf(stderr, "[gpu] shader refresh: not run, %s (%u stale of %u entries)\n",
                     r.skipped.c_str(), r.stale, r.metas);
    } else if (r.stale) {
        std::fprintf(stderr,
                     "[gpu] shader refresh: %u of %u stale entries translated again from the game "
                     "files (%.1f s reading them, %.1f s translating); left stale: %u not in the "
                     "game files, %u current under another index, %u geometry or tessellation, %u "
                     "rescaled for another render size, %u older layout, %u failed\n",
                     r.refreshed, r.stale, r.find_seconds, r.translate_seconds, r.no_code,
                     r.duplicate, r.other_stage, r.other_rescale, r.unreadable, r.failed);
    }
}

} // namespace Vulkan::Lbp3ShaderRefresh
