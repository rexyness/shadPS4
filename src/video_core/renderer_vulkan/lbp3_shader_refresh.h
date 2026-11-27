// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

// LBP3 Recompiled: the shader refresh after an update.
//
// An update that changes shader translation bumps the cache's binary version, and every entry
// written before it goes stale: the boot preload skips it, so each place the player had already
// visited freezes again on the next visit while the driver builds its pipelines once more. The
// refresh translates those stale entries again before the preload, from the game's own shader
// code (the player's game files) and the draw state the cache saved with each entry, and
// rewrites them under the same names. The preload then finds them current and builds their
// pipelines at boot, as for any cached pipeline.
//
// Only what can be redone exactly is refreshed: vertex, pixel and compute shaders whose
// metadata layout is unchanged (only the binary version differs), whose code is found in the
// game files, whose saved draw state doesn't duplicate a current entry of the same shader (the
// preload would skip it as a conflict), and, for the rescaled shaders (common/lbp3_res.h), made
// at the current render size and rescale setting. Everything else stays stale, as before.
//
// LBP3_SHADER_REFRESH=0 turns it off. A refresh that started and never finished (the game was
// closed or crashed) leaves lbp3_refresh.started in the cache folder, holding the binary version
// it ran for; it isn't tried again for that version, and a later version tries afresh.

#include <filesystem>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/types.h"

namespace Shader {
struct Profile;
}

namespace Vulkan::Lbp3ShaderRefresh {

struct Result {
    bool ran{};          // false: nothing was stale, or it was skipped (see skipped)
    std::string skipped; // why it didn't run, when it didn't
    u32 metas{};         // shader entries in the cache
    u32 stale{};         // of them written by an older translator
    u32 unreadable{};    // stale with an older metadata layout: can't be redone
    u32 refreshed{};     // translated again and rewritten
    u32 no_code{};       // the shader's code isn't in the game files
    u32 duplicate{};     // the same draw state is already current under another index
    u32 other_stage{};   // geometry or tessellation: not redone
    u32 other_rescale{}; // a rescaled shader made for another render size or rescale setting
    u32 failed{};        // translation reported a failure; left stale
    double find_seconds{};      // reading the game files
    double translate_seconds{}; // translating and queueing the writes
};

// Refreshes the stale entries of the open shader cache (Storage::DataBase), translating with
// `profile`, the running GPU's. Call it before the cache is read for the preload.
Result Run(const Shader::Profile& profile, const std::vector<std::filesystem::path>& roots);

// Run(), then one "[gpu] shader refresh: ..." line on stderr when there was anything stale.
void RunAndLog(const Shader::Profile& profile, const std::vector<std::filesystem::path>& roots);

// The PS4 code of the shaders whose hashes are in `wanted`, read from the game files under
// `roots` (each root's *.farc and gamedata\**\*.farc, and its eboot.bin), as code words.
std::unordered_map<u64, std::vector<u32>> FindShaderCode(
    const std::vector<std::filesystem::path>& roots, const std::unordered_set<u64>& wanted);

} // namespace Vulkan::Lbp3ShaderRefresh
