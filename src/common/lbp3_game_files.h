// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

// LBP3 Recompiled: where the game's own files are (the dump's CUSA00473 folder and, when there
// is one, CUSA00473-patch), set by the runtime before the rasterizer is made. The shader refresh
// reads the PS4 shader code from them (video_core/renderer_vulkan/lbp3_shader_refresh.h).

#include <filesystem>
#include <vector>

namespace Lbp3GameFiles {

inline std::vector<std::filesystem::path>& Roots() {
    static std::vector<std::filesystem::path> roots;
    return roots;
}

} // namespace Lbp3GameFiles
