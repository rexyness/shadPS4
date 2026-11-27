// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

// LBP3 Recompiled: translate a shader from its saved draw state instead of live game memory.
// During a draw, translation reads three things through pointers in the shader's user data: the
// fetch shader, the vertex inputs' V#s, and the tables the SRT walker flattens. The shader cache's
// metadata keeps what translation takes from them (the parsed fetch shader, each vertex input's
// number class and swizzle, the flattened user data), so a shader the cache knows can be
// translated again with no game running: the refresh after a translator update
// (video_core/renderer_vulkan/lbp3_shader_refresh.h). Null, the default, changes nothing.

#include <vector>

#include "shader_recompiler/frontend/fetch_shader.h"
#include "video_core/amdgpu/resource.h"

namespace Shader::Lbp3SavedState {

struct State {
    const std::vector<u32>* flat_buf = nullptr;           // instead of running the SRT walker
    const Gcn::FetchShaderData* fetch = nullptr;          // instead of parsing the fetch shader
    const std::vector<AmdGpu::Buffer>* attribs = nullptr; // one per fetch attribute, for its V#
};

// Set by the translating thread around one translation, null otherwise.
extern thread_local const State* g_state;

} // namespace Shader::Lbp3SavedState
