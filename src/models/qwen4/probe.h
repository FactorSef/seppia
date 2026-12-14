#pragma once

#include "models/common/registry.h"

namespace seppia::models::qwen4 {

const Family& family() noexcept;
bool matches_moe_cache_model(const gguf::File* file, const ModelConfig& model) noexcept;

}
