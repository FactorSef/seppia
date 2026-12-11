#include "models/common/probe_helpers.h"
#include "models/inkling2/probe.h"
#include "models/qwen35moe/probe.h"
#include "models/qwen4/probe.h"

namespace seppia::models {
namespace {

void standard_transformer_json(const JsonProbeView& view, ModelConfig& cfg) {
    finalize_standard_transformer(&view, cfg);
}

void standard_transformer_gguf(const gguf::File&, std::string_view, ModelConfig& cfg) {
    finalize_standard_transformer(nullptr, cfg);
}

}

std::span<const Family> families() noexcept {
    static const Family k_families[] = {
        inkling2::family(),
        qwen4::family(),
        qwen35moe::family(),
        Family{
            .id = ArchFamily::qwen3,
            .name = "qwen3",
            .matches_arch = +[](std::string_view s) noexcept { return s.find("qwen3") != std::string_view::npos; },
            .default_config = nullptr,
            .parse_json = &standard_transformer_json,
            .parse_gguf = &standard_transformer_gguf,
        },
        Family{
            .id = ArchFamily::llama,
            .name = "llama",
            .matches_arch = +[](std::string_view s) noexcept { return s.find("llama") != std::string_view::npos; },
            .default_config = nullptr,
            .parse_json = &standard_transformer_json,
            .parse_gguf = &standard_transformer_gguf,
        },
        Family{
            .id = ArchFamily::gemma,
            .name = "gemma",
            .matches_arch = +[](std::string_view s) noexcept { return s.find("gemma") != std::string_view::npos; },
            .default_config = nullptr,
            .parse_json = &standard_transformer_json,
            .parse_gguf = &standard_transformer_gguf,
        },
        Family{
            .id = ArchFamily::deepseek,
            .name = "deepseek",
            .matches_arch = +[](std::string_view s) noexcept { return s.find("deepseek") != std::string_view::npos; },
            .default_config = nullptr,
            .parse_json = &standard_transformer_json,
            .parse_gguf = &standard_transformer_gguf,
        },
    };
    return k_families;
}

}
