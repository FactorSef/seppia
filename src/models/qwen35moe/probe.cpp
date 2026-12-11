#include "models/qwen35moe/probe.h"

#include "core/check.h"
#include "models/common/probe_helpers.h"

#include <cstdint>

namespace seppia::models::qwen35moe {
namespace {

bool matches_arch(std::string_view arch) noexcept {
    return arch == "qwen35moe";
}

void parse_gguf(const gguf::File& file, std::string_view prefix, ModelConfig& cfg) {
    const int nextn = gguf_int(file, prefix, "nextn_predict_layers", 0);
    SEPPIA_CHECK(nextn >= 0 && nextn < cfg.num_layers, "qwen35moe: invalid NextN layer count");
    cfg.num_layers -= nextn;
    cfg.full_attn_interval = gguf_int(file, prefix, "full_attention_interval", 4);
    cfg.shared_inter_size = gguf_int(file, prefix, "expert_shared_feed_forward_length", 0);
    cfg.gdn_k_heads = gguf_int(file, prefix, "ssm.group_count", 0);
    cfg.gdn_v_heads = gguf_int(file, prefix, "ssm.time_step_rank", 0);
    cfg.gdn_head_dim = gguf_int(file, prefix, "ssm.state_size", 0);
    cfg.gdn_conv_k = gguf_int(file, prefix, "ssm.conv_kernel", 0);
    const int inner = gguf_int(file, prefix, "ssm.inner_size", 0);
    SEPPIA_CHECK(cfg.full_attn_interval > 1 && cfg.full_attn_interval <= cfg.num_layers &&
                     cfg.gdn_v_heads > 0 && cfg.gdn_k_heads > 0 &&
                     cfg.gdn_v_heads % cfg.gdn_k_heads == 0 && cfg.gdn_head_dim > 0 &&
                     static_cast<int64_t>(cfg.gdn_v_heads) * cfg.gdn_head_dim == inner &&
                     cfg.gdn_conv_k >= 2 && cfg.gdn_conv_k <= 4 && cfg.shared_inter_size > 0 &&
                     cfg.head_dim == gguf_int(file, prefix, "attention.value_length", cfg.head_dim),
                 "qwen35moe: unsupported hybrid attention dimensions");
    finalize_standard_transformer(nullptr, cfg);
}

}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::qwen35moe,
        .name = "qwen35moe",
        .matches_arch = &matches_arch,
        .parse_gguf = &parse_gguf,
    };
    return k_family;
}

}
