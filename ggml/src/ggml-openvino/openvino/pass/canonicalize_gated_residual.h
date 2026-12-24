#pragma once

#include <openvino/pass/matcher_pass.hpp>

namespace ov::frontend::ggml::pass {

inline constexpr char gated_residual_read[] = "ggml_dsv4_hc_pre";

class CanonicalizeGatedResidual : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::frontend::ggml::pass::CanonicalizeGatedResidual")
    CanonicalizeGatedResidual();
};

}  // namespace ov::frontend::ggml::pass
