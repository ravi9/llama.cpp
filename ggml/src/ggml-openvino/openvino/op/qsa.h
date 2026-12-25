#pragma once

#include <openvino/core/node_output.hpp>

namespace ov::frontend::ggml::op {

struct QsaSelection {
    ov::Output<ov::Node> rows;
    ov::Output<ov::Node> count;
};

QsaSelection get_qsa_selection(const ov::Output<ov::Node> & mask);

}  // namespace ov::frontend::ggml::op
