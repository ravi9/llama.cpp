#pragma once

#include <openvino/core/node_output.hpp>

namespace ov::frontend::ggml::op {

struct QsaRows {
    ov::Output<ov::Node> rows;
    ov::Output<ov::Node> count;
};

struct QsaSelection {
    QsaRows physical;
    ov::Output<ov::Node> blocks;
    ov::Output<ov::Node> tail;
    ov::Output<ov::Node> width;
};

QsaRows make_qsa_row_plan(const ov::Output<ov::Node> & blocks,
                          const ov::Output<ov::Node> & tail,
                          const ov::Output<ov::Node> & width,
                          int block_size);

QsaSelection get_qsa_selection(const ov::Output<ov::Node> & mask);

}  // namespace ov::frontend::ggml::op
