#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using context_ptr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using buffer_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using allocator_ptr = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;

struct test_graph {
    context_ptr ctx{ggml_init({16*1024*1024, nullptr, true}), ggml_free};
    buffer_ptr buffer{nullptr, ggml_backend_buffer_free};
    ggml_backend_t backend;

    explicit test_graph(ggml_backend_t backend) : backend(backend) {
        if (!ctx) { throw std::runtime_error("Context allocation failed"); }
    }

    ggml_cgraph * build(ggml_tensor * output) {
        auto graph = ggml_new_graph_custom(ctx.get(), 128, false);
        ggml_build_forward_expand(graph, output);
        return graph;
    }

    void allocate() {
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        if (!buffer) { throw std::runtime_error("Backend allocation failed"); }
    }

    void compute(ggml_cgraph * graph) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            if (!ggml_backend_supports_op(backend, ggml_graph_node(graph, i))) {
                throw std::runtime_error(std::string("Unsupported operation: ") +
                                         ggml_op_name(ggml_graph_node(graph, i)->op));
            }
        }
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Graph execution failed");
        }
    }
};

std::vector<float> pattern(size_t n, unsigned seed) {
    std::vector<float> result(n);
    for (size_t i = 0; i < n; ++i) {
        result[i] = float(int((uint32_t(i) + seed)*2654435761u % 2001) - 1000)/997.0f;
    }
    return result;
}

void upload(ggml_tensor * tensor, std::vector<float> & values) {
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> data(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            data[i] = ggml_fp32_to_fp16(values[i]);
            values[i] = ggml_fp16_to_fp32(data[i]);
        }
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    } else {
        std::vector<ggml_bf16_t> data(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            data[i] = ggml_fp32_to_bf16(values[i]);
            values[i] = ggml_bf16_to_fp32(data[i]);
        }
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    }
}

void compare(ggml_tensor * output, const std::vector<double> & expected, double atol, double rtol) {
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size()*sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > atol + rtol*std::abs(expected[i])) {
            throw std::runtime_error("Mismatch at " + std::to_string(i) + ": got " +
                                     std::to_string(actual[i]) + ", expected " + std::to_string(expected[i]));
        }
    }
}

void sparse_case(ggml_backend_t backend, ggml_type type, int d, int s, int block_size, int mode) {
    test_graph g(backend);
    const int n = (s + block_size - 1)/block_size;
    auto q = ggml_new_tensor_4d(g.ctx.get(), GGML_TYPE_F32, d, s, 2, 2);
    auto k = ggml_new_tensor_4d(g.ctx.get(), type, d, s, 2, 2);
    auto v = ggml_new_tensor_4d(g.ctx.get(), type, d, s, 2, 2);
    auto mask = ggml_new_tensor_4d(g.ctx.get(), GGML_TYPE_I32, n, n, 2, 2);
    auto valid = ggml_new_tensor_1d(g.ctx.get(), GGML_TYPE_I32, s);
    const float scale = 1.0f/std::sqrt(float(d));
    auto out = ggml_block_sparse_attn(g.ctx.get(), q, k, v, mask, valid, block_size, scale);
    auto graph = g.build(out);
    g.allocate();
    auto qv = pattern(ggml_nelements(q), 1), kv = pattern(ggml_nelements(k), 2), vv = pattern(ggml_nelements(v), 3);
    if (mode == 3) {
        for (auto & x : qv) { x *= 20.0f; }
        for (auto & x : kv) { x *= 20.0f; }
    }
    upload(q, qv); upload(k, kv); upload(v, vv);
    std::vector<int32_t> masks(ggml_nelements(mask)), live(s);
    for (int h = 0; h < 4; ++h) for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) {
        masks[(h*n + i)*n + j] = mode == 0 || mode == 3 ||
                                 (mode == 1 && (i + h)%3 && (i + 2*j + h)%3 == 0);
    }
    for (int i = 0; i < s; ++i) { live[i] = mode == 0 || mode == 3 || i%7 != 0; }
    ggml_backend_tensor_set(mask, masks.data(), 0, ggml_nbytes(mask));
    ggml_backend_tensor_set(valid, live.data(), 0, ggml_nbytes(valid));
    g.compute(graph);

    // Independent dense FP64 softmax oracle, using the uploaded K/V rounding.
    std::vector<double> expected(ggml_nelements(out), 0.0), scores(s);
    for (int h = 0; h < 4; ++h) for (int i = 0; i < s; ++i) {
        if (!live[i]) { continue; }
        double maximum = -INFINITY;
        for (int j = 0; j < s; ++j) {
            scores[j] = -INFINITY;
            if (!live[j] || !masks[(h*n + i/block_size)*n + j/block_size]) { continue; }
            double dot = 0.0;
            for (int c = 0; c < d; ++c) { dot += double(qv[(h*s + i)*d + c])*kv[(h*s + j)*d + c]; }
            scores[j] = dot*scale;
            maximum = std::max(maximum, scores[j]);
        }
        if (!std::isfinite(maximum)) { continue; }
        double denominator = 0.0;
        for (auto & x : scores) { x = std::exp(x - maximum); denominator += x; }
        for (int c = 0; c < d; ++c) {
            double value = 0.0;
            for (int j = 0; j < s; ++j) { value += scores[j]*vv[(h*s + j)*d + c]; }
            expected[(h*s + i)*d + c] = value/denominator;
        }
    }
    compare(out, expected, mode == 3 ? 5e-4 : 2e-5, 2e-5);
}

void matmul_case(ggml_backend_t backend, int m, int n, int k, bool full_f32,
                 int ah = 1, int ab = 1, int rh = 1, int rb = 1, int padding = 0) {
    test_graph g(backend);
    const int stride = k + padding;
    auto storage = ggml_new_tensor_4d(g.ctx.get(), GGML_TYPE_F32, stride, m, ah, ab);
    auto a = ggml_view_4d(g.ctx.get(), storage, k, m, ah, ab,
                         storage->nb[1], storage->nb[2], storage->nb[3], 0);
    auto b = ggml_new_tensor_4d(g.ctx.get(), GGML_TYPE_F32, k, n, ah*rh, ab*rb);
    auto out = ggml_mul_mat(g.ctx.get(), a, b);
    ggml_mul_mat_set_prec(out, full_f32 ? GGML_PREC_F32 : GGML_PREC_DEFAULT);
    auto graph = g.build(out);
    g.allocate();
    auto av = pattern(ggml_nelements(storage), 11), bv = pattern(ggml_nelements(b), 23);
    upload(storage, av); upload(b, bv);
    g.compute(graph);
    std::vector<double> expected(ggml_nelements(out));
    for (int batch = 0; batch < ab*rb; ++batch) for (int head = 0; head < ah*rh; ++head) {
        for (int col = 0; col < n; ++col) for (int row = 0; row < m; ++row) {
            double sum = 0;
            const int ai = ((batch/rb*ah + head/rh)*m + row)*stride;
            const int bi = ((batch*ah*rh + head)*n + col)*k;
            for (int j = 0; j < k; ++j) { sum += double(av[ai + j])*bv[bi + j]; }
            expected[((batch*ah*rh + head)*n + col)*m + row] = sum;
        }
    }
    compare(out, expected, full_f32 ? 3e-5 : 2e-2, full_f32 ? 2e-6 : 1e-3);
}

void slice_case(ggml_backend_t backend, int n) {
    test_graph g(backend);
    auto x = ggml_new_tensor_1d(g.ctx.get(), GGML_TYPE_F32, n);
    auto y = ggml_new_tensor_1d(g.ctx.get(), GGML_TYPE_F32, n);
    auto z = ggml_new_tensor_1d(g.ctx.get(), GGML_TYPE_F32, n);
    ggml_set_input(x); ggml_set_input(y); ggml_set_input(z);
    auto sum = ggml_add(g.ctx.get(), x, y);
    auto silu = ggml_silu(g.ctx.get(), sum);
    auto first = ggml_add(g.ctx.get(), silu, z);
    ggml_set_output(first);
    auto whole = g.build(first);
    const int split = ggml_graph_n_nodes(whole);
    auto last = ggml_add(g.ctx.get(), ggml_mul(g.ctx.get(), silu, z), sum);
    ggml_set_output(last);
    ggml_build_forward_expand(whole, last);
    auto left = ggml_graph_dup_range(g.ctx.get(), whole, 0, split);
    auto right = ggml_graph_dup_range(g.ctx.get(), whole, split, ggml_graph_n_nodes(whole));
    auto empty = ggml_graph_dup_range(g.ctx.get(), whole, split, split);
    if (ggml_graph_n_nodes(empty) != 0) { throw std::runtime_error("Nonempty empty slice"); }
    allocator_ptr allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free);
    if (!ggml_gallocr_alloc_graph(allocator.get(), whole)) { throw std::runtime_error("Graph allocation failed"); }
    auto xv = pattern(n, 5), yv = pattern(n, 6), zv = pattern(n, 7);
    upload(x, xv); upload(y, yv); upload(z, zv);
    g.compute(left);
    std::vector<double> expected_first(n), expected_last(n);
    for (int i = 0; i < n; ++i) {
        const float a = xv[i] + yv[i];
        expected_first[i] = a/(1.0 + std::exp(-double(a))) + zv[i];
        zv[i] *= 2.0f;
        expected_last[i] = a/(1.0 + std::exp(-double(a)))*zv[i] + a;
    }
    // Simulate the CPU mask upload between routing and attention. Intermediates
    // used by both slices must survive allocation reuse and backend fusion.
    upload(z, zv);
    g.compute(right);
    compare(first, expected_first, 2e-5, 2e-5);
    compare(last, expected_last, 2e-5, 2e-5);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) { std::fprintf(stderr, "Usage: %s CPU|MTL0\n", argv[0]); return 1; }
    ggml_backend_load_all();
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
        ggml_backend_init_by_name(argv[1], nullptr), ggml_backend_free);
    if (!backend) { std::fprintf(stderr, "Backend %s unavailable\n", argv[1]); return 77; }
    if (ggml_backend_is_cpu(backend.get())) { ggml_backend_cpu_set_n_threads(backend.get(), 4); }
    try {
        int sparse = 0, matmul = 0, slices = 0;
        for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
            for (int d : {32, 64, 128, 256}) for (int mode : {0, 1, 2}) {
                sparse_case(backend.get(), type, d, 37, 16, mode); ++sparse;
                sparse_case(backend.get(), type, d, 257, 128, mode); ++sparse;
            }
            sparse_case(backend.get(), type, 128, 1, 128, 0); ++sparse;
            sparse_case(backend.get(), type, 128, 1, 128, 1); ++sparse;
            sparse_case(backend.get(), type, 128, 37, 16, 3); ++sparse;
        }
        for (bool full_f32 : {false, true}) {
            matmul_case(backend.get(), 64, 32, 128, full_f32); ++matmul;
            matmul_case(backend.get(), 65, 33, 95, full_f32); ++matmul;
            matmul_case(backend.get(), 71, 37, 127, full_f32, 2, 2, 2, 1, 17); ++matmul;
            matmul_case(backend.get(), 128, 135, 128, full_f32, 1, 1, 1, 2); ++matmul;
            matmul_case(backend.get(), 23, 8, 128, full_f32); ++matmul;
            matmul_case(backend.get(), 23, 1, 32, full_f32); ++matmul;
        }
        for (int n : {129, 1024}) { slice_case(backend.get(), n); ++slices; }
        std::printf("%s: %d sparse attention, %d matmul precision, %d graph slice cases passed\n",
                    ggml_backend_name(backend.get()), sparse, matmul, slices);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s: %s\n", ggml_backend_name(backend.get()), e.what());
        return 1;
    }
    return 0;
}
