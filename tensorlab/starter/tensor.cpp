#include "tensor.hpp"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <memory>
#include <numeric>
#include <stddef.h>
#include <stdexcept>
#include <utility>
#include <limits>
#include <math.h>
#include <vector>
#include <random>

namespace tl {
// Stage 1: design Node storage, checked shapes and ownership.
struct Node {
    Shape shape;
    Data data;
    Data grad;
    bool requires_grad;
};

[[noreturn]] static void todo(){throw std::logic_error("TODO: implement this TensorLab function");}

// 01, 02
size_t numel(const Shape& arr){
    size_t M = std::numeric_limits<size_t>::max();
    size_t n = 1;
    for (size_t i = 0; i < arr.size(); i++) {
        if (arr[i] == 0) {
            throw std::invalid_argument("Invalid Dimension. Division by zero!");
        }
        if (n > M/arr[i]) {
            throw std::overflow_error("Integer Overflow!");
        }
        n *= arr[i];
    }
    return n;
}

// 03
Shape strides(const Shape& arr){
    Shape strides_arr(arr.size(), 1);
    size_t arr_size = arr.size(); 
    numel(arr);
    for(size_t i = 1; i < arr_size; i++) {
        strides_arr[arr_size - i - 1] = strides_arr[arr_size - i] * arr[arr_size - i];
    }
    return strides_arr;
}

// 04
Tensor::Tensor(std::shared_ptr<Node> p):p_(std::move(p)){
    if(!p_) {
        throw std::invalid_argument("Null Node");
    }
}

Tensor::Tensor(Shape _shape, Data _data, bool _requires_grad) : p_(std::make_shared<Node>()) {
    if (numel(_shape)!= _data.size()) {
        throw std::invalid_argument("Invalid Size of shape");
    }
    p_->shape = std::move(_shape);
    p_->data = std::move(_data);
    p_->requires_grad = _requires_grad;
    if(_requires_grad) {
        p_->grad.assign(p_->data.size(), 0);
    }
}

const Shape& Tensor::shape() const {
    return p_->shape;
}

const Data& Tensor::data() const {
    return p_->data;
}

const Data& Tensor::grad() const {
    return p_->grad;
}

bool Tensor::requires_grad() const {
    return p_->requires_grad;
}

bool Tensor::is_leaf() const {
    return true;
}

size_t Tensor::size() const {
    return p_->data.size();
}

void Tensor::zero_grad() {
    if(!p_->requires_grad && p_->grad.size()) {
        throw std::invalid_argument("Constant, no gradient needed");
    }
    if(p_->requires_grad && p_->grad.size() == 0) {
        throw std::invalid_argument("Allocated, gradient needed");
    }
    std::fill(p_->grad.begin(), p_->grad.end(), 0.0);
}

void Tensor::set_data(Data d) {
    if(!is_leaf()) {
        throw std::invalid_argument("Not a leaf, cannot set data");
    }
    if(size() != d.size()) {
        throw std::invalid_argument("Invalid size, cannot set data");
    }
    p_->data = std::move(d);
}

Tensor zeros(const Shape& shape, bool requires_grad) {
    return Tensor(shape, Data(numel(shape), 0), requires_grad);
}

Tensor randn(const Shape& shape, unsigned seed, bool requires_grad) {
    Data d(numel(shape));
    std::mt19937 generator(seed);
    std::normal_distribution<double> distribution(0.0, 1.0);
    for (auto& x : d) {
        x = distribution(generator);
    }
    return Tensor(shape, d, requires_grad);
}

// Stage 2: elementwise broadcasting, reductions and GEMM.
static Shape broadcast(const Shape& a, const Shape& b) {
    const size_t rank = std::max(a.size(), b.size());
    Shape output(rank, 1);
    size_t dim_a, dim_b;
    for (size_t i = 0; i < rank; i++) {
        dim_a = i < a.size() ? a[a.size() - 1 - i] : 1;
        dim_b = i < b.size() ? b[b.size() - 1 - i] : 1;
        if(dim_a != dim_b && dim_a != 1 && dim_b != 1) {
            throw std::invalid_argument("Broadcast not possible! Dimension mismatch\n");
        }
        output[rank - i - 1] = std::max(dim_a, dim_b);
    }
    return output;
}

static std::vector<size_t> mapping(
    const Shape& output_shape,
    const Shape& input_shape
) {
    std::vector<size_t> output_arr(numel(output_shape));
    auto output_strides = strides(output_shape);
    auto input_strides = strides(input_shape);
    const size_t offset = output_shape.size() - input_shape.size();
    for (size_t k = 0; k < output_arr.size(); k++) {
            size_t input_index = 0;
            for (size_t j = 0; j < input_shape.size(); j++) {
                auto coordinate = 
                    input_shape[j] != 1 
                    ? (k / output_strides[j + offset]) % output_shape[j + offset] 
                    : 0;
                input_index += coordinate * input_strides[j];
            }
        output_arr[k] = input_index;
    }
    return output_arr;
}

static Tensor binary(const Tensor& a, const Tensor& b, bool op) {
    const auto& shape_a = a.shape();
    const auto& shape_b = b.shape();
    const auto& data_a = a.data();
    const auto& data_b = b.data();
    const auto requires_grad = a.requires_grad() || b.requires_grad();
    Shape opped = broadcast(shape_a, shape_b);
    Data opped_data(numel(opped));
    auto mapped_1 = mapping(opped, shape_a);
    auto mapped_2 = mapping(opped, shape_b);
    for (size_t i = 0; i < opped_data.size(); i++) {
        opped_data[i] = op ? data_a[mapped_1[i]] * data_b[mapped_2[i]] : data_a[mapped_1[i]] + data_b[mapped_2[i]];
    }
    return Tensor(opped, std::move(opped_data), requires_grad);

}

Tensor operator+(const Tensor& addend_1, const Tensor& addend_2) {
    return binary(addend_1, addend_2, false);
}

Tensor operator*(const Tensor& multiplicand_1, const Tensor& multiplicand_2) {
    return binary(multiplicand_1, multiplicand_2, true);
}

Tensor reshape(const Tensor& input, const Shape& output_shape) {
    const auto& input_shape = input.shape();
    if (numel(input_shape) != numel(output_shape)) {
        throw std::invalid_argument("Output shape incompatible for reshape\n");
    }
    return Tensor(output_shape, input.data(), input.requires_grad());
}

Tensor sum(const Tensor& input) {
    const auto& data = input.data();
    double x = 0.0;
    for (auto i : data) {
        x += i;
    }
    return Tensor(Shape(0), 
            Data(1, x),
            input.requires_grad());
}

Tensor mean(const Tensor& input) {
    const auto& data = input.data();
    const auto& shape = input.shape();
    double x = 0.0;
    for (auto i : data) {
        x += i;
    }
    return Tensor(Shape(0), 
            Data(1, double(x / numel(shape))),
            input.requires_grad());
}

Tensor matmul(const Tensor& tensor_1, const Tensor& tensor_2) {
    if (tensor_1.shape().size() != 2 || 
            tensor_2.shape().size() != 2 
            ) {
        throw std::invalid_argument("Rank should be 2\n");
    }
    if (tensor_1.shape()[1]!=tensor_2.shape()[0]) {
        throw std::invalid_argument("Incompatible shapes\n");
    }
    Shape prod_shape{tensor_1.shape()[0],tensor_2.shape()[1]};
    Data output_data(numel(prod_shape));
    auto N = prod_shape[0], M = prod_shape[1], K = tensor_1.shape()[1];
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < M; j++) {
            double acc = 0;
            for (size_t k = 0; k < K; k++) {
                acc += tensor_1.data()[i*K+k] * tensor_2.data()[k*M+j];
                output_data[i * M + j] = acc;
            }
        }
    }
    return Tensor(prod_shape, output_data, tensor_1.requires_grad() || tensor_2.requires_grad());
}
// Stage 3: attach local VJPs to operators; topological reverse traversal.
void Tensor::backward(){todo();}
// Stage 4: layers and losses.
Tensor relu(const Tensor&){todo();}
Tensor cross_entropy(const Tensor&,const std::vector<size_t>&){todo();}
Tensor conv2d(const Tensor&,const Tensor&){todo();}
// Stage 5: optimizers and training.
SGD::SGD(std::vector<Tensor>,double){todo();}
void SGD::step(){todo();}
void SGD::zero_grad(){todo();}
Adam::Adam(std::vector<Tensor>,double,double,double,double){todo();}
void Adam::step(){todo();}
void Adam::zero_grad(){todo();}
}
