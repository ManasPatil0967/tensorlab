#include "tensor.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <memory>
#include <stddef.h>
#include <stdexcept>
#include <utility>
#include <numeric>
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
Tensor operator+(const Tensor&,const Tensor&){todo();}
Tensor operator*(const Tensor&,const Tensor&){todo();}
Tensor reshape(const Tensor&,const Shape&){todo();}
Tensor sum(const Tensor&){todo();}
Tensor mean(const Tensor&){todo();}
Tensor matmul(const Tensor&,const Tensor&){todo();}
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
