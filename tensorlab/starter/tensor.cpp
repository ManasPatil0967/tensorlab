#include "tensor.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stddef.h>
#include <stdexcept>
#include <utility>
#include <numeric>
#include <limits>
#include <math.h>
namespace tl {
// Stage 1: design Node storage, checked shapes and ownership.
struct Node {};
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
    
}
Tensor::Tensor(Shape,Data,bool) {
    
}
const Shape& Tensor::shape()const{todo();}
const Data& Tensor::data()const{todo();}
const Data& Tensor::grad()const{todo();}
bool Tensor::requires_grad()const{todo();}
bool Tensor::is_leaf()const{todo();}
size_t Tensor::size()const{todo();}
void Tensor::zero_grad(){todo();}
void Tensor::set_data(Data){todo();}
Tensor zeros(const Shape&,bool){todo();}
Tensor randn(const Shape&,unsigned,bool){todo();}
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
