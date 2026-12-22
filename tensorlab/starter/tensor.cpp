#include "tensor.hpp"
#include <stdexcept>
#include <utility>
namespace tl {
// Stage 1: design Node storage, checked shapes and ownership.
struct Node {};
[[noreturn]] static void todo(){throw std::logic_error("TODO: implement this TensorLab function");}
size_t numel(const Shape&){todo();}
Shape strides(const Shape&){todo();}
Tensor::Tensor(std::shared_ptr<Node> p):p_(std::move(p)){}
Tensor::Tensor(Shape,Data,bool){todo();}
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
