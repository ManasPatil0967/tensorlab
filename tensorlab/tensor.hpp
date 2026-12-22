#pragma once
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>
namespace tl {
using Shape=std::vector<size_t>;
using Data=std::vector<double>;
struct Node;
// Owning contiguous float64 tensors. Copies share immutable forward values.
// Optimizers may update leaf values only BETWEEN forward/backward iterations.
class Tensor {
  std::shared_ptr<Node> p_;
public:
  explicit Tensor(std::shared_ptr<Node> p);
  Tensor(Shape shape, Data data, bool requires_grad=false);
  const Shape& shape() const;
  const Data& data() const;
  const Data& grad() const;
  bool requires_grad() const;
  bool is_leaf() const;
  size_t size() const;
  void backward(); // scalar loss only; accumulates LEAF gradients
  void zero_grad();
  void set_data(Data value); // leaf only, no live graph when used
  const std::shared_ptr<Node>& node() const {return p_;}
};
size_t numel(const Shape& shape);
Shape strides(const Shape& shape);
Tensor zeros(const Shape& shape,bool grad=false);
Tensor randn(const Shape& shape,unsigned seed,bool grad=false);
Tensor operator+(const Tensor& a,const Tensor& b);
Tensor operator*(const Tensor& a,const Tensor& b);
Tensor reshape(const Tensor& a,const Shape& shape);
Tensor sum(const Tensor& a);
Tensor mean(const Tensor& a);
Tensor relu(const Tensor& a);
Tensor matmul(const Tensor& a,const Tensor& b);
Tensor cross_entropy(const Tensor& logits,const std::vector<size_t>& labels);
// NCHW, OIHW; valid cross-correlation; stride 1, no padding or bias.
Tensor conv2d(const Tensor& x,const Tensor& w);
class SGD {
  std::vector<Tensor> p_; double lr_;
public:
  SGD(std::vector<Tensor> params,double lr);
  void step(); void zero_grad();
};
class Adam {
  std::vector<Tensor> p_; std::vector<Data> m_,v_;
  double lr_,b1_,b2_,eps_; size_t t_=0;
public:
  Adam(std::vector<Tensor> params,double lr=.001,double b1=.9,double b2=.999,double eps=1e-8);
  void step(); void zero_grad();
};
}
