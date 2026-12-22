#include "tensor.hpp"
#include <iomanip>
#include <iostream>
using namespace tl;
void print(const char* key,const Data&d){std::cout<<key;for(double v:d)std::cout<<','<<std::setprecision(17)<<v;std::cout<<'\n';}
int main(){Tensor a({2,3},{1,2,3,4,5,6},true),w({3,2},{.2,-.3,.4,.1,-.5,.7},true),b({2},{.1,-.2},true);auto logits=matmul(a,w)+b;auto loss=cross_entropy(logits,{0,1});loss.backward();print("logits",logits.data());print("loss",loss.data());print("a_grad",a.grad());print("w_grad",w.grad());print("b_grad",b.grad());Tensor x({1,1,3,3},{1,2,3,4,5,6,7,8,9},true),k({1,1,2,2},{1,0,0,1},true);auto c=conv2d(x,k);sum(c).backward();print("conv",c.data());print("x_grad",x.grad());print("k_grad",k.grad());}
