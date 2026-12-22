#include "tensor.hpp"
#include <algorithm>
#include <iostream>
#include <random>
using namespace tl;
// Four-quadrant XOR-like task, independent train/test seeds.
struct Batch{Tensor x;std::vector<size_t> y;};
Batch make(unsigned seed,size_t n){std::mt19937 g(seed);std::uniform_real_distribution<double>d(-1,1);Data x;std::vector<size_t>y;for(size_t i=0;i<n;++i){double a=d(g),b=d(g);x.push_back(a);x.push_back(b);y.push_back((a*b>0)?1:0);}return {Tensor({n,2},x),y};}
int main(){auto tr=make(2,256),te=make(3,512);auto w1=randn({2,16},4,true),b1=zeros({16},true),w2=randn({16,2},5,true),b2=zeros({2},true);for(auto p:{w1,w2}){auto d=p.data();for(auto&v:d)v*=.3;p.set_data(d);}Adam opt({w1,b1,w2,b2},.03);auto f=[&](const Tensor& x){return matmul(relu(matmul(x,w1)+b1),w2)+b2;};for(int epoch=0;epoch<=200;++epoch){opt.zero_grad();double l;{auto loss=cross_entropy(f(tr.x),tr.y);l=loss.data()[0];loss.backward();}opt.step();if(epoch%50==0)std::cout<<"epoch "<<epoch<<" train_loss "<<l<<'\n';}auto z=f(te.x);size_t hit=0;for(size_t i=0;i<te.y.size();++i)hit+=(size_t(z.data()[2*i+1]>z.data()[2*i])==te.y[i]);std::cout<<"test_accuracy "<<double(hit)/te.y.size()<<'\n';return hit>0.85*te.y.size()?0:1;}
