// Fixed, small experiment. Compare the same scope across commits.
#include "tensor.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace tl;
using Clock=std::chrono::steady_clock;
static void compare(const Data& actual, const Data& expected) {
    if(actual.size()!=expected.size()) throw std::runtime_error("wrong length");
    for(size_t i=0;i<actual.size();++i)
        if(!std::isfinite(actual[i]) || std::abs(actual[i]-expected[i])>1e-9*(1+std::abs(expected[i])))
            throw std::runtime_error("mismatch at index "+std::to_string(i));
}
int main() {
  try {
    constexpr size_t M=128,K=129,N=127;
    Tensor a=randn({M,K},11),b=randn({K,N},12);
    Tensor x(a.shape(),a.data(),true),w(b.shape(),b.data(),true);
    // Independent scalar check for the output and the VJP of a sum.
    Data ref(M*N),dx(M*K),dw(K*N);
    for(size_t i=0;i<M;++i) for(size_t j=0;j<N;++j) for(size_t k=0;k<K;++k){
        ref[i*N+j]+=a.data()[i*K+k]*b.data()[k*N+j];
        dx[i*K+k]+=b.data()[k*N+j];
        dw[k*N+j]+=a.data()[i*K+k];
    }
    Data times[3];
    const char* names[]={"plain","record","backward_sum"};
    std::cout<<"M=128 K=129 N=127 | milliseconds | one warm-up then nine samples\n";
    for(int rep=0;rep<=9;++rep){
        for(int j=0;j<3;++j){
            int mode=(rep+j)%3;
            auto start=Clock::now(),end=start;
            if(mode<2) {
                start=Clock::now();
                auto c=mode==0?matmul(a,b):matmul(x,w);
                end=Clock::now();
                if(c.shape()!=Shape{M,N} || c.requires_grad()!=(mode==1))
                    throw std::runtime_error("wrong shape or tracking flag");
                compare(c.data(),ref);
            } else {
                x.zero_grad(); w.zero_grad();
                auto loss=sum(matmul(x,w));
                start=Clock::now();
                loss.backward();
                end=Clock::now();
                compare(x.grad(),dx); compare(w.grad(),dw);
            }
            if(rep) {
                double ms=std::chrono::duration<double,std::milli>(end-start).count();
                times[mode].push_back(ms);
                std::cout<<names[mode]<<",sample,"<<ms<<'\n';
            }
        }
    }
    for(int i=0;i<3;++i){
        auto& v=times[i]; std::sort(v.begin(),v.end());
        std::cout<<names[i]<<",median_ms,"<<v[4]<<",IQR_ms,"<<v[6]-v[2];
        if(i<2 && v[4]>0) std::cout<<",effective_GFLOPs,"<<2.*M*K*N/(v[4]*1e6);
        std::cout<<'\n';
    }
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
