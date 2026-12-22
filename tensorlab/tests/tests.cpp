#include "tensor.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
using namespace tl;
void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
void near(double a,double b,double tol=1e-9){if(!std::isfinite(a)||!std::isfinite(b)||std::abs(a-b)>tol*(1+std::abs(b)))throw std::runtime_error("near: got "+std::to_string(a)+" expected "+std::to_string(b));}
void vec(const Data&a,const Data&b,double tol=1e-9){check(a.size()==b.size(),"data size");for(size_t i=0;i<a.size();++i)near(a[i],b[i],tol);}
template<class F>void rejects(F f){bool caught=false;try{f();}catch(const std::invalid_argument&){caught=true;}catch(const std::overflow_error&){caught=true;}check(caught,"expected rejection");}
void stage1(){check(numel({})==1&&numel({2,3,4})==24,"numel");check(strides({2,3,4})==Shape{12,4,1},"strides");rejects([]{numel({0});});rejects([]{numel({std::numeric_limits<size_t>::max(),2});});rejects([]{Tensor({2},{1});});Tensor a({2},{1,2},true);check(a.is_leaf()&&a.requires_grad(),"leaf");vec(a.grad(),{0,0});auto b=a;b.set_data({4,5});vec(a.data(),{4,5});vec(zeros({2,2}).data(),{0,0,0,0});vec(randn({3},7).data(),randn({3},7).data());}
void stage2(){Tensor a({2,3},{1,2,3,4,5,6}),b({3},{10,20,30});vec((a+b).data(),{11,22,33,14,25,36});vec((a*Tensor({}, {2})).data(),{2,4,6,8,10,12});vec((Tensor({2,1},{1,2})+b).data(),{11,21,31,12,22,32});check(reshape(a,{3,2}).shape()==Shape{3,2},"reshape shape");near(sum(a).data()[0],21);near(mean(a).data()[0],3.5);vec(matmul(a,Tensor({3,2},{1,0,0,1,1,1})).data(),{4,5,10,11});rejects([&]{a+Tensor({2},{1,2});});rejects([&]{reshape(a,{5});});rejects([&]{matmul(a,a);});}
void stage3(){Tensor x({}, {3},true);auto y=x*x+x; y.backward();near(x.grad()[0],7);y.backward();near(x.grad()[0],14);x.zero_grad();near(x.grad()[0],0);Tensor a({2,3},{1,2,3,4,5,6},true),b({3},{2,3,4},true);sum(a*b+b).backward();vec(a.grad(),{2,3,4,2,3,4});vec(b.grad(),{7,9,11});a.zero_grad();mean(reshape(a,{3,2})).backward();vec(a.grad(),Data(6,1./6));Tensor w({3,2},{1,2,3,4,5,6},true);a.zero_grad();sum(matmul(a,w)).backward();vec(a.grad(),{3,7,11,3,7,11});vec(w.grad(),{5,5,7,7,9,9});rejects([&]{a.backward();});rejects([&]{Tensor({}, {1}).backward();});Tensor leaf({}, {2},true);leaf.backward();near(leaf.grad()[0],1);}
void stage4(){Tensor z({1,3},{1000,1001,999},true);auto loss=cross_entropy(z,{1});near(loss.data()[0],std::log(1+std::exp(-1.)+std::exp(-2.)));loss.backward();near(z.grad()[0]+z.grad()[1]+z.grad()[2],0);rejects([&]{cross_entropy(z,{3});});Tensor x({3},{-1,0,2},true);sum(relu(x)).backward();vec(x.grad(),{0,0,1});Tensor a({1,1,3,3},{1,2,3,4,5,6,7,8,9},true),w({1,1,2,2},{1,0,0,1},true);auto c=conv2d(a,w);vec(c.data(),{6,8,12,14});sum(c).backward();vec(a.grad(),{1,1,0,1,2,1,0,1,1});vec(w.grad(),{12,16,24,28});
  // Finite differences through broadcast + matmul + cross entropy.
  Data v{.2,.3,-.1,.4};Tensor p({2,2},v,true),d({2,2},{1,2,-1,3});auto f=[&](Tensor t){return cross_entropy(matmul(d,t)+Tensor({2},{.1,-.2}),{0,1});};f(p).backward();for(size_t i=0;i<v.size();++i){auto u=v,q=v;u[i]+=1e-5;q[i]-=1e-5;near(p.grad()[i],(f(Tensor({2,2},u)).data()[0]-f(Tensor({2,2},q)).data()[0])/2e-5,1e-7);}}
void stage5(){Tensor x({}, {5},true);SGD opt({x},.1);for(int i=0;i<100;++i){opt.zero_grad();auto e=x+Tensor({}, {-2});(e*e).backward();opt.step();}near(x.data()[0],2,1e-8);Tensor y({}, {5},true);Adam adam({y},.05);for(int i=0;i<300;++i){adam.zero_grad();auto e=y+Tensor({}, {-2});(e*e).backward();adam.step();}near(y.data()[0],2,1e-5);rejects([&]{SGD o({x,x},.1);});}
int main(int argc,char**argv){try{int s=argc>1?std::stoi(argv[1]):0;void(*fs[])()={stage1,stage2,stage3,stage4,stage5};for(int i=1;i<=5;++i)if(s==0||s==i){fs[i-1]();std::cout<<"Stage "<<i<<" PASS\n";}return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
