#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
inline std::vector<double> input(size_t n){
  std::mt19937 gen(123); std::uniform_real_distribution<double> d(-1,1);
  std::vector<double> x(n); for(auto& a:x) a=d(gen); return x;
}
inline size_t size_arg(int argc,char** argv,size_t def){
  if(argc<2) return def;
  std::string s(argv[1]); if(s.empty()||s[0]=='-') throw std::invalid_argument("size");
  auto n=std::stoull(s); if(n<1||n>16777216) throw std::invalid_argument("size range 1..16777216"); return n;
}
inline void equal(double a,double b){
  if(!std::isfinite(a)||!std::isfinite(b)||std::abs(a-b)>1e-8+1e-8*std::abs(b))
    throw std::runtime_error("checksum mismatch");
}
// Educational harness. Not a general anti-optimization barrier.
template<class F,class G> void compare(F f,G g){
  const double ref=f(); equal(g(),ref);
  std::vector<double> a,b;
  auto sample=[&](auto fn,auto& times){
    auto s=std::chrono::steady_clock::now(); auto z=fn();
    auto e=std::chrono::steady_clock::now(); equal(z,ref);
    times.push_back(std::chrono::duration<double,std::milli>(e-s).count());
  };
  for(int i=0;i<7;++i) { if(i%2){sample(g,b);sample(f,a);}else{sample(f,a);sample(g,b);} }
  auto report=[](const char* name,auto t){
    for(double v:t) std::cout<<name<<",sample,"<<v<<'\n';
    std::sort(t.begin(),t.end());
    std::cout<<name<<",median_ms,"<<t[3]<<",IQR_ms,"<<t[5]-t[1]<<'\n';
  }; report("A",a); report("B",b); std::cout<<"checksum,"<<ref<<'\n';
}
