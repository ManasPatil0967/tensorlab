#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using V=std::vector<double>;
V naive(const V&a,const V&b,size_t m,size_t k,size_t n){V c(m*n);for(size_t i=0;i<m;++i)for(size_t j=0;j<n;++j)for(size_t q=0;q<k;++q)c[i*n+j]+=a[i*k+q]*b[q*n+j];return c;}
V reordered(const V&a,const V&b,size_t m,size_t k,size_t n){V c(m*n);for(size_t i=0;i<m;++i)for(size_t q=0;q<k;++q)for(size_t j=0;j<n;++j)c[i*n+j]+=a[i*k+q]*b[q*n+j];return c;}
V blocked(const V&a,const V&b,size_t m,size_t k,size_t n,size_t t){V c(m*n);for(size_t ii=0;ii<m;ii+=t)for(size_t kk=0;kk<k;kk+=t)for(size_t jj=0;jj<n;jj+=t)for(size_t i=ii;i<std::min(ii+t,m);++i)for(size_t q=kk;q<std::min(kk+t,k);++q)for(size_t j=jj;j<std::min(jj+t,n);++j)c[i*n+j]+=a[i*k+q]*b[q*n+j];return c;}
int main(int argc,char**argv){size_t n=argc>1?std::stoull(argv[1]):127,t=argc>2?std::stoull(argv[2]):32;if(n<1||n>1024||t<1||t>1024)throw std::invalid_argument("size/tile 1..1024");size_t m=n+1,k=n+2;V a(m*k),b(k*n);std::mt19937 g(9);std::uniform_real_distribution<double>d(-1,1);for(auto&x:a)x=d(g);for(auto&x:b)x=d(g);auto ref=naive(a,b,m,k,n);auto run=[&](int which){if(which==0)return naive(a,b,m,k,n);if(which==1)return reordered(a,b,m,k,n);return blocked(a,b,m,k,n,t);};auto validate=[&](const V&z){for(size_t i=0;i<z.size();++i)if(std::abs(z[i]-ref[i])>1e-9*(1+std::abs(ref[i])))throw std::runtime_error("GEMM mismatch");};std::vector<V>times(3);for(int j=0;j<3;++j)validate(run(j));for(int rep=0;rep<7;++rep)for(int j=0;j<3;++j){int v=(j+rep)%3;auto s=std::chrono::steady_clock::now();auto z=run(v);auto e=std::chrono::steady_clock::now();validate(z);times[v].push_back(std::chrono::duration<double,std::milli>(e-s).count());}std::cout<<"shape "<<m<<'x'<<k<<'x'<<n<<" tile "<<t<<" (allocation included)\n";for(int j=0;j<3;++j){for(auto x:times[j])std::cout<<j<<",sample,"<<x<<'\n';auto&v=times[j];std::sort(v.begin(),v.end());std::cout<<j<<",median_ms,"<<v[3]<<",IQR_ms,"<<v[5]-v[1]<<'\n';}}
