#include "bench.hpp"
#include <numeric>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX__)
#include <immintrin.h>
#endif
void scalar(const float*x,float*y,size_t n){for(size_t i=0;i<n;++i)y[i]+=2*x[i];}
void simd(const float*x,float*y,size_t n){size_t i=0;
#if defined(__aarch64__) && defined(__ARM_NEON)
  auto a=vdupq_n_f32(2);for(;n-i>=4;i+=4)vst1q_f32(y+i,vaddq_f32(vld1q_f32(y+i),vmulq_f32(a,vld1q_f32(x+i))));
#elif defined(__AVX__)
  auto a=_mm256_set1_ps(2);for(;n-i>=8;i+=8)_mm256_storeu_ps(y+i,_mm256_add_ps(_mm256_loadu_ps(y+i),_mm256_mul_ps(a,_mm256_loadu_ps(x+i))));
#endif
  scalar(x+i,y+i,n-i);
}
int main(int argc,char** argv){for(size_t n:{0,1,3,4,7,8,17,100003}){std::vector<float>x(n+1,1.25f),y(n+1,2),z=y;scalar(x.data(),y.data(),n);simd(x.data(),z.data(),n);if(y!=z)throw std::runtime_error("SIMD mismatch");}auto n=size_arg(argc,argv,1048576);auto raw=input(n);std::vector<float>x(raw.begin(),raw.end()),y(n);compare([&]{std::fill(y.begin(),y.end(),1);scalar(x.data(),y.data(),n);return std::accumulate(y.begin(),y.end(),0.);},[&]{std::fill(y.begin(),y.end(),1);simd(x.data(),y.data(),n);return std::accumulate(y.begin(),y.end(),0.);});}
