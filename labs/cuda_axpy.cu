#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>
#define CHECK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){std::cerr<<cudaGetErrorString(e)<<'\n';std::exit(1);}}while(0)
__global__ void axpy(float* y,const float* x,float a,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]+=a*x[i];}
int main(){int n=100003;size_t bytes=n*sizeof(float);std::vector<float>x(n,1.25f),y(n,2);float *dx=nullptr,*dy=nullptr;CHECK(cudaMalloc(&dx,bytes));CHECK(cudaMalloc(&dy,bytes));CHECK(cudaMemcpy(dx,x.data(),bytes,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dy,y.data(),bytes,cudaMemcpyHostToDevice));axpy<<<(n+255)/256,256>>>(dy,dx,2,n);CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(dy,y.data(),bytes,cudaMemcpyHostToDevice));cudaEvent_t a,b;CHECK(cudaEventCreate(&a));CHECK(cudaEventCreate(&b));CHECK(cudaEventRecord(a));axpy<<<(n+255)/256,256>>>(dy,dx,2,n);CHECK(cudaGetLastError());CHECK(cudaEventRecord(b));CHECK(cudaEventSynchronize(b));float ms=0;CHECK(cudaEventElapsedTime(&ms,a,b));CHECK(cudaMemcpy(y.data(),dy,bytes,cudaMemcpyDeviceToHost));for(float v:y)if(std::abs(v-4.5f)>1e-6)return 2;std::cout<<"kernel_ms="<<ms<<" (single illustrative sample; repeat for report)\n";CHECK(cudaEventDestroy(a));CHECK(cudaEventDestroy(b));CHECK(cudaFree(dx));CHECK(cudaFree(dy));}
