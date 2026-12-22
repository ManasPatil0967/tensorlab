#include "bench.hpp"
int main(int argc,char** argv){auto n=size_arg(argc,argv,1024);if(n>4096)throw std::invalid_argument("max side 4096");auto x=input(n*n);compare([&]{double s=0;for(size_t i=0;i<n;++i)for(size_t j=0;j<n;++j)s+=x[i*n+j];return s;},[&]{double s=0;for(size_t j=0;j<n;++j)for(size_t i=0;i<n;++i)s+=x[i*n+j];return s;});}
