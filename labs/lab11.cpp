#include "bench.hpp"
#include <numeric>
void transform(const double* x,double* y,size_t n){for(size_t i=0;i<n;++i)y[i]=2*x[i]+1;}
int main(int argc,char** argv){auto x=input(size_arg(argc,argv,1048576));std::vector<double> y(x.size());compare([&]{transform(x.data(),y.data(),x.size());return std::accumulate(y.begin(),y.end(),0.);},[&]{double s=0;for(double a:x)s+=2*a+1;return s;});}
