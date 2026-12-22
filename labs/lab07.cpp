#include "bench.hpp"
int main(int argc,char** argv){auto x=input(size_arg(argc,argv,1048576));auto y=input(x.size());
  compare([&]{double s=0;for(size_t i=0;i<x.size();++i)s+=x[i]*y[i];return s;},[&]{double a=0,b=0,c=0,d=0;size_t i=0;for(;i+3<x.size();i+=4){a+=x[i]*y[i];b+=x[i+1]*y[i+1];c+=x[i+2]*y[i+2];d+=x[i+3]*y[i+3];}double s=(a+b)+(c+d);for(;i<x.size();++i)s+=x[i]*y[i];return s;});}
