#include "bench.hpp"
int main(int argc,char** argv){auto x=input(size_arg(argc,argv,1048576));for(int kind=0;kind<2;++kind){if(kind==0)std::sort(x.begin(),x.end());else{std::mt19937 g(8);std::shuffle(x.begin(),x.end(),g);}std::cout<<(kind==0?"sorted":"mixed")<<'\n';compare([&]{double s=0;for(double a:x)if(a>0)s+=a;return s;},[&]{double s=0;for(double a:x)s+=a>0?a:0.;return s;});}}
