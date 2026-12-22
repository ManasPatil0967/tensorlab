#include "bench.hpp"
#include <numeric>
double slow(const std::vector<double>& x){double s=0;for(double a:x)for(double b:x)s+=std::sin(b)*a;return s;}
double fast(const std::vector<double>& x){double s=0;for(double b:x)s+=std::sin(b);return s*std::accumulate(x.begin(),x.end(),0.);}
int main(int argc,char** argv){auto n=size_arg(argc,argv,1500);if(n>10000)throw std::invalid_argument("limit 10000");auto x=input(n);std::string mode=argc>2?argv[2]:"both";if(mode=="slow"||mode=="fast"){double s=0;for(int i=0;i<15;++i)s+=(mode=="slow"?slow(x):fast(x));std::cout<<s<<'\n';}else compare([&]{return slow(x);},[&]{return fast(x);});}
