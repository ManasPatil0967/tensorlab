#include "bench.hpp"
#include <atomic>
#include <thread>
#include <numeric>
int main(int argc,char** argv){std::string mode=argc>1?argv[1]:"fixed";if(mode=="race"){int count=0;auto f=[&]{for(int i=0;i<100000;++i)++count;};std::thread a(f),b(f);a.join();b.join();std::cout<<count<<'\n';return 0;}size_t T=argc>2?std::stoull(argv[2]):4;if(T<1||T>64)throw std::invalid_argument("threads");auto x=input(1048576);compare([&]{return std::accumulate(x.begin(),x.end(),0.);},[&]{std::vector<double> part(T);std::vector<std::thread>w;for(size_t t=0;t<T;++t)w.emplace_back([&,t]{double s=0;for(size_t i=x.size()*t/T;i<x.size()*(t+1)/T;++i)s+=x[i];part[t]=s;});for(auto& a:w)a.join();return std::accumulate(part.begin(),part.end(),0.);});}
