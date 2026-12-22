#include <iostream>
#include <limits>
#include <string>
#include <vector>
int main(int argc,char** argv){
  std::string mode=argc>1?argv[1]:"fixed";
  if(mode=="bounds"){std::vector<int> v(4); for(size_t i=0;i<=v.size();++i) v[i]=42; std::cout<<v[0];}
  else if(mode=="overflow"){volatile int x=std::numeric_limits<int>::max(); std::cout<<x+1<<'\n';}
  else{std::vector<int> v(4,42); long long x=std::numeric_limits<int>::max();std::cout<<v.back()<<' '<<x+1<<'\n';}
}
