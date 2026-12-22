#include <iostream>
#include <vector>
#include <string>
int main(int argc,char** argv){
  std::vector<float> v(6,1); bool bad=argc>1&&std::string(argv[1])=="stale";
  float* p=v.data(); v.reserve(v.capacity()+100);
  if(bad){std::cout<<*p<<'\n';} // intentionally dangling
  else{v[0]=7;std::cout<<v.at(0)<<'\n';}
}
