#include <iostream>
#include <vector>
int first_bad(const std::vector<int>& a){
  int total=0;
  for(size_t i=1;i<a.size();++i) total+=a[i]; // deliberate logic bug
  return total;
}
int main(){std::cout<<"observed="<<first_bad({4,2,3})<<" expected=9\n";}
