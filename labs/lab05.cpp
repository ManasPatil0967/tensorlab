#include <iostream>
#include <memory>
#include <string>
int main(int argc,char** argv){
  if(argc>1&&std::string(argv[1])=="bad"){
    int* p=new int(3);delete p;std::cout<<*p<<'\n'; // deliberate UAF
  }else{auto p=std::make_unique<int>(3);std::cout<<*p<<'\n';}
}
