#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <vector>
int main(){
  std::vector<double> z{1000,1001,999};double m=*std::max_element(z.begin(),z.end()),s=0,t=0;
  for(double a:z){s+=std::exp(a);t+=std::exp(a-m);}
  std::cout<<"naive "<<std::log(s)<<" stable "<<m+std::log(t)<<'\n';
  std::vector<double> x(10001,1); x[0]=1e16;
  std::cout.precision(17);
  std::cout<<"forward "<<std::accumulate(x.begin(),x.end(),0.)<<" reverse "<<std::accumulate(x.rbegin(),x.rend(),0.)<<'\n';
  for(double h:{1e-2,1e-4,1e-6,1e-8})std::cout<<h<<','<<std::abs((std::sin(1+h)-std::sin(1-h))/(2*h)-std::cos(1))<<'\n';
}
