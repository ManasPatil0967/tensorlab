// Each case exercises a small part of the public API. No solution code.
#include "tensor.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
using namespace tl;
using std::size_t;

static void expect(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
static void close_to(double got, double want, const std::string& where, double tol=1e-9) {
    if (std::isfinite(got) && std::isfinite(want) &&
        std::abs(got-want)<=tol*(1+std::abs(want))) return;
    std::ostringstream msg;
    msg << std::setprecision(15) << where << " expected " << want << " but got " << got;
    throw std::runtime_error(msg.str());
}
static void vec(const Data& got, const Data& want, const std::string& where) {
    expect(got.size()==want.size(),where+" expected "+std::to_string(want.size())+
           " values but got "+std::to_string(got.size()));
    for(size_t i=0;i<want.size();++i)
        close_to(got[i],want[i],where+"["+std::to_string(i)+"]");
}
template<class F> static void reject(F f, const std::string& reason) {
    try { f(); }
    catch(const std::invalid_argument&) { return; }
    catch(const std::overflow_error&) { return; }
    throw std::runtime_error("Expected rejection of "+reason);
}
static void one() {
    expect(numel({3,4})==12,"[3,4] holds 12 values");
    expect(numel({})==1,"the scalar has one value");
    expect(numel({1,2,1,3,5})==30,"rank five with singleton axes");
}
static void two() {
    auto top=std::numeric_limits<size_t>::max();
    reject([]{numel({3,0,2});},"a zero extent");
    reject([&]{numel({top/2+1,2});},"a product one past the limit");
    expect(numel({top,1})==top,"exact maximum times one is legal as a count");
    expect(numel({top/3,3})==(top/3)*3,"last representable multiple of three");
}
static void three() {
    expect(strides({}).empty(),"a scalar has no axes");
    expect(strides({7})==Shape{1},"vector stride");
    expect(strides({2,1,3,4})==Shape{12,12,4,1},"singleton axes still have strides");
    reject([]{strides({0,2});},"invalid shape in strides");
}
static void four() {
    Tensor x({1,2},{2,5},true),c({}, {7});
    expect(x.shape()==Shape{1,2} && x.size()==2,"shape and size");
    expect(x.requires_grad() && x.is_leaf() && !c.requires_grad(),"leaf flags");
    vec(x.data(),{2,5},"values"); vec(x.grad(),{0,0},"initial gradient");
    vec(c.grad(),{},"constant gradient");
    reject([]{Tensor bad({3},{1});},"shape/data mismatch");
}
static void five() {
    Tensor x({2},{3,5},true), y=x, z(x.shape(),x.data(),true);
    expect(x.node()==y.node() && x.node()!=z.node(),"handle identity");
    y.set_data({8,9}); vec(x.data(),{8,9},"alias"); vec(z.data(),{3,5},"independent node");
    reject([&]{x.set_data({4});},"wrong-length replacement");
    vec(y.data(),{8,9},"failed update preserves data");
    x.zero_grad(); vec(y.grad(),{0,0},"zero_grad");
}
static void six() {
    auto z=zeros({2,2},true);
    vec(z.data(),Data(4,0),"zeros"); vec(z.grad(),Data(4,0),"zero leaf gradient");
    auto a=randn({2,4},91,true), b=randn({2,4},91);
    expect(a.shape()==Shape{2,4} && a.requires_grad() && !b.requires_grad(),"randn metadata");
    vec(a.data(),b.data(),"same seed");
    expect(a.data()!=randn({2,4},92).data(),"samples unchanged across two seeds");
}
static void seven() {
    Tensor a({2,2},{.5,1,-3,4});
    auto b=reshape(a,{4});
    expect(b.shape()==Shape{4} && b.node()!=a.node(),"reshape needs independent storage");
    vec(b.data(),a.data(),"flat order");
    expect(sum(a).shape().empty() && mean(a).shape().empty(),"reductions return rank zero");
    vec(sum(a).data(),{2.5},"fractional sum"); vec(mean(a).data(),{.625},"mean");
    reject([&]{reshape(a,{3});},"changing element count");
}
static void eight() {
    Tensor x({3},{1,-2,4}), y({3},{5,6,-1});
    vec((x+y).data(),{6,4,3},"add"); vec((x*y).data(),{5,-12,-4},"multiply");
    vec(x.data(),{1,-2,4},"original operand");
    vec((Tensor({}, {3})*Tensor({}, {4})).data(),{12},"scalar product");
}
static void nine() {
    Tensor a({2,1,2},{1,2,3,4}), b({3,1},{10,20,30});
    auto c=a+b;
    expect(c.shape()==Shape{2,3,2},"right-align [2,1,2] and [3,1]");
    vec(c.data(),{11,12,21,22,31,32,13,14,23,24,33,34},"broadcast");
    vec((Tensor({}, {2})*a).data(),{2,4,6,8},"scalar left operand");
    reject([&]{a+Tensor({3},{1,2,3});},"incompatible trailing axes");
}
static void ten() {
    Tensor a({2,3},{1,2,3,4,5,6}),b({3,1},{2,-1,3});
    auto c=matmul(a,b); expect(c.shape()==Shape{2,1},"matrix output rank");
    vec(c.data(),{9,21},"rectangular matmul");
    reject([&]{matmul(a,a);},"inner dimension mismatch");
    reject([&]{matmul(Tensor({3},{1,2,3}),b);},"rank one operand");
}
static void eleven() {
    Tensor x({}, {3},true), c({}, {5});
    std::weak_ptr<Node> watch;
    {auto y=c*x+x; watch=y.node();
     expect(y.requires_grad() && !y.is_leaf(),"record a tracked result");
     expect(!(c*c).requires_grad(),"constant expression should stay untracked");
     reject([&]{y.set_data({0});},"mutation of a tracked intermediate");}
    expect(watch.expired(),"output survived its last handle. Check closure captures");
}
static void twelve() {
    Tensor x({}, {3},true), c({}, {2});
    auto y=x*x+x; vec(y.data(),{12},"y"); y.backward();
    vec(x.grad(),{7},"two product edges and one direct edge");
    (c*x).backward(); vec(x.grad(),{9},"constant times x"); vec(c.grad(),{},"constant");
    reject([&]{c.backward();},"constant loss");
    reject([]{Tensor({2},{1,2},true).backward();},"multi-element loss");
}
static void thirteen() {
    Tensor x({}, {3},true); auto u=x*x; auto y=u+u;
    y.backward(); vec(x.grad(),{12},"first diamond");
    y.backward(); vec(x.grad(),{24},"second diamond");
    x.zero_grad(); vec(x.grad(),{0},"leaf reset");
    auto z=(u*x)+u; z.backward(); vec(x.grad(),{33},"unequal paths");
    Tensor p({}, {1},true); p.backward(); p.backward(); vec(p.grad(),{2},"scalar leaf seed");
}
static void fourteen() {
    Tensor a({2,2},{4,3,2,1},true);
    auto b=reshape(a,{4}); (mean(b)*Tensor({}, {6})).backward();
    vec(a.grad(),Data(4,1.5),"scaled mean");
    a.zero_grad(); sum(a).backward(); vec(a.grad(),Data(4,1),"sum");
}
static void fifteen() {
    Tensor a({2,1},{2,3},true),b({3},{1,4,5},true),s({}, {2},true);
    sum((a*b+b)*s).backward();
    vec(a.grad(),{20,20},"column gradient"); vec(b.grad(),{14,14,14},"row gradient");
    vec(s.grad(),{70},"scalar gradient");
}
static void sixteen() {
    Tensor a({2,2},{1,2,3,4},true),b({2,3},{1,0,-1,2,1,3},true);
    Tensor g({2,3},{1,2,0,-1,0,3});
    sum(matmul(a,b)*g).backward();
    vec(a.grad(),{1,4,-4,7},"dA"); vec(b.grad(),{-2,2,9,-2,4,12},"dB");
}
static void seventeen() {
    Tensor a({3},{-2,0,3},true); auto h=relu(a);
    vec(h.data(),{0,0,3},"activation");
    sum(h*Tensor({3},{1,7,-2})).backward(); vec(a.grad(),{0,0,-2},"gate");
}
static void eighteen() {
    Tensor a({2,2},{1000,1000,-1000,-1000},true);
    auto loss=cross_entropy(a,{0,1}); vec(loss.data(),{std::log(2.)},"uniform CE");
    (loss*Tensor({}, {3})).backward(); vec(a.grad(),{-.75,.75,.75,-.75},"scaled mean CE");
    vec(cross_entropy(Tensor({1,2},{1000,-1000}),{1}).data(),{2000},"unlikely target");
    reject([&]{cross_entropy(a,{0});},"label count");
    reject([&]{cross_entropy(a,{0,2});},"class out of bounds");
    reject([]{cross_entropy(Tensor({1,1},{std::numeric_limits<double>::infinity()}),{0});},"infinite logit");
}
static void nineteen() {
    Tensor x({1,1,2,3},{1,2,3,4,5,6},true),k({1,1,1,2},{2,-1},true);
    auto c=conv2d(x,k); expect(c.shape()==Shape{1,1,2,2},"valid shape");
    vec(c.data(),{0,1,3,4},"unflipped kernel"); sum(c).backward();
    vec(x.grad(),{2,1,-1,2,1,-1},"overlap"); vec(k.grad(),{12,16},"kernel reuse");
    reject([&]{conv2d(x,zeros({1,1,3,1}));},"oversized filter");
    reject([&]{conv2d(x,zeros({1,2,1,1}));},"channel mismatch");
}
static void twenty() {
    Data xv{.2,-.3,.4,.7,.5,.1, -.2,.3,.5,.6,-.4,.2};
    Data kv{.2,.6,.3,-.1, -.5,.1,.4,.7};
    auto f=[](const Tensor& x,const Tensor& k){
        auto c=conv2d(x,k);
        expect(c.shape()==Shape{1,2,2,2},"two output channels");
        return sum(c*Tensor({1,2,2,2},{1,-2,.5,3,-1,1,2,.3}));
    };
    Shape xs{1,2,2,3},ks{2,2,1,2}; Tensor x(xs,xv,true),k(ks,kv,true);
    f(x,k).backward();
    for(int which=0;which<2;++which) {
        auto& v=which?kv:xv; auto& grad=which?k.grad():x.grad();
        expect(grad.size()==v.size(),"missing convolution gradient");
        for(size_t i=0;i<v.size();++i) {
            const double old=v[i],h=1e-5;
            auto eval=[&](double delta){
                v[i]=old+delta;
                return f(Tensor(xs,xv),Tensor(ks,kv)).data().at(0);
            };
            const double plus=eval(h);
            const double minus=eval(-h);
            v[i]=old;
            close_to(grad.at(i),(plus-minus)/(2*h),
                std::string(which?"dK":"dX")+"["+std::to_string(i)+"]",1e-7);
        }
    }
}
static void twenty_one() {
    Tensor x({}, {5},true); SGD opt({x},.1);
    {auto e=x+Tensor({}, {-2}); (e*e).backward();}
    vec(x.data(),{5},"before step"); opt.step(); vec(x.data(),{4.4},"SGD");
    opt.zero_grad(); vec(x.grad(),{0},"optimizer reset");
    reject([&]{SGD bad({x,x},.1);},"duplicate handles");
    reject([&]{SGD bad({x*x},.1);},"nonleaf");
    reject([&]{SGD bad({x},0);},"zero learning rate");
    reject([]{SGD bad({Tensor({}, {3})},.1);},"constant parameter");
}
static void twenty_two() {
    Tensor x({}, {1},true), y({}, {-1},true);
    Adam opt({x,y},.1,.5,.5,1e-8);
    for(int t=1;t<=2;++t) {
        opt.zero_grad();
        {auto g=Tensor({}, {t==1?2.:-1.}); (x*g+y*g).backward();}
        opt.step();
        const double delta=.1*2/(2+1e-8);
        vec(x.data(),{1-delta},"Adam x at step "+std::to_string(t));
        vec(y.data(),{-1-delta},"Adam y at step "+std::to_string(t));
    }
    reject([&]{Adam bad({x},.01,1.);},"beta equal to one");
    reject([&]{Adam bad({x,x});},"duplicate Adam parameter");
}
int main(int argc,char**argv) {
    void (*cases[])()={one,two,three,four,five,six,seven,eight,nine,ten,eleven,
        twelve,thirteen,fourteen,fifteen,sixteen,seventeen,eighteen,nineteen,twenty,twenty_one,twenty_two};
    int i=0;
    try {
        if(argc<2)throw std::invalid_argument("Choose a lesson from 01 to 22");
        std::string arg=argv[1];
        expect(arg.size()<=2 && arg.find_first_not_of("0123456789")==std::string::npos,"Use 01 to 22");
        int last=std::stoi(arg);
        expect(last>=1 && last<=22,"Use 01 to 22");
        for(i=argc>2?1:last;i<=last;++i){
            cases[i-1]();
            std::cout << "PASS " << std::setw(2) << std::setfill('0') << i << '\n';
        }
        return 0;
    } catch(const std::exception& e) {
        std::cerr << "Stopped at check " << i << " | " << e.what() << '\n';
        if(i>0) std::cerr << "Open the matching lesson. Compare the first divergent value before editing.\n";
        return 1;
    }
}
