#include "tensor.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>
namespace tl {
struct Node {
  Shape shape; Data value, grad; bool req;
  std::vector<std::shared_ptr<Node>> parents;
  std::function<void(const Data&)> propagate;
};
static void require(bool yes,const char* why){if(!yes)throw std::invalid_argument(why);}
size_t numel(const Shape&s){size_t n=1;for(auto d:s){require(d>0,"zero extent unsupported");if(n>std::numeric_limits<size_t>::max()/d)throw std::overflow_error("shape product");n*=d;}return n;}
Shape strides(const Shape&s){numel(s);Shape st(s.size(),1);for(size_t i=s.size();i>1;--i)st[i-2]=st[i-1]*s[i-1];return st;}
Tensor::Tensor(std::shared_ptr<Node> p):p_(std::move(p)){require(bool(p_),"null node");}
Tensor::Tensor(Shape s,Data d,bool r):p_(std::make_shared<Node>()){require(numel(s)==d.size(),"shape/data mismatch");p_->shape=std::move(s);p_->value=std::move(d);p_->req=r;if(r)p_->grad.assign(p_->value.size(),0);}
const Shape& Tensor::shape()const{return p_->shape;}
const Data& Tensor::data()const{return p_->value;}
const Data& Tensor::grad()const{return p_->grad;}
bool Tensor::requires_grad()const{return p_->req;}
bool Tensor::is_leaf()const{return p_->parents.empty();}
size_t Tensor::size()const{return p_->value.size();}
void Tensor::zero_grad(){std::fill(p_->grad.begin(),p_->grad.end(),0.);}
void Tensor::set_data(Data d){require(is_leaf(),"only leaves mutable");require(d.size()==size(),"new data size");p_->value=std::move(d);}
static void add_grad(const std::shared_ptr<Node>&p,size_t i,double v){if(p->req)p->grad[i]+=v;}
static Tensor result(Shape s,Data d,std::vector<std::shared_ptr<Node>> ps,std::function<void(const Data&)> f){bool r=false;for(auto&p:ps)r|=p->req;Tensor o(std::move(s),std::move(d),r);if(r){o.node()->parents=std::move(ps);o.node()->propagate=std::move(f);}return o;}
void Tensor::backward(){require(size()==1&&p_->req,"backward needs grad scalar (one element)");std::vector<std::shared_ptr<Node>> order;std::unordered_set<Node*> seen;
  // Iterative DFS postorder; visiting each graph node once.
  std::vector<std::pair<std::shared_ptr<Node>,bool>> stack{{p_,false}};
  while(!stack.empty()){auto [n,done]=stack.back();stack.pop_back();if(done){order.push_back(n);continue;}if(!seen.insert(n.get()).second)continue;stack.emplace_back(n,true);for(auto& a:n->parents)if(a->req)stack.emplace_back(a,false);}
  for(auto&n:order)if(!n->parents.empty())std::fill(n->grad.begin(),n->grad.end(),0.);
  p_->grad[0]+=1.;for(auto it=order.rbegin();it!=order.rend();++it)if((*it)->propagate)(*it)->propagate((*it)->grad);
}
Tensor zeros(const Shape&s,bool r){return Tensor(s,Data(numel(s),0),r);}
Tensor randn(const Shape&s,unsigned seed,bool r){std::mt19937 g(seed);std::normal_distribution<double>d;Data v(numel(s));for(auto&x:v)x=d(g);return Tensor(s,std::move(v),r);}
static Shape broadcast(const Shape&a,const Shape&b){Shape s(std::max(a.size(),b.size()),1);for(size_t k=0;k<s.size();++k){auto x=k<a.size()?a[a.size()-1-k]:1;auto y=k<b.size()?b[b.size()-1-k]:1;require(x==y||x==1||y==1,"broadcast mismatch");s[s.size()-1-k]=std::max(x,y);}return s;}
static std::vector<size_t> mapping(const Shape& out,const Shape& in){auto os=strides(out),is=strides(in);std::vector<size_t> ids(numel(out));size_t shift=out.size()-in.size();for(size_t k=0;k<ids.size();++k){size_t pos=0;for(size_t j=0;j<in.size();++j)if(in[j]!=1)pos+=((k/os[j+shift])%out[j+shift])*is[j];ids[k]=pos;}return ids;}
static Tensor binary(const Tensor&a,const Tensor&b,bool mul){auto s=broadcast(a.shape(),b.shape());auto ai=mapping(s,a.shape()),bi=mapping(s,b.shape());Data v(numel(s));for(size_t i=0;i<v.size();++i)v[i]=mul?a.data()[ai[i]]*b.data()[bi[i]]:a.data()[ai[i]]+b.data()[bi[i]];
  auto pa=a.node(),pb=b.node(); // do not capture output; no graph ownership cycle
  return result(s,std::move(v),{pa,pb},[pa,pb,ai=std::move(ai),bi=std::move(bi),mul](const Data&g){for(size_t i=0;i<g.size();++i){add_grad(pa,ai[i],g[i]*(mul?pb->value[bi[i]]:1.));add_grad(pb,bi[i],g[i]*(mul?pa->value[ai[i]]:1.));}});
}
Tensor operator+(const Tensor&a,const Tensor&b){return binary(a,b,false);}
Tensor operator*(const Tensor&a,const Tensor&b){return binary(a,b,true);}
Tensor reshape(const Tensor&a,const Shape&s){require(numel(s)==a.size(),"reshape count");auto p=a.node();return result(s,a.data(),{p},[p](const Data&g){for(size_t i=0;i<g.size();++i)add_grad(p,i,g[i]);});}
Tensor sum(const Tensor&a){auto p=a.node();return result({}, {std::accumulate(a.data().begin(),a.data().end(),0.)},{p},[p](const Data&g){for(size_t i=0;i<p->value.size();++i)add_grad(p,i,g[0]);});}
Tensor mean(const Tensor&a){return sum(a)*Tensor({}, {1./a.size()});}
Tensor relu(const Tensor&a){auto p=a.node();Data v=a.data();for(auto&x:v)x=std::max(0.,x);return result(a.shape(),std::move(v),{p},[p](const Data&g){for(size_t i=0;i<g.size();++i)add_grad(p,i,p->value[i]>0?g[i]:0.);});}
Tensor matmul(const Tensor&a,const Tensor&b){require(a.shape().size()==2&&b.shape().size()==2,"matmul rank 2");size_t M=a.shape()[0],K=a.shape()[1],N=b.shape()[1];require(K==b.shape()[0],"matmul inner dimensions");Data v(numel({M,N}),0);for(size_t i=0;i<M;++i)for(size_t k=0;k<K;++k)for(size_t j=0;j<N;++j)v[i*N+j]+=a.data()[i*K+k]*b.data()[k*N+j];auto pa=a.node(),pb=b.node();return result({M,N},std::move(v),{pa,pb},[pa,pb,M,K,N](const Data&g){for(size_t i=0;i<M;++i)for(size_t k=0;k<K;++k)for(size_t j=0;j<N;++j){add_grad(pa,i*K+k,g[i*N+j]*pb->value[k*N+j]);add_grad(pb,k*N+j,g[i*N+j]*pa->value[i*K+k]);}});}
Tensor cross_entropy(const Tensor&z,const std::vector<size_t>&y){require(z.shape().size()==2,"logits rank 2");size_t B=z.shape()[0],C=z.shape()[1];require(y.size()==B,"labels count");Data p(z.size());double loss=0;for(size_t i=0;i<B;++i){require(y[i]<C,"class index");double m=-std::numeric_limits<double>::infinity();for(size_t j=0;j<C;++j){require(std::isfinite(z.data()[i*C+j]),"nonfinite logits");m=std::max(m,z.data()[i*C+j]);}double s=0;for(size_t j=0;j<C;++j){p[i*C+j]=std::exp(z.data()[i*C+j]-m);s+=p[i*C+j];}loss+=(m-z.data()[i*C+y[i]])+std::log(s);for(size_t j=0;j<C;++j)p[i*C+j]/=s;p[i*C+y[i]]-=1.;}auto a=z.node();return result({}, {loss/B},{a},[a,p=std::move(p),B](const Data&g){for(size_t i=0;i<p.size();++i)add_grad(a,i,g[0]*p[i]/B);});}
Tensor conv2d(const Tensor&x,const Tensor&w){require(x.shape().size()==4&&w.shape().size()==4,"conv ranks");auto s=x.shape(),k=w.shape();size_t B=s[0],I=s[1],H=s[2],W=s[3],O=k[0],KH=k[2],KW=k[3];require(I==k[1]&&H>=KH&&W>=KW,"conv shape");size_t OH=H-KH+1,OW=W-KW+1;Shape out{B,O,OH,OW};Data v(numel(out),0);auto px=x.node(),pw=w.node();
  auto iterate=[=](auto fn){for(size_t b=0;b<B;++b)for(size_t o=0;o<O;++o)for(size_t h=0;h<OH;++h)for(size_t q=0;q<OW;++q)for(size_t c=0;c<I;++c)for(size_t r=0;r<KH;++r)for(size_t t=0;t<KW;++t)fn(((b*O+o)*OH+h)*OW+q,((b*I+c)*H+h+r)*W+q+t,((o*I+c)*KH+r)*KW+t);};
  iterate([&](size_t yi,size_t xi,size_t wi){v[yi]+=x.data()[xi]*w.data()[wi];});return result(out,std::move(v),{px,pw},[iterate,px,pw](const Data&g){iterate([&](size_t yi,size_t xi,size_t wi){add_grad(px,xi,g[yi]*pw->value[wi]);add_grad(pw,wi,g[yi]*px->value[xi]);});});
}
static void params_ok(const std::vector<Tensor>&ps){std::unordered_set<Node*> seen;for(auto&p:ps)require(p.is_leaf()&&p.requires_grad()&&seen.insert(p.node().get()).second,"parameters must be unique grad leaves");}
SGD::SGD(std::vector<Tensor>p,double lr):p_(std::move(p)),lr_(lr){params_ok(p_);require(std::isfinite(lr)&&lr>0,"learning rate");}
void SGD::step(){for(auto&p:p_){Data d=p.data();for(size_t i=0;i<d.size();++i)d[i]-=lr_*p.grad()[i];p.set_data(std::move(d));}}
void SGD::zero_grad(){for(auto&p:p_)p.zero_grad();}
Adam::Adam(std::vector<Tensor>p,double lr,double b1,double b2,double eps):p_(std::move(p)),lr_(lr),b1_(b1),b2_(b2),eps_(eps){params_ok(p_);require(std::isfinite(lr)&&lr>0&&b1>=0&&b1<1&&b2>=0&&b2<1&&std::isfinite(eps)&&eps>0,"Adam hyperparameters");for(auto&a:p_){m_.emplace_back(a.size(),0);v_.emplace_back(a.size(),0);}}
void Adam::step(){++t_;for(size_t k=0;k<p_.size();++k){auto&p=p_[k];Data d=p.data();for(size_t i=0;i<d.size();++i){double g=p.grad()[i];m_[k][i]=b1_*m_[k][i]+(1-b1_)*g;v_[k][i]=b2_*v_[k][i]+(1-b2_)*g*g;d[i]-=lr_*(m_[k][i]/(1-std::pow(b1_,t_)))/(std::sqrt(v_[k][i]/(1-std::pow(b2_,t_)))+eps_);}p.set_data(std::move(d));}}
void Adam::zero_grad(){for(auto&p:p_)p.zero_grad();}
}
