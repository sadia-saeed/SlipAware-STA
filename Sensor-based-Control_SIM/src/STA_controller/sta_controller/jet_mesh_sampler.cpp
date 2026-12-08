// Offline ray sampling of the existing visual CAD. No Gazebo or controller code.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
using V=std::array<double,3>;
V sub(V a,V b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
V add(V a,V b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};}
V mul(V a,double s){return {a[0]*s,a[1]*s,a[2]*s};}
double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
struct Tri {V a,b,c;};
struct Node {V lo,hi;int begin,end,left=-1,right=-1;};
struct Mesh {
 std::vector<Tri> t;std::vector<int> order;std::vector<Node> nodes;
 int build(int begin,int end){
  Node n; n.lo={1e30,1e30,1e30};n.hi={-1e30,-1e30,-1e30};n.begin=begin;n.end=end;
  for(int i=begin;i<end;++i)for(V p:{t[order[i]].a,t[order[i]].b,t[order[i]].c})
   for(int k=0;k<3;++k){n.lo[k]=std::min(n.lo[k],p[k]);n.hi[k]=std::max(n.hi[k],p[k]);}
  int id=nodes.size();nodes.push_back(n);
  if(end-begin>12){
   int axis=0;for(int k=1;k<3;++k)if(n.hi[k]-n.lo[k]>n.hi[axis]-n.lo[axis])axis=k;
   int mid=(begin+end)/2;
   std::nth_element(order.begin()+begin,order.begin()+mid,order.begin()+end,[&](int a,int b){
    return t[a].a[axis]+t[a].b[axis]+t[a].c[axis]<t[b].a[axis]+t[b].b[axis]+t[b].c[axis];});
   int l=build(begin,mid),r=build(mid,end);nodes[id].left=l;nodes[id].right=r;
  }return id;
 }
 bool box(const Node& n,V p,V d,double best) const {
  double near=0,far=best;
  for(int k=0;k<3;++k){
   if(std::abs(d[k])<1e-12){if(p[k]<n.lo[k]-1e-10||p[k]>n.hi[k]+1e-10)return false;}
   else {double a=(n.lo[k]-p[k])/d[k],b=(n.hi[k]-p[k])/d[k];if(a>b)std::swap(a,b);
    near=std::max(near,a);far=std::min(far,b);if(near>far)return false;}
  }return true;
 }
 void hit(int id,V p,V d,double& best) const {
  const Node& n=nodes[id];if(!box(n,p,d,best))return;
  if(n.left>=0){hit(n.left,p,d,best);hit(n.right,p,d,best);return;}
  for(int i=n.begin;i<n.end;++i){
   const auto& f=t[order[i]];V e1=sub(f.b,f.a),e2=sub(f.c,f.a),h=cross(d,e2);
   double det=dot(e1,h);if(std::abs(det)<1e-14)continue;
   double inv=1/det;V s=sub(p,f.a);double u=inv*dot(s,h);if(u<0||u>1)continue;
   V q=cross(s,e1);double v=inv*dot(d,q);if(v<0||u+v>1)continue;
   double distance=inv*dot(e2,q);if(distance>1e-10&&distance<best)best=distance;
  }
 }
};
int main(int argc,char** argv){
 try {
  if(argc!=13)throw std::runtime_error("mesh output source_N radius_m spread_rad standoff_m Cd aim_z aim_lateral grid angles");
  Mesh m;std::ifstream file(argv[1],std::ios::binary);uint64_t count=0;
  file.read(reinterpret_cast<char*>(&count),sizeof(count));
  if(!file||count<1||count>5000000)throw std::runtime_error("Invalid triangle file");
  m.t.resize(count);file.read(reinterpret_cast<char*>(m.t.data()),count*sizeof(Tri));
  if(!file)throw std::runtime_error("Truncated triangle file");
  m.order.resize(count);std::iota(m.order.begin(),m.order.end(),0);m.build(0,count);
  double source=std::stod(argv[3]),radius=std::stod(argv[4]),spread=std::stod(argv[5]);
  double standoff=std::stod(argv[6]),cd=std::stod(argv[7]),height=std::stod(argv[8]),lateral=std::stod(argv[9]);
  int grid=std::stoi(argv[10]),angles=std::stoi(argv[11]);double center_x=std::stod(argv[12]);
  std::ofstream out(argv[2]);out<<std::setprecision(14);
  out<<"yaw_rad,force_n,cp_x_m,cp_y_m,cp_z_m,intercepted_momentum_n\n";
  const double pi=std::acos(-1.);
  for(int a=0;a<angles;++a){
   double yaw=2*pi*a/angles;V d={std::cos(yaw),std::sin(yaw),0},side={-d[1],d[0],0};
   double up=1e30,down=-1e30;
   for(const auto& tri:m.t)for(V p:{tri.a,tri.b,tri.c}){double z=dot(p,d);up=std::min(up,z);down=std::max(down,z);}
   double plane=up-standoff,extent=radius+std::tan(spread)*(down-plane),step=2*extent/grid;
   double center=dot(V{center_x,0,0},side)+lateral;
   double momentum=0;V weighted={0,0,0};
   for(int i=0;i<grid;++i)for(int j=0;j<grid;++j){
    double u=-extent+(i+.5)*step,v=-extent+(j+.5)*step;
    V p=add(mul(d,plane),add(mul(side,center+u),V{0,0,height+v}));
    double nearest=1e30;m.hit(0,p,d,nearest);if(nearest==1e30)continue;
    double r=radius+std::tan(spread)*nearest;if(u*u+v*v>r*r)continue;
    double weight=source/(pi*r*r)*step*step;
    momentum+=weight;weighted=add(weighted,mul(add(p,mul(d,nearest)),weight));
   }
   // A single first-hit ray cannot transfer more than the source budget in
   // this model. Small quadrature/axial-profile excesses are normalized.
   double captured=std::min(source,momentum),force=.5*cd*captured;
   V cp=momentum>0?mul(weighted,1/momentum):V{center_x,0,height};
   out<<yaw<<','<<force<<','<<cp[0]<<','<<cp[1]<<','<<cp[2]<<','<<captured<<'\n';
  }
 } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
