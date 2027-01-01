#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
using V=std::vector<int>;
using VV=std::vector<V>;
struct Bits { uint64_t a=0,b=0; };
Bits bits(const V &v){Bits x; for(int k:v){if(k<64)x.a|=uint64_t(1)<<k;else x.b|=uint64_t(1)<<(k-64);}return x;}
int inter(Bits x,Bits y){return __builtin_popcountll(x.a&y.a)+__builtin_popcountll(x.b&y.b);}
bool has(Bits x,int k){return k<64?((x.a>>k)&1):((x.b>>(k-64))&1);}
V seg(const V &r,int a,int b){if(a<=b)return V(r.begin()+a,r.begin()+b+1);V v(r.begin()+b,r.begin()+a+1);std::reverse(v.begin(),v.end());return v;}
V cat(const V&a,const V&b){V v=a;v.insert(v.end(),b.begin(),b.end());return v;}
bool removefirst(V &v,int n){auto it=std::find(v.begin(),v.end(),n);if(it==v.end())return false;v.erase(it);return true;}
bool contains(const V &a,const V &b){return std::search(b.begin(),b.end(),a.begin(),a.end())!=b.end();}
double duration(const V &v,const double* tt){double t=0;for(size_t i=1;i<v.size();i++)t+=tt[v[i-1]*85+v[i]];return t;}
extern "C" int stress_eval(int nr,const int* offsets,const int* nodes,
 const int* tr_offsets,const int* tr_nodes,const int* pr_offsets,const int* pr_nodes,
 int n_od,const int* orig,const int* dest,const double* weights,const int* sp_offsets,const int* sp_nodes,const double* sp_cost,
 const double* tt,double* results){
  VV routes(nr),rev(nr),tr(nr*nr),pr(nr*nr);
  std::vector<std::array<int,85>> pm(nr);
  std::array<V,85> at;
  for(int i=0;i<nr;i++){routes[i]=V(nodes+offsets[i],nodes+offsets[i+1]);rev[i]=routes[i];std::reverse(rev[i].begin(),rev[i].end());pm[i].fill(-1);
    for(int q=0;q<(int)routes[i].size();q++){int n=routes[i][q];if(pm[i][n]<0){pm[i][n]=q;at[n].push_back(i);}}}
  for(int i=0;i<nr*nr;i++){tr[i]=V(tr_nodes+tr_offsets[i],tr_nodes+tr_offsets[i+1]);pr[i]=V(pr_nodes+pr_offsets[i],pr_nodes+pr_offsets[i+1]);}
  double total=0,served=0,att=0,eff=0;
  for(int od=0;od<n_od;od++){
    int o=orig[od],d=dest[od];double w=weights[od];total+=w;
    double best=1e100; V sp(sp_nodes+sp_offsets[od],sp_nodes+sp_offsets[od+1]);
    const V &oi=at[o],&di=at[d];
    if(oi.empty()||di.empty())continue;
    for(int i:oi)if(pm[i][d]>=0){double t=contains(sp,routes[i])||contains(sp,rev[i])?sp_cost[od]:duration(seg(routes[i],pm[i][o],pm[i][d]),tt);if(t<best)best=t;}
    V l,ln;bool has_ln=false;
    for(int i:oi){const V &cur=routes[i];int start=pm[i][o];
      for(int j:di){if(i==j||cur==routes[j])continue;const V &cur2=routes[j];int end2=pm[j][d];
        for(int point:tr[i*nr+j]){if(point==o||point==d)continue;int end=pm[i][point],start2=pm[j][point];
          V l1=seg(cur,start,end),l2=seg(cur2,start2,end2);
          if(inter(bits(l2),bits(l1))==1){
            if(l1.back()==l2.front()){removefirst(l1,l1.back());l=cat(l1,l2);}
            else if(l1.front()==l2.back()){removefirst(l2,l2.back());l=cat(l2,l1);}
            double t=duration(l,tt)+5;if(t<best)best=t;
          }
        }
        for(int k:pr[i*nr+j]){
          const V& rk=routes[k];if(rk==cur2||rk==cur)continue;
          const V& g1=tr[i*nr+k];const V& g2=tr[k*nr+j];Bits g1b=bits(g1);
          if(inter(g1b,bits(g2))==0)continue;
          V g2only;for(int p2:g2)if(!has(g1b,p2))g2only.push_back(p2);
          for(int p1:g1){int endinor=pm[i][p1];V l11=seg(cur,start,endinor);Bits s11=bits(l11);int startint=pm[k][p1];
            for(int p2:g2only){int endint=pm[k][p2];V l21=seg(rk,startint,endint);
              if(inter(s11,bits(l21))!=1)continue;
              int startindr=pm[j][p2];V l31=seg(cur2,startindr,end2);
              if(inter(bits(l21),bits(l31))!=1||inter(s11,bits(l31))!=0)continue;
              if(l11.empty()||l21.empty()||l31.empty())return 1;
              if(l11.back()==l21.front()){removefirst(l11,l11.back());s11=bits(l11);ln=cat(l11,l21);has_ln=true;}
              else if(l11.front()==l21.back()){if(!removefirst(l21,l11.back()))return 1;ln=cat(l21,l11);has_ln=true;}
              if(!has_ln||ln.empty())return 1;
              if(ln.back()==l31.front()){removefirst(l31,l31.front());ln=cat(ln,l31);}
              else if(ln.front()==l31.back()){removefirst(l31,l31.back());ln=cat(l31,ln);}
              double t=duration(ln,tt)+10;if(t<best)best=t;
            }
          }
        }
      }
    }
    if(best<1e7){served+=w;att+=best*w;eff+=w/std::max(best,1e-9);}
  }
  results[0]=100*served/total;results[1]=eff/total;results[2]=served>0?att/served:std::numeric_limits<double>::quiet_NaN();return 0;
}
