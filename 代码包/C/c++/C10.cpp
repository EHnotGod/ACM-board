// 交替建树 970ms
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <array>
#define lc t[p].l
#define rc t[p].r
#include <vector>
using namespace std;

struct KDTree{
  double ans=2e18;
  int root=0,cur=0; //root根,cur当前节点
  struct KD{     //KD树节点信息
    int l,r;     //左右孩子
    array<double, 2> v; //点的坐标值
    array<double, 2> L,U; //子树区域的坐标范围
  };
  vector<KD> t;

  explicit KDTree(int n): t(n + 1){}

  void pushup(int p){ //更新p子树区域的坐标范围
    for(int i=0;i<2;i++){
      t[p].L[i]=t[p].U[i]=t[p].v[i];
      if(lc)
        t[p].L[i]=min(t[p].L[i],t[lc].L[i]),
        t[p].U[i]=max(t[p].U[i],t[lc].U[i]);
      if(rc)
        t[p].L[i]=min(t[p].L[i],t[rc].L[i]),
        t[p].U[i]=max(t[p].U[i],t[rc].U[i]);
    }
  }
  int build(int l,int r,int k){ //交替建树
    if(l>r) return 0;
    int m=(l+r)>>1;
    nth_element(t.begin()+l,t.begin()+m,t.begin()+r+1,
      [k](const KD &a,const KD &b){return a.v[k]<b.v[k];}); //中位数
    t[m].l=build(l,m-1,k^1);
    t[m].r=build(m+1,r,k^1);
    pushup(m);
    return m;
  }
  double sq(double x){return x*x;}
  double dis(int p){ //当前点到p点的距离
    double s=0;
    for(int i=0;i<2;i++)
      s+=sq(t[cur].v[i]-t[p].v[i]);
    return s;
  }
  double dis2(int p){ //当前点到p子树区域的最小距离
    if(!p) return 2e18;
    double s=0;
    for(int i=0;i<2;++i)
      s+=sq(max(t[cur].v[i]-t[p].U[i],0.0))+
         sq(max(t[p].L[i]-t[cur].v[i],0.0));
    return s;
  }
  void query(int p){ //查询当前点的最小距离
    if(!p) return;
    if(p!=cur) ans=min(ans,dis(p));
    double dl=dis2(lc),dr=dis2(rc);
    if(dl<dr){
      if(dl<ans) query(lc);
      if(dr<ans) query(rc);
    }
    else{
      if(dr<ans) query(rc);
      if(dl<ans) query(lc);
    }
  }
  void build(){
    root=build(1,(int)t.size()-1,0);
  }
  double closestPair(){
    ans=2e18;
    for(cur=1;cur<(int)t.size();cur++) query(root);
    return sqrt(ans);
  }
};
int main(){
  int n;
  scanf("%d",&n);
  KDTree tree(n);
  for(int i=1; i<=n; i++)
    scanf("%lf%lf",&tree.t[i].v[0],&tree.t[i].v[1]);
  tree.build();
  printf("%.4lf\n",tree.closestPair());
}
