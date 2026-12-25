//并查集 路径压缩
#include <iostream>
#include <cstring>
#include <algorithm>
#include <vector>
using namespace std;

int n,m,x,y,z;
struct DSU{
  vector<int> pa;
  explicit DSU(int n){
    pa.resize(n + 1);
    for(int i=0;i<=n;i++) pa[i]=i;
  }
  int find(int x){
    if(pa[x]==x) return x;
    return pa[x]=find(pa[x]);
  }
  void unset(int x,int y){
    pa[find(x)]=find(y);
  }
};
int main(){
  cin>>n>>m;
  DSU dsu(n);
  while(m --){
    cin>>z>>x>>y;
    if(z==1) dsu.unset(x,y);
    else{
      if(dsu.find(x)==dsu.find(y)) puts("Y");
      else puts("N");
    }
  }
}
