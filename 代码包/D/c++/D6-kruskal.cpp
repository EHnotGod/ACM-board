// Luogu P3366 【模板】最小生成树
#include <iostream>
#include <cstring>
#include <algorithm>
#include <vector>
using namespace std;

int n, m;
struct edge{
  int u,v,w;
  bool operator<(const edge &t)const
  {return w < t.w;}
};
vector<edge> e;
struct DSU{
  vector<int> fa;
  explicit DSU(int n){
    fa.resize(n+1);
    for(int i=0;i<=n;i++) fa[i]=i;
  }
  int find(int x){
    if(fa[x]==x) return x;
    return fa[x]=find(fa[x]);
  }
  bool unite(int x,int y){
    x=find(x),y=find(y);
    if(x==y) return false;
    fa[x]=y;
    return true;
  }
};
int ans,cnt;

bool kruskal(){
  sort(e.begin(),e.end());
  DSU dsu(n);
  for(int i=0; i<m; i++){
    if(dsu.unite(e[i].u,e[i].v)){
      ans+=e[i].w;
      cnt++;
    }
  }
  return cnt==n-1;
}
int main(){
  cin>>n>>m;
  e.resize(m);
  for(int i=0; i<m; i++)
    cin>>e[i].u>>e[i].v>>e[i].w;
  if(!kruskal()) puts("orz");
  else printf("%d\n",ans);
  return 0;
}
