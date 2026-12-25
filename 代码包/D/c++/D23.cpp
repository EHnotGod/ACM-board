// 2-SAT+tarjan O(n+m)
#include<bits/stdc++.h>
using namespace std;

int n,m;
vector<vector<int>> g;
vector<int> dfn,low,stk,scc;
int tim,cnt;

void add(int a,int b){
  g[a].push_back(b);
}
void tarjan(int x){
  dfn[x]=low[x]=++tim;
  stk.push_back(x);
  for(int y:g[x]){
    if(!dfn[y]){
      tarjan(y);
      low[x]=min(low[x],low[y]);
    }
    else if(!scc[y]) low[x]=min(low[x],dfn[y]);
  }
  if(low[x]==dfn[x]){
    ++cnt;
    int y;
    do{
      y=stk.back();
      stk.pop_back();
      scc[y]=cnt;
    }while(y!=x);
  }
}
int main(){
  scanf("%d%d",&n,&m);
  g.resize(2*n+1);
  dfn.resize(2*n+1);
  low.resize(2*n+1);
  scc.resize(2*n+1);
  stk.reserve(2*n);
  for(int i,a,j,b;m--;){
    scanf("%d%d%d%d",&i,&a,&j,&b);
    int xi=i+(a?0:n),xj=j+(b?0:n); //i表示真，i+n表示假
    int xi_neg=i+(a?n:0),xj_neg=j+(b?n:0);
    add(xi_neg,xj);
    add(xj_neg,xi);
  }
  for(int i=1;i<=2*n;i++)if(!dfn[i]) tarjan(i);
  for(int i=1;i<=n;i++)if(scc[i]==scc[i+n]){
    puts("IMPOSSIBLE");
    return 0;
  }
  puts("POSSIBLE");
  for(int i=1;i<=n;i++)printf("%d ",scc[i]<scc[i+n]);
  return 0;
}
