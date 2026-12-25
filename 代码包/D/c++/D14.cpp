#include<bits/stdc++.h>
using namespace std;

int n,m,a,b;
vector<vector<int>> e;
vector<int> to; //邻接表保存边编号，to[id] 保存终点
vector<pair<int,int>> bri;
vector<int> dfn,low;
int tim;

void add_edge(int a,int b){
  int id=static_cast<int>(to.size());
  e[a].push_back(id); to.push_back(b);
  e[b].push_back(id+1); to.push_back(a);
}

void tarjan(int x,int in_edge){
  dfn[x]=low[x]=++tim;
  for(int id:e[x]){
    if(in_edge!=-1&&id==(in_edge^1)) continue; //只跳过反向树边
    int y=to[id];
    if(!dfn[y]){ //若y未访问
      tarjan(y,id);
      low[x]=min(low[x],low[y]);
      if(low[y]>dfn[x]) bri.push_back({min(x,y),max(x,y)});
    }
    else
      low[x]=min(low[x],dfn[y]);
  }
}
int main(){
  ios::sync_with_stdio(false); cin.tie(nullptr);
  cin>>n>>m;
  e.assign(n+1,{}); dfn.assign(n+1,0); low.assign(n+1,0);
  to.reserve(2*m);
  for(int i=0;i<m;i++){
    cin>>a>>b;
    add_edge(a,b);
  }
  for(int i=1;i<=n;i++) if(!dfn[i])tarjan(i,-1);
  sort(bri.begin(),bri.end());
  for(auto [x,y]:bri) cout<<x<<" "<<y<<"\n";
}
