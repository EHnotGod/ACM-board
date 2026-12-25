#include<bits/stdc++.h>
using namespace std;

int n,m,a,b;
vector<vector<int>> e,d;
vector<int> to; //邻接表保存边编号，to[id] 保存终点
vector<int> dfn,low,stk;
int tim,top,cnt;

void add_edge(int a,int b){
  int id=static_cast<int>(to.size());
  e[a].push_back(id); to.push_back(b);
  e[b].push_back(id+1); to.push_back(a);
}

void tarjan(int x,int in_edge){
  dfn[x]=low[x]=++tim;stk[++top]=x;
  for(int id:e[x]){
    if(in_edge!=-1&&id==(in_edge^1)) continue; //只跳过反向树边
    int y=to[id];
    if(!dfn[y]){
      tarjan(y,id);
      low[x]=min(low[x],low[y]);
    }
    else low[x]=min(low[x],dfn[y]);
  }

  if(dfn[x]==low[x]){
    ++cnt;
    while(1){
      int y=stk[top--];
      d[cnt].push_back(y);
      if(x==y) break;
    }
  }
}
int main(){
  ios::sync_with_stdio(0),cin.tie(0),cout.tie(0);
  cin>>n>>m;
  e.assign(n+1,{}); d.assign(n+1,{});
  dfn.assign(n+1,0); low.assign(n+1,0); stk.assign(n+1,0);
  to.reserve(2*m);
  for(int i=0;i<m;i++){
    cin>>a>>b;
    add_edge(a,b);
  }
  for(int i=1;i<=n;i++)if(!dfn[i])tarjan(i,-1);
  cout<<cnt<<"\n";
  for(int i=1;i<=cnt;i++){
    cout<<d[i].size()<<" ";
    for(int j:d[i]) cout<<j<<" ";
    cout<<"\n";
  }
}
