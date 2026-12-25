// 树的直径 正负边权 树形DP O(n)
#include<bits/stdc++.h>
using namespace std;

int n,mxd;
vector<int> d; //d[u]从u点向下走的最长距离
vector<vector<pair<int,int>>> e;

void dfs(int u,int fa){
  for(auto [v,w]:e[u]){
    if(v==fa) continue;
    dfs(v,u);
    mxd=max(mxd,d[u]+w+d[v]); //拼凑直径
    d[u]=max(d[u],d[v]+w);    //更新d[u]
  }
}
int main(){
  cin>>n;
  e.assign(n+1,{}); d.assign(n+1,0);
  for(int i=1,x,y;i<n;i++){
    cin>>x>>y;
    e[x].emplace_back(y,1);
    e[y].emplace_back(x,1);
  }
  dfs(1,0);
  cout<<mxd;
}
