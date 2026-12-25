#include <iostream>
#include <algorithm>
#include <vector>
#include <array>
using namespace std;

int n;
vector<vector<int>> e;
vector<int> w,fa;
vector<array<int, 2>> f; //0不选,1选

void dfs(int u){
  f[u][1]=w[u];
  for(int v:e[u]){
    dfs(v);
    f[u][0]+=max(f[v][0],f[v][1]);
    f[u][1]+=f[v][0];
  }
}
int main(){
  cin>>n;
  e.assign(n + 1, vector<int>());
  w.assign(n + 1, 0);
  fa.assign(n + 1, 0);
  f.assign(n + 1, array<int, 2>{0, 0});
  for(int i=1;i<=n;i++) cin>>w[i];
  for(int i=0,a,b;i<n-1;i++){
    cin>>a>>b;
    e[b].push_back(a);
    fa[a]=true;
  }
  int root=1;
  while(fa[root]) root++;
  dfs(root);
  cout<<max(f[root][0],f[root][1]);
}
