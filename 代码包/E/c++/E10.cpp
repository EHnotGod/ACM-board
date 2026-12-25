// 分组背包，每组最多选一个
#include <bits/stdc++.h>
using namespace std;

int main() {
  int V,n;
  cin >> V >> n;
  map<int, vector<pair<int,int>>> groups;
  for (int i=0; i<n; ++i) {
    int v,w,id;
    cin >> v >> w >> id;
    groups[id].push_back({v,w});
  }
  vector<vector<long long>> f;
  f.assign(groups.size()+1, vector<long long>(V+1,0));
  int i=0;
  for (const auto &[id, items] : groups) {
    ++i;
    f[i]=f[i-1]; //这一组不选物品
    for (int j=0; j<=V; ++j)
      for (auto [v,w] : items)
        if (j>=v) f[i][j]=max(f[i][j],f[i-1][j-v]+w);
  }
  cout << f[i][V] << '\n';
}
