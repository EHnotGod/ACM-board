// Luogu P3386 【模板】二分图最大匹配
#include <iostream>
#include <algorithm>
#include <vector>
using namespace std;

int n, m, k;
vector<vector<int>> g;
vector<int> match; //match[v] 为右部点 v 匹配的左部点
vector<bool> vis;

bool augment(int u) {
  for (int v : g[u]) {
    if (vis[v]) continue;
    vis[v] = true;
    if (match[v] == 0 || augment(match[v])) {
      match[v] = u;
      return true;
    }
  }
  return false;
}
int main() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  cin >> n >> m >> k;
  g.assign(n + 1, {});
  match.assign(m + 1, 0); vis.assign(m + 1, false);

  for (int i = 0; i < k; ++i) {
    int u, v;
    cin >> u >> v;
    g[u].push_back(v);
  }
  int answer = 0;
  for (int u = 1; u <= n; ++u) {
    fill(vis.begin(), vis.end(), false);
    if (augment(u)) ++answer;
  }
  cout << answer << '\n';
  return 0;
}
