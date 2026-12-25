// Luogu P3386 【模板】二分图最大匹配
#include <iostream>
#include <algorithm>
#include <queue>
#include <vector>
using namespace std;

const int INF = 1000000000;
int n, m, k, S, T;
struct Edge { int to, cap; };
vector<Edge> e;
vector<vector<int>> g;
vector<int> d,cur;

void add(int a, int b, int cap) {
  int id = static_cast<int>(e.size());
  e.push_back({b, cap});
  e.push_back({a, 0});
  g[a].push_back(id);
  g[b].push_back(id ^ 1);
}
bool bfs() {
  fill(d.begin(), d.end(), -1);
  queue<int> q;
  q.push(S);
  d[S] = 0;
  while (!q.empty()) {
    int u = q.front(); q.pop();
    for (int id : g[u]) {
      int v = e[id].to;
      if (d[v] == -1 && e[id].cap > 0) {
        d[v] = d[u] + 1;
        q.push(v);
      }
    }
  }
  return d[T] != -1;
}
int dfs(int u, int limit) {
  if (u == T) return limit;
  for (int &p = cur[u]; p < static_cast<int>(g[u].size()); ++p) {
    int id = g[u][p], v = e[id].to;
    if (d[v] == d[u] + 1 && e[id].cap > 0) {
      int f = dfs(v, min(limit, e[id].cap));
      if (f == 0) continue;
      e[id].cap -= f;
      e[id ^ 1].cap += f;
      return f;
    }
  }
  return 0;
}
int dinic() {
  int flow = 0;
  while (bfs()) {
    fill(cur.begin(), cur.end(), 0);
    while (int f = dfs(S, INF)) flow += f;
  }
  return flow;
}
int main() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  cin >> n >> m >> k;

  S = 0;
  T = n + m + 1;
  g.assign(T + 1, {});
  d.assign(T + 1, 0); cur.assign(T + 1, 0);
  for (int i = 0; i < k; ++i) {
    int u, v;
    cin >> u >> v;
    add(u, v + n, 1);
  }
  for (int u = 1; u <= n; ++u) add(S, u, 1);
  for (int v = 1; v <= m; ++v) add(v + n, T, 1);
  cout << dinic() << '\n';
  return 0;
}
