// Luogu P3376 【模板】网络最大流
#include <iostream>
#include <algorithm>
#include <limits>
#include <queue>
#include <vector>
using namespace std;

using LL = long long;
const LL INF = numeric_limits<LL>::max() / 4;
int n, m, S, T;
struct Edge { int to; LL cap; };
vector<Edge> e;
vector<vector<int>> g;
vector<int> d,cur;

void add(int a, int b, LL cap) {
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
LL dfs(int u, LL limit) {
  if (u == T) return limit;
  for (int &p = cur[u]; p < static_cast<int>(g[u].size()); ++p) {
    int id = g[u][p], v = e[id].to;
    if (d[v] == d[u] + 1 && e[id].cap > 0) {
      LL f = dfs(v, min(limit, e[id].cap));
      if (f == 0) continue;
      e[id].cap -= f;
      e[id ^ 1].cap += f;
      return f; //保留当前下标，下次可继续使用这条边的剩余容量
    }
  }
  return 0;
}
LL dinic() {
  LL flow = 0;
  while (bfs()) {
    fill(cur.begin(), cur.end(), 0);
    while (LL f = dfs(S, INF)) flow += f;
  }
  return flow;
}
int main() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  cin >> n >> m >> S >> T;
  g.assign(n + 1, {});
  d.assign(n + 1, 0); cur.assign(n + 1, 0);
  for (int i = 0; i < m; ++i) {
    int a, b;
    LL cap;
    cin >> a >> b >> cap;
    add(a, b, cap);
  }
  cout << dinic() << '\n';
  return 0;
}
