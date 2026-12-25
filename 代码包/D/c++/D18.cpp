// Luogu P3381 【模板】最小费用最大流
#include <iostream>
#include <algorithm>
#include <limits>
#include <queue>
#include <vector>
using namespace std;

using LL = long long;
const LL INF = numeric_limits<LL>::max() / 4;
int n, m, S, T;
struct Edge { int to; LL cap, cost; };
vector<Edge> e;
vector<vector<int>> g;
vector<LL> d,mf;
LL flow,cost;
vector<int> pre;
vector<bool> vis;

void add(int a, int b, LL cap, LL w) {
  int id = static_cast<int>(e.size());
  e.push_back({b, cap, w});
  e.push_back({a, 0, -w});
  g[a].push_back(id);
  g[b].push_back(id ^ 1);
}
bool spfa() {
  fill(d.begin(), d.end(), INF);
  fill(mf.begin(), mf.end(), 0);
  fill(vis.begin(), vis.end(), false);
  queue<int> q;
  q.push(S);
  d[S] = 0;
  mf[S] = INF;
  vis[S] = true;
  while (!q.empty()) {
    int u = q.front(); q.pop();
    vis[u] = false;
    for (int id : g[u]) {
      int v = e[id].to;
      if (e[id].cap > 0 && d[v] > d[u] + e[id].cost) {
        d[v] = d[u] + e[id].cost;
        pre[v] = id;
        mf[v] = min(mf[u], e[id].cap);
        if (!vis[v]) {
          q.push(v);
          vis[v] = true;
        }
      }
    }
  }
  return mf[T] > 0;
}
void EK() {
  while (spfa()) {
    for (int v = T; v != S; ) {
      int id = pre[v];
      e[id].cap -= mf[T];
      e[id ^ 1].cap += mf[T];
      v = e[id ^ 1].to;
    }
    flow += mf[T];
    cost += mf[T] * d[T];
  }
}
int main() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  cin >> n >> m >> S >> T;
  g.assign(n + 1, {});
  d.assign(n + 1, 0); mf.assign(n + 1, 0);
  pre.assign(n + 1, 0); vis.assign(n + 1, false);
  for (int i = 0; i < m; ++i) {
    int a, b;
    LL cap, w;
    cin >> a >> b >> cap >> w;
    add(a, b, cap, w);
  }
  EK();
  cout << flow << ' ' << cost << '\n';
  return 0;
}
