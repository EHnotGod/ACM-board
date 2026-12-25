#include <bits/stdc++.h>
using namespace std;
int n, m;
vector<int> d, vis, cnt;
struct Edge {
    int v, w;
};
vector<vector<Edge>> g;
bool spfa() { // 判负环
    d.assign(n + 1, 0x3f3f3f3f); d[1] = 0;
    vis.assign(n + 1, 0);
    cnt.assign(n + 1, 0);
    queue<int> q;
    q.push(1);
    vis[1] = 1; // 在队中
    while (!q.empty()) {
        int u = q.front(); q.pop();
        vis[u] = 0;
        for (auto &e : g[u]) {
            int v = e.v, w = e.w;
            if (d[v] > d[u] + w) { // 松弛
                d[v] = d[u] + w;
                cnt[v] = cnt[u] + 1; // 边数
                if (cnt[v] >= n) return true; // 有负环
                if (!vis[v]) {
                    q.push(v);
                    vis[v] = 1;
                }
            }
        }
    }
    return false;
}

int main() {
    int T;
    scanf("%d", &T);
    while (T--) {
        scanf("%d%d", &n, &m);
        g.assign(n + 1, {});
        for (int i = 1; i <= m; i++) {
            int u, v, w;
            scanf("%d%d%d", &u, &v, &w);
            g[u].push_back({v, w});
            if (w >= 0) g[v].push_back({u, w});
        }
        puts(spfa() ? "YES" : "NO");
    }
}
