//洛谷P3374
#include<bits/stdc++.h>
using namespace std;
#define endl "\n"
#define range(i, a, b) for (int i = (a); i < (b); ++i)
#define lc (p<<1)
#define rc (p<<1|1)
struct SegmentTree {
  struct node {
      int l, r, sum;
  };
  vector<node> tr;

  explicit SegmentTree(const vector<int>& w) {
    int n = w.size() - 1;
    tr.assign(n * 4 + 5, node{});
    build(1, 1, n, w);
  }

  void build(int p, int l, int r, const vector<int>& w) {
      tr[p].l = l;
      tr[p].r = r;
      tr[p].sum = w[l];
      if (l == r) return;
      int m = (l + r) / 2;
      build(lc, l, m, w);
      build(rc, m + 1, r, w);
      tr[p].sum = tr[lc].sum + tr[rc].sum;
  }

  // 点修改（从根递归进入）
  void update(int p, int x, int k) {
      if (tr[p].l == x && tr[p].r == x) {
          tr[p].sum += k;
          return;
      }
      int m = (tr[p].l + tr[p].r) / 2;
      if (x <= m) update(lc, x, k);
      else update(rc, x, k);
      tr[p].sum = tr[lc].sum + tr[rc].sum;
  }

  int query(int p, int x, int y) {
      if (x <= tr[p].l && tr[p].r <= y) return tr[p].sum;
      int m = (tr[p].l + tr[p].r) / 2;
      int sum = 0;
      if (x <= m) sum += query(lc, x, y);
      if (y > m)  sum += query(rc, x, y);
      return sum;
  }
  void update(int x, int k) { update(1, x, k); }
  int query(int x, int y) { return query(1, x, y); }
};
#undef lc
#undef rc

int main(){
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    int n, m;
    cin >> n >> m;
    vector<int> w(n + 1);
    range(i, 0, n){
        cin >> w[i + 1];
    }
    SegmentTree seg(w);
    range(i, 0, m){
        int op; cin >> op;
        int x, y, k;
        if (op == 1){
            cin >> x >> k;  // 单点更新
            seg.update(x, k);
        }
        else{
            cin >> x >> y;  // 区间查询
            cout << seg.query(x, y) << endl;
        }
    }
}
