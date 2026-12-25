#include <bits/stdc++.h>
using namespace std;

typedef long long LL;
const LL MOD = 1e9 + 7;

LL circle(int n) { // 圆排列 (n-1)!
  LL res = 1;
  for (int i = 2; i < n; i++) res = res * i % MOD;
  return res;
}

LL derange(int n) { // 错排数 D_n
  vector<LL> d(n + 1);
  d[0] = 1; d[1] = 0;
  for (int i = 2; i <= n; i++)
    d[i] = (i - 1) * (d[i - 1] + d[i - 2]) % MOD;
  return d[n];
}

int main() {
  int n;
  cin >> n;
  cout << "圆排列: " << circle(n) << "\n";
  cout << "错排数: " << derange(n) << "\n";
  return 0;
}
