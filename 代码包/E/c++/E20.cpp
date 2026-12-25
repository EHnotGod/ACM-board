// 单调队列优化区间最大值转移，O(n)
#include <bits/stdc++.h>
using namespace std;

int main() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  int n,L,R;
  cin >> n >> L >> R;
  vector<int> a,q;
  vector<long long> f;
  a.assign(n+1,0);
  q.assign(n+1,0);
  const long long NEG=-(1LL<<60);
  f.assign(n+1,NEG);
  for (int i=0; i<=n; ++i) cin >> a[i];
  f[0]=a[0];
  int h=0,t=0;
  for (int i=1; i<=n; ++i) {
    int j=i-L; //新进入候选区间的状态
    if (j>=0 && f[j]!=NEG) {
      while (h<t && f[q[t-1]]<=f[j]) --t;
      q[t++]=j;
    }
    while (h<t && q[h]<i-R) ++h;
    if (h<t) f[i]=f[q[h]]+a[i];
  }
  long long ans=NEG;
  for (int i=max(0,n-R+1); i<=n; ++i) ans=max(ans,f[i]);
  cout << ans << '\n';
}
