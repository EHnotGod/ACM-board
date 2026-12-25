#include <bits/stdc++.h>
using namespace std;

using LL=long long;
vector<LL> s,f;
vector<int> q;

__int128 dy(int i,int j) {
  return (__int128)f[i]+(__int128)s[i]*s[i]-f[j]-(__int128)s[j]*s[j];
}
LL dx(int i,int j) { return s[i]-s[j]; }

int main() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  int n;
  LL L;
  while (cin >> n >> L) {
    s.assign(n+1,0);
    f.assign(n+1,0);
    q.assign(n+1,0);
    for (int i=1; i<=n; ++i) {
      LL c;
      cin >> c;
      s[i]=s[i-1]+c+1;
    }
    int h=0,t=1; //候选0已经入队
    for (int i=1; i<=n; ++i) {
      LL x=s[i]-L-1;
      while (h+1<t && dy(q[h+1],q[h])<=(__int128)2*x*dx(q[h+1],q[h])) ++h;
      int j=q[h];
      LL d=x-s[j];
      f[i]=(LL)((__int128)f[j]+(__int128)d*d);
      while (h+1<t && dy(q[t-1],q[t-2])*dx(i,q[t-1])>=dy(i,q[t-1])*dx(q[t-1],q[t-2])) --t;
      q[t++]=i;
    }
    cout << f[n] << '\n';
  }
}
