// 优化决策+优化空间
#include <iostream>
#include <cstring>
#include <algorithm>
#include <vector>
using namespace std;

int n, m;

int main(){
  scanf("%d%d",&n,&m);
  vector<int> v,w;
  v.assign(n + 1, 0);
  w.assign(n + 1, 0);
  vector<long long> f;
  f.assign(m + 1, 0);
  for(int i=1; i<=n; i++)
    scanf("%d%d",&v[i],&w[i]);  //费用，价值

  for(int i=1; i<=n; i++)       //枚举物品
    for(int j=v[i]; j<=m; j++)  //枚举体积
      f[j]=max(f[j],f[j-v[i]]+w[i]);

  printf("%lld\n",f[m]);
}
