// 逆序枚举，优化空间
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
  vector<int> f;
  f.assign(m + 1, 0);
  for(int i=1; i<=n; i++)
    scanf("%d%d",&v[i],&w[i]);  //费用，价值

  for(int i=1; i<=n; i++)       //枚举物品
    for(int j=m; j>=v[i]; j--)  //枚举体积
      f[j]=max(f[j],f[j-v[i]]+w[i]);

  printf("%d\n",f[m]);
}
