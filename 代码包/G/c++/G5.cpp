#include <iostream>
#include <cstring>
#include <algorithm>
#include <vector>
using namespace std;

vector<unsigned char> vis; //划掉合数
vector<int> prim; //记录质数，第 0 项为空位

void get_prim(int n){ //线性筛法
  for(int i=2; i<=n; i++){
    if(!vis[i]) prim.push_back(i);
    for(int j=1; j<static_cast<int>(prim.size())&&1ll*i*prim[j]<=n; j++){
      vis[i*prim[j]] = 1;
      if(i%prim[j] == 0) break;
    }
  }
}
int main(){
    int n, q, k;
    scanf("%d %d", &n, &q);
    vis.assign(n+1,0);
    prim.assign(1,0);
    get_prim(n);
    while(q--){
        scanf("%d", &k);
        printf("%d\n", prim[k]);
    }
    return 0;
}
