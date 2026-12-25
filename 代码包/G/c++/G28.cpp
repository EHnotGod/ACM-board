// 线性基 O(63*n)
#include <iostream>
#include <cstring>
#include <algorithm>
#include <vector>
using namespace std;

typedef long long LL;
struct LinearBasis{
  vector<LL> p;

  LinearBasis():p(64,0){} //64 位整数的线性基

  void insert(LL x){ //贪心法
    for(int i=63;i>=0;--i){
      if(x>>i&1){  //x第i位为1
        if(!p[i]){ //不存在则加入
          p[i]=x;
          break;
        }
        x^=p[i];   //存在则异或
      }
    }
  }
  LL query() const{
    LL ans=0;
    for(int i=63;i>=0;i--) ans=max(ans,ans^p[i]);
    return ans;
  }
};
int main(){
  int n;
  scanf("%d",&n);
  LinearBasis basis;
  for(int i=0;i<n;i++){
    LL x; scanf("%lld",&x);
    basis.insert(x);
  }
  printf("%lld\n",basis.query());
}
