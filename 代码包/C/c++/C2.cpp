// 树状数组 区修+点查 O(nlogn)
#include<bits/stdc++.h>
using namespace std;

int n,m;

struct BIT{
  vector<int> s; //差分的区间和
  explicit BIT(int size) { s.assign(size + 1, 0); }
  void change(int x,int w){
    for(;x<(int)s.size();x+=x&-x) s[x]+=w;
  }
  int query(int x){
    int res=0;
    for(;x;x-=x&-x) res+=s[x];
    return res;
  }
};
int main(){
  ios::sync_with_stdio(0);
  cin>>n>>m; int op,x,y,k;
  vector<int> a; a.assign(n + 1, 0);
  BIT T(n);
  for(int i=1;i<=n;i++) cin>>a[i];
  for(int i=1;i<=m;i++){
    cin>>op>>x;
    if(op==1){
      cin>>y>>k;
      T.change(x,k);
      T.change(y+1,-k); //差分
    }
    else cout<<T.query(x)+a[x]<<"\n";
  }
}
