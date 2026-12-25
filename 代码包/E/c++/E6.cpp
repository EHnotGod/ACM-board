// 二进制分组优化
#include<iostream>
#include <vector>
using namespace std;

int n,m,a,b,s;

int main(){
  cin>>n>>m;
  vector<int> v,w,f;
  v.assign(1, 0);
  w.assign(1, 0);
  f.assign(m + 1, 0);

  int cnt=0;
  for(int i=1;i<=n;i++){
    cin>>b>>a>>s;
    for(int j=1;j<=s;j<<=1){
      ++cnt; v.push_back(j*a); w.push_back(j*b);
      s-=j;
    }
    if(s){ ++cnt; v.push_back(s*a); w.push_back(s*b); }
  }

  for(int i=1;i<=cnt;i++)
    for(int j=m;j>=v[i];j--)
      f[j]=max(f[j],f[j-v[i]]+w[i]);
  cout<<f[m];
}
