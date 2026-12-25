#include <iostream>
#include <vector>
using namespace std;

using LL = long long;
using Matrix = vector<vector<LL>>;
const LL mod=1000000007;

Matrix mul(const Matrix& a,const Matrix& b){
  int n=static_cast<int>(a.size());
  Matrix res(n,vector<LL>(n,0));
  for(int i=0;i<n;i++)
    for(int k=0;k<n;k++)
      for(int j=0;j<n;j++)
        res[i][j]=(res[i][j]+a[i][k]*b[k][j])%mod;
  return res;
}
Matrix quickpow(Matrix a,LL k){
  int n=static_cast<int>(a.size());
  Matrix res(n,vector<LL>(n,0));
  for(int i=0;i<n;i++) res[i][i]=1;
  while(k){
    if(k&1) res=mul(res,a);
    a=mul(a,a);
    k>>=1;
  }
  return res;
}
int main(){
  ios::sync_with_stdio(false); cin.tie(nullptr);
  int n; LL k; cin>>n>>k;
  Matrix a;
  a.assign(n,vector<LL>(n,0));
  for(auto& row:a)
    for(LL& value:row){
      cin>>value;
      value=(value%mod+mod)%mod;
    }
  Matrix res=quickpow(a,k);
  for(const auto& row:res){
    for(LL value:row) cout<<value<<' ';
    cout<<'\n';
  }
}
