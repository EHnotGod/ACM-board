#include<bits/stdc++.h>
using namespace std;

int n,m;

int main(){
  cin>>n>>m;
  vector<int> v,w,path;
  vector<vector<int>> f;
  v.assign(n + 1, 0);
  w.assign(n + 1, 0);
  path.assign(n + 1, 0);
  f.assign(n + 2, vector<int>(m + 1, 0));
  for(int i=1;i<=n;i++)cin>>v[i]>>w[i];

  for(int i=n;i>=1;i--){
    for(int j=0;j<=m;j++){
      f[i][j]=f[i+1][j];
      if(j>=v[i])f[i][j]=max(f[i][j],f[i+1][j-v[i]]+w[i]);
    }
  }

  int j=m,cnt=0;
  for(int i=1;i<=n;i++){
    if(j>=v[i]&&f[i][j]==f[i+1][j-v[i]]+w[i]){
      path[++cnt]=i;
      j-=v[i];
    }
  }
  cout<<cnt<<endl;
  for(int i=1;i<=cnt;i++) cout<<path[i]<<" ";
}
