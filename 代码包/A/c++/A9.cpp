#include <vector>
#include <algorithm>
#include <iostream>
using namespace std;

int main(){
  int n,m;
  cin>>n>>m;
  vector<vector<int>> a(n+1,vector<int>(m+1));
  vector<vector<int>> b(n+1,vector<int>(m+1));
  for(int i=1; i<=n; i++)
    for(int j=1; j<=m; j++){
      cin>>a[i][j];
      b[i][j]=b[i][j-1]+b[i-1][j]-b[i-1][j-1]+a[i][j];
    }

  int ans=0;
  for(int l=1;l<=min(n,m);l++)
    for(int i=l; i<=n; i++)
      for(int j=l; j<=m; j++)
        if(b[i][j]-b[i-l][j]-b[i][j-l]+b[i-l][j-l]==l*l)
          ans=l;
  cout<<ans;
}
