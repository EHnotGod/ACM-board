#include <iostream>
#include <cstring>
#include <algorithm>
#include <vector>
using namespace std;
int n,m,a,b,c;
vector<vector<int>> d;

void floyd(){
  for(int k=1; k<=n; k++)
    for(int i=1; i<=n; i++)
      for(int j=1; j<=n; j++)
        d[i][j]=min(d[i][j],d[i][k]+d[k][j]);
}
int main(){
  cin>>n>>m;
  d.assign(n+1,vector<int>(n+1,0x3f3f3f3f));
  for(int i=1; i<=n; i++)d[i][i]=0;
  for(int i=0; i<m; i++){
    cin>>a>>b>>c;
    d[a][b]=min(d[a][b],c); //重边
    d[b][a]=min(d[b][a],c); //无向图
  }
  floyd();
  for(int i=1;i<=n;i++){
    for(int j=1;j<=n;j++)
      printf("%d ",d[i][j]);
    puts("");
  }
  return 0;
}
