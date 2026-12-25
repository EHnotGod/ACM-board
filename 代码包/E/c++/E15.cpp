#include<iostream>
#include<cstring>
#include <array>
#include <vector>
using namespace std;


int main(){
  int n, k; cin >> n >> k;
  vector<int> w; w.assign(n + 1, 0);
  vector<vector<array<int, 2>>> f;
  f.assign(n + 1, vector<array<int, 2>>(k + 1, {0, 0}));
  for(int i=1; i<=n; i++) cin >> w[i];

  for(int j=0; j<=k; j++) f[0][j][1]=-1e6;

  for(int i=1; i<=n; i++)
  for(int j=1; j<=k; j++){
    f[i][j][0]=max(f[i-1][j][0], f[i-1][j][1]+w[i]);
    f[i][j][1]=max(f[i-1][j][1], f[i-1][j-1][0]-w[i]);
  }

  cout << f[n][k][0];
}
