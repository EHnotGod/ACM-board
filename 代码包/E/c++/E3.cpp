#include<iostream>
#include<string>
#include <vector>
using namespace std;

string a="BCCABCCB";
string b="AACCAB";

int main(){
  vector<vector<int>> f;
  f.assign(a.size() + 1, vector<int>(b.size() + 1, 0));
  int ans=0;
  for(int i=1; i<=a.size(); i++){
    for(int j=1; j<=b.size(); j++){
      if(a[i-1]==b[j-1]) f[i][j]=f[i-1][j-1]+1;
      else f[i][j]=0;
      ans=max(ans,f[i][j]);
    }
  }
  printf("ans=%d\n",ans);
  return 0;
}
