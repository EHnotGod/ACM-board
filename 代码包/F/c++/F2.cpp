#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
using namespace std;

void get_d(const string& s,vector<int>& d){
  int n=s.size()-2;
  for(int i=1,l=0,r=0;i<=n;i++){
    d[i]=i<=r ? min(d[l+r-i],r-i+1) : 1;
    while(s[i-d[i]]==s[i+d[i]]) d[i]++;
    if(i+d[i]-1>r) l=i-d[i]+1,r=i+d[i]-1;
  }
}
int main(){
  string a; cin>>a;
  // 改造串，并在两端放置不同的哨兵。
  string s="^#";
  s.reserve(2*a.size()+3);
  for(char c:a) s+=c,s+='#';
  s+='$';
  vector<int> d(s.size()); // 按改造后的串长分配回文半径
  get_d(s,d);
  int ans=0;
  for(int i=1;i+1<(int)s.size();i++) ans=max(ans,d[i]-1);
  cout<<ans<<'\n';
  return 0;
}
