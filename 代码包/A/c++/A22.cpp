#include <vector>
#include <iostream>
#include <cstring>
#include <algorithm>
using namespace std;

struct node{
  int w,s;
  bool operator<(const node &t) const{
    return w+s<t.w+t.s;
  }
};

int main(){
  int n; cin>>n;
  vector<node> a(n+1);
  for(int i=1; i<=n; i++)
    cin>>a[i].w>>a[i].s;
  sort(a.begin()+1,a.end());

  int res=-2e9, t=0;
  for(int i=1; i<=n; i++){
    res=max(res,t-a[i].s);
    t+=a[i].w;
  }
  cout<<res<<endl;
}
