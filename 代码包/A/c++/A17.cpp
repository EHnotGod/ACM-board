#include <vector>
#include <iostream>
#include <cstring>
#include <algorithm>
using namespace std;

int main(){
  int t; cin>>t;
  while(t--){
    int n; cin>>n;
    vector<int> a(n),b(n);
    for(int i=0; i<n; i++) cin>>a[i]>>b[i];
    sort(a.begin(),a.end()); sort(b.begin(),b.end());

    int x=a[n/2]-a[(n-1)/2]+1;
    int y=b[n/2]-b[(n-1)/2]+1;
    cout<<1LL*x*y<<'\n';
  }
  return 0;
}
