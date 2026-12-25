#include <vector>
#include <iostream>
#include <cstring>
using namespace std;

typedef long long LL;

int main(){
  int n;
  cin>>n;
  vector<int> a(n+1),b(n+1);
  for(int i=1; i<=n; i++) cin>>a[i];
  for(int i=1; i<=n; i++) b[i]=a[i]-a[i-1];

  LL p=0, q=0;
  for(int i=2; i<=n; i++)
    if(b[i]>0) p+=b[i];
    else q+=abs(b[i]);

  cout<<max(p,q)<<'\n'<<abs(p-q)+1;
}
