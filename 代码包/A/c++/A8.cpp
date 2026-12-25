#include <vector>
#include <iostream>
#include <cstring>
#include <algorithm>
using namespace std;

int main(){
    int n,m;
    scanf("%d",&n);
    vector<int> a(n+1),s(n+1);
    for(int i=1;i<=n;i++){
      scanf("%d",&a[i]);
        s[i]=s[i-1]+a[i];
    }

    scanf("%d",&m);
    for(int i=1;i<=m;i++){
        int l,r; scanf("%d%d",&l,&r);
        printf("%d\n",s[r]-s[l-1]);
    }
}
