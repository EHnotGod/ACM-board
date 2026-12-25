#include <iostream>
#include <vector>
using namespace std;

int main(){
  int n;
  cin >> n;
  vector<long long> f;
  f.assign(n+1,0);
  f[0] = 1;
  for(int i = 1; i <= n; i++)
    f[i] = f[i-1]*(4*i-2)/(i+1);
  cout << f[n] << endl;
  return 0;
}
