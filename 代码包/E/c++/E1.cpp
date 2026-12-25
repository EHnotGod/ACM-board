#include <iostream>
#include <cstring>
#include <algorithm>
#include <vector>
using namespace std;

int n;
int len; //记录上升子序列长度

int main(){
  scanf("%d", &n);
  vector<int> a,b;
  a.assign(n, 0);
  b.assign(n + 1, 0);
  for(int i=0; i<n; i++) scanf("%d", &a[i]);

  b[0]=-2e9;                              //哨兵
  for(int i=0; i<n; i++)
    if(b[len]<a[i]) b[++len]=a[i];        //新数大于队尾数，则插入队尾
    else *lower_bound(b.begin()+1,b.begin()+len+1,a[i])=a[i]; //替换第一个大于等于a[i]的数(贪心)

  printf("%d\n", len);
}
