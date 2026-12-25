# E3 最长公共子串

[总目录](../../../readme.md) · [动态规划](../README.md)

[C++](../../../代码包/E/c%2B%2B/E3.cpp) · [Python](../../../代码包/E/py/E3.py)

## 题目情境

**题目描述**

给出一个长度为$n(n\le 5000)$ 的字符串序列。请输出这个序列的**最长公共子串**及其长度。

**输入格式**

输入两个字符串（代码里忽略了这个）。

**输出格式**

输出一个整数表示最长公共子串的长度，

## 算法解析：

最长公共子串：$f[i][j]$ 表示以 $a[i]$、$b[j]$ 结尾的最长公共子串长度。若 $a[i]==b[j]$，$f[i][j]=f[i-1][j-1]+1$；否则 $f[i][j]=0$（子串要求连续，一旦不等就断开）。答案取所有 $f[i][j]$ 的最大值。复杂度 $O(n^2)$。

![image-20250418142032244](images/E3-1.png)

![image-20250418142022435](images/E3-2.png)

## Python代码实现

```python
a = "BCCABCCB"
b = "AACCAB"
m = len(a)
n = len(b)
f = [[0] * (n + 1) for _ in range(m + 1)]
ans = 0
for i in range(1, m + 1):
    for j in range(1, n + 1):
        if a[i - 1] == b[j - 1]:
            f[i][j] = f[i - 1][j - 1] + 1
        else:
            f[i][j] = 0
        ans = max(ans, f[i][j])
print(ans)
```

## C++代码实现

```cpp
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
```
