# A4 高精度除法

[总目录](../../../readme.md) · [基础算法](../README.md)

[C++](../../../代码包/A/c%2B%2B/A4.cpp) · [Python](../../../代码包/A/py/A4.py)

## 题目情境

题目链接：https://www.luogu.com.cn/problem/P1480

**题目描述**

输入两个整数 *a*,*b*，输出它们的商。

**输入格式**

两行，第一行是被除数a，第二行是除数b。

0 ≤ *a* ≤ $10^{5000}$，1 ≤*b*≤ $10^{9}$

**输出格式**

一行，商的整数部分。

**输入输出样例**

输入 #1

```
2
1
```

输出 #1

```
1
```
## 算法解析

高精度/低精度步骤：
1. 高精度数以字符串读入
2. 翻转存入整型数组A
3. 高位到低位逐位计算，存商求余
4. 高位到低位输出数组C
此算法的除数要求不能是高精度的
时间复杂度O($n$)

## Python代码实现

```python
a = int(input())
b = int(input())
print(a // b)
```

## C++代码实现

```cpp
#include <string>
#include <vector>
#include <iostream>
#include <cstring>
#include <algorithm>
using namespace std;

int b;
int len;

void div(const vector<int>& a,int b,vector<int>& c){ //a/b=c
    long long t=0;
    for(int i=len;i>=1;i--){
        t=t*10+a[i];  //被除数
        c[i]=t/b;     //存商
        t%=b;         //余数
    }
    while(c[len]==0&&len>1) len--; //去0
}
int main(){
    string A; cin>>A>>b; len=A.size();
    vector<int> a(len+1),c(len+1);
    for(int i=1;i<=len;i++) a[i]=A[len-i]-'0';
    div(a,b,c);
    for(int i=len;i;i--) cout<<c[i];
    return 0;
}
```
