#include <vector>
#include <cstdio>
using namespace std;

int main() {
    int n;
    scanf("%d", &n);
    vector<int> a(n+1),f(n+1),stk(n+1);
    for (int i = 1; i <= n; i++) scanf("%d", &a[i]);

    int top = 0;
    // 从右往左，维护单调递减栈，求每个位置右边第一个更大元素的下标
    for (int i = n; i >= 1; i--) {
        while (top && a[stk[top]] <= a[i]) top--;  // 弹出所有不大于 a[i] 的元素
        f[i] = top ? stk[top] : 0;                // 栈顶即答案，空栈则为 0
        stk[++top] = i;                            // 当前下标入栈
    }

    for (int i = 1; i <= n; i++) printf("%d ", f[i]);
    return 0;
}
