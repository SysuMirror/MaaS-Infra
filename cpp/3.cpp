#include <iostream>
#include <climits>
#include <vector>
#include <string>

using namespace std;

int main() {
    string a;
    string b;
    cin >> a >> b;
    a.pop_back();
    b.pop_back();

    int m = a.size();
    int n = b.size();
    vector<vector<int>> dp(m+1, vector<int>(n+1, 0));
    vector<vector<int>> paths(m+1, vector<int>(n+1, 0));

    paths[0][0] = 1;
    for (int i=0;i<m;i++) {
        paths[i+1][0] = 1;
    }
    for (int j=0;j<n;j++) {
        paths[0][j+1] = 1;
    }

    for (int i=0;i<m;i++) {
        for (int j=0;j<n;j++) {
            if (dp[i+1][j]>dp[i][j+1]) {
                dp[i+1][j+1] = dp[i+1][j];
                paths[i+1][j+1] = paths[i+1][j];
            } else if (dp[i+1][j]<dp[i][j+1]) {
                dp[i+1][j+1] = dp[i][j+1];
                paths[i+1][j+1] = paths[i][j+1];
            } else {
                dp[i+1][j+1] = dp[i][j+1];
                paths[i+1][j+1] = paths[i][j+1] + paths[i+1][j];
            }
            if (a[i]==b[j]) {
                int len = dp[i][j] + 1;
                int cnt = paths[i][j];
                if (len>dp[i+1][j+1]) {
                    dp[i+1][j+1] = len;
                    paths[i+1][j+1] = cnt;
                } else if (len==dp[i+1][j+1]) {
                    paths[i+1][j+1] += cnt;
                }
            }
        }
    }
    cout << dp[m][n] << " " << paths[m][n] << endl;
}