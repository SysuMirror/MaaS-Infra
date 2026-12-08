#include <iostream>
#include <vector>

using namespace std;


int main() {
    int n, m;
    cin >> n >> m;
    vector<vector<int>> a(m, vector<int>(3));

    for (int i = 0; i < m; i++) {
        cin >> a[i][0] >> a[i][1] >> a[i][2];
    }
    vector<int> b(n, 0);
    for (int i = 0; i < n; i++) {
        cin >> b[i];
    }

    for (int i = 0; i < m; i++) {
        int l=a[i][0], r=a[i][1], c=a[i][2];
        vector<int> tmp(n, 0);
        for (int j = l; j <= r; j++) {
            tmp[j-l]=b[j];
        }
        for (int j = 0; j + r-l+1 < n; j++) {
            if (j<l) {
                continue;
            } else {
                b[j]=b[j+r-l+1];
            }
        }

        for (int j=0;j<r-l+1;j++) {
            b[n-j-1]=tmp[n-j-2-r+l];
        }
        
        for (int j=0;j<r-l+1;j++) {
            b[j+c]=tmp[j];
        }
    }

    for (int p:b) {
        cout << p << " ";
    }
}