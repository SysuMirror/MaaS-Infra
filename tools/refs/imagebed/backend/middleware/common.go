package middleware

import (
	"strings"

	"github.com/gin-gonic/gin"
)

// BearerToken 从 Authorization 头提取 Bearer Token（无 Bearer 前缀时原样返回）。
func BearerToken(c *gin.Context) string {
	h := c.GetHeader("Authorization")
	if strings.HasPrefix(h, "Bearer ") {
		return strings.TrimSpace(strings.TrimPrefix(h, "Bearer "))
	}
	return strings.TrimSpace(h)
}

// UserID 取出鉴权中间件注入的用户 ID。
func UserID(c *gin.Context) uint {
	v, ok := c.Get("user_id")
	if !ok {
		return 0
	}
	uid, _ := v.(uint)
	return uid
}
