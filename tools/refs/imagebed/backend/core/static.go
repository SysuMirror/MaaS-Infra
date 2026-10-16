package core

import (
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"imagebed/config"
	"imagebed/middleware"
	"imagebed/model"
	"imagebed/service"

	"github.com/gin-gonic/gin"
)

// serveImage 图片直链服务：按相对存储路径输出文件，private 图需要鉴权且为本人。
func serveImage(c *gin.Context, cfg *config.Config, imageSvc *service.ImageService, authSvc *service.AuthService, tokenSvc *service.TokenService) {
	rel := strings.TrimPrefix(c.Param("filepath"), "/")

	img, err := imageSvc.FindByPathForServe(rel)
	if err != nil {
		img, err = imageSvc.FindByThumbPathForServe(rel)
		if err != nil {
			c.AbortWithStatus(http.StatusNotFound)
			return
		}
	}

	if img.Visibility == model.VisibilityPrivate {
		uid, ok := resolveUser(c, authSvc, tokenSvc)
		if !ok || uid != img.UserID {
			c.AbortWithStatus(http.StatusNotFound)
			return
		}
	}

	// 纵深防御：仅允许访问数据目录内、且已入库的路径。
	full := filepath.Join(cfg.DataDir(), filepath.FromSlash(rel))
	dataRoot := filepath.Clean(cfg.DataDir())
	if !strings.HasPrefix(filepath.Clean(full), dataRoot) {
		c.AbortWithStatus(http.StatusNotFound)
		return
	}

	// SVG 内联打开时存在 XSS 风险，加 CSP + sandbox 防护。
	if img.MimeType == "image/svg+xml" {
		c.Header("Content-Security-Policy", "default-src 'none'; sandbox")
		c.Header("X-Content-Type-Options", "nosniff")
	}
	c.Header("Cache-Control", "public, max-age=31536000, immutable")
	c.Header("Content-Type", img.MimeType)
	c.File(full)
}

// resolveUser 依次尝试 JWT、API Token（头或 ?token= 查询参数）解析出用户 ID。
func resolveUser(c *gin.Context, authSvc *service.AuthService, tokenSvc *service.TokenService) (uint, bool) {
	raw := middleware.BearerToken(c)
	if raw == "" {
		raw = c.Query("token")
	}
	if raw == "" {
		return 0, false
	}
	if uid, err := authSvc.ParseToken(raw); err == nil {
		return uid, true
	}
	if t, err := tokenSvc.Authenticate(raw); err == nil {
		return t.UserID, true
	}
	return 0, false
}

// mountFrontend 若前端构建产物存在，则托管静态资源并提供 SPA 回退。
func mountFrontend(r *gin.Engine, cfg *config.Config) {
	dist := cfg.Server.FrontendDist
	if dist == "" {
		return
	}
	abs, err := filepath.Abs(dist)
	if err != nil {
		return
	}
	index := filepath.Join(abs, "index.html")
	if _, err := os.Stat(index); err != nil {
		return
	}

	r.Static("/assets", filepath.Join(abs, "assets"))

	r.NoRoute(func(c *gin.Context) {
		p := c.Request.URL.Path
		if strings.HasPrefix(p, "/api") || strings.HasPrefix(p, "/i/") {
			c.AbortWithStatus(http.StatusNotFound)
			return
		}
		full := filepath.Join(abs, filepath.FromSlash(strings.TrimPrefix(p, "/")))
		if p != "/" {
			if info, err := os.Stat(full); err == nil && !info.IsDir() {
				c.File(full)
				return
			}
		}
		c.File(index)
	})
}
