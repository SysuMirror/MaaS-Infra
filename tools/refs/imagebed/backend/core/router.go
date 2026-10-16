package core

import (
	"imagebed/config"
	"imagebed/controller"
	"imagebed/middleware"
	"imagebed/repository"
	"imagebed/service"

	"github.com/gin-gonic/gin"
	"gorm.io/gorm"
)

// SetupRouter 组装路由与依赖。
func SetupRouter(cfg *config.Config, db *gorm.DB) *gin.Engine {
	gin.SetMode(cfg.Server.Mode)

	r := gin.New()
	r.Use(gin.Logger(), gin.Recovery())
	r.Use(middleware.CORS())
	r.MaxMultipartMemory = cfg.MaxUploadBytes()

	// 数据访问层
	userRepo := repository.NewUserRepo(db)
	tokenRepo := repository.NewTokenRepo(db)
	imageRepo := repository.NewImageRepo(db)

	// 业务层
	authSvc := service.NewAuthService(userRepo, cfg)
	oauthSvc := service.NewOAuthService(userRepo, authSvc, cfg)
	tokenSvc := service.NewTokenService(tokenRepo)
	imageSvc := service.NewImageService(imageRepo, cfg)
	uploadSvc := service.NewUploadService(imageRepo, cfg)

	// 控制器
	authCtrl := controller.NewAuthController(authSvc)
	oauthCtrl := controller.NewOAuthController(oauthSvc)
	tokenCtrl := controller.NewTokenController(tokenSvc)
	imageCtrl := controller.NewImageController(imageSvc, uploadSvc)
	uploadCtrl := controller.NewUploadController(uploadSvc)

	api := r.Group("/api")
	{
		auth := api.Group("/auth")
		{
			// SSE Market 统一 OAuth（授权码模式）
			oauth := auth.Group("/oauth")
			{
				oauth.GET("/config", oauthCtrl.Config)
				oauth.GET("/login-url", oauthCtrl.LoginURL)
				oauth.POST("/token", oauthCtrl.Token)
				oauth.POST("/userinfo", oauthCtrl.UserInfo)
				oauth.POST("/callback", oauthCtrl.Callback)
			}
			auth.GET("/me", middleware.JWTAuth(authSvc), authCtrl.Me)
		}

		images := api.Group("/images", middleware.JWTAuth(authSvc))
		{
			images.POST("", imageCtrl.Upload)
			images.GET("", imageCtrl.List)
			images.GET("/:id", imageCtrl.Get)
			images.PATCH("/:id", imageCtrl.Update)
			images.DELETE("/:id", imageCtrl.Delete)
		}

		tokens := api.Group("/tokens", middleware.JWTAuth(authSvc))
		{
			tokens.POST("", tokenCtrl.Create)
			tokens.GET("", tokenCtrl.List)
			tokens.DELETE("/:id", tokenCtrl.Revoke)
		}

		// API 上传（个人 Token 鉴权）
		api.POST("/upload", middleware.TokenAuth(tokenSvc), uploadCtrl.Upload)
	}

	// 图片直链
	r.GET("/i/*filepath", func(c *gin.Context) {
		serveImage(c, cfg, imageSvc, authSvc, tokenSvc)
	})

	// 可选：托管前端构建产物（SPA）
	mountFrontend(r, cfg)

	return r
}
