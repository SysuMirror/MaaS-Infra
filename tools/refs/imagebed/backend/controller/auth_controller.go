package controller

import (
	"imagebed/middleware"
	"imagebed/response"
	"imagebed/service"

	"github.com/gin-gonic/gin"
)

type AuthController struct {
	svc *service.AuthService
}

func NewAuthController(svc *service.AuthService) *AuthController {
	return &AuthController{svc: svc}
}

func (c *AuthController) Me(ctx *gin.Context) {
	uid := middleware.UserID(ctx)
	user, err := c.svc.GetUser(uid)
	if err != nil {
		response.Unauthorized(ctx, "用户不存在")
		return
	}
	response.OK(ctx, user)
}
