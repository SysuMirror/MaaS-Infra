package controller

import (
	"net/http"

	"imagebed/dto"
	"imagebed/response"
	"imagebed/service"

	"github.com/gin-gonic/gin"
)

type OAuthController struct {
	svc *service.OAuthService
}

func NewOAuthController(svc *service.OAuthService) *OAuthController {
	return &OAuthController{svc: svc}
}

// Config 拉取 IdP 应用信息，供登录页展示。
func (c *OAuthController) Config(ctx *gin.Context) {
	if !c.svc.IsConfigured() {
		response.Fail(ctx, http.StatusServiceUnavailable, 503, "OAuth 未配置，请设置 IMAGEBED_OAUTH_APP_ID 与 IMAGEBED_OAUTH_APP_SECRET")
		return
	}
	name, icon, err := c.svc.CheckApp()
	if err != nil {
		response.Fail(ctx, http.StatusBadGateway, 502, err.Error())
		return
	}
	response.OK(ctx, gin.H{"app_name": name, "app_icon": icon})
}

// LoginURL 生成授权跳转地址与 state。
func (c *OAuthController) LoginURL(ctx *gin.Context) {
	if !c.svc.IsConfigured() {
		response.Fail(ctx, http.StatusServiceUnavailable, 503, "OAuth 未配置")
		return
	}
	state, err := c.svc.CreateState()
	if err != nil {
		response.ServerError(ctx, err.Error())
		return
	}
	response.OK(ctx, dto.OAuthLoginURLResp{
		AuthorizeURL: c.svc.BuildAuthorizeURL(state),
		State:        state,
	})
}

// Token 校验 state → 用 code 换 access_token → 返回一次性 sessionId。
func (c *OAuthController) Token(ctx *gin.Context) {
	var req dto.OAuthTokenReq
	if err := ctx.ShouldBindJSON(&req); err != nil {
		response.BadRequest(ctx, "参数错误："+err.Error())
		return
	}
	if !c.svc.ConsumeState(req.State) {
		response.BadRequest(ctx, "state 无效或已过期，请重新登录")
		return
	}
	if !c.svc.IsConfigured() {
		response.Fail(ctx, http.StatusServiceUnavailable, 503, "OAuth 未配置")
		return
	}
	accessToken, err := c.svc.ExchangeCode(req.Code)
	if err != nil {
		response.Fail(ctx, http.StatusUnauthorized, 401, err.Error())
		return
	}
	sessionID, err := c.svc.CreateCallbackSession(accessToken)
	if err != nil {
		response.ServerError(ctx, err.Error())
		return
	}
	response.OK(ctx, dto.OAuthTokenResp{SessionID: sessionID})
}

// UserInfo 用 sessionId 取回 access_token → 拉 userinfo → upsert 用户 → 签发本地 JWT。
func (c *OAuthController) UserInfo(ctx *gin.Context) {
	var req dto.OAuthUserInfoReq
	if err := ctx.ShouldBindJSON(&req); err != nil {
		response.BadRequest(ctx, "参数错误："+err.Error())
		return
	}
	if !c.svc.IsConfigured() {
		response.Fail(ctx, http.StatusServiceUnavailable, 503, "OAuth 未配置")
		return
	}
	accessToken, ok := c.svc.ConsumeCallbackSession(req.SessionID)
	if !ok {
		response.BadRequest(ctx, "授权会话已过期，请重新登录")
		return
	}
	profile, err := c.svc.FetchUserInfo(accessToken)
	if err != nil {
		response.Fail(ctx, http.StatusUnauthorized, 401, err.Error())
		return
	}
	user, err := c.svc.UpsertUser(profile)
	if err != nil {
		response.ServerError(ctx, err.Error())
		return
	}
	token, err := c.svc.FinishLogin(user)
	if err != nil {
		response.ServerError(ctx, err.Error())
		return
	}
	response.OK(ctx, dto.OAuthUserResp{
		Token: token,
		User:  user,
		Profile: dto.OAuthProfile{
			UserID:    profile.OAuthID(),
			Name:      profile.Name,
			Email:     profile.Email,
			AvatarURL: profile.AvatarURL,
			Intro:     profile.Intro,
			Identity:  profile.Identity,
		},
	})
}

// Callback 一步完成：code + state → 本地 token + user（便于脚本/调试）。
func (c *OAuthController) Callback(ctx *gin.Context) {
	var req dto.OAuthTokenReq
	if err := ctx.ShouldBindJSON(&req); err != nil {
		response.BadRequest(ctx, "参数错误："+err.Error())
		return
	}
	if !c.svc.ConsumeState(req.State) {
		response.BadRequest(ctx, "state 无效或已过期，请重新登录")
		return
	}
	if !c.svc.IsConfigured() {
		response.Fail(ctx, http.StatusServiceUnavailable, 503, "OAuth 未配置")
		return
	}
	accessToken, err := c.svc.ExchangeCode(req.Code)
	if err != nil {
		response.Fail(ctx, http.StatusUnauthorized, 401, err.Error())
		return
	}
	profile, err := c.svc.FetchUserInfo(accessToken)
	if err != nil {
		response.Fail(ctx, http.StatusUnauthorized, 401, err.Error())
		return
	}
	user, err := c.svc.UpsertUser(profile)
	if err != nil {
		response.ServerError(ctx, err.Error())
		return
	}
	token, err := c.svc.FinishLogin(user)
	if err != nil {
		response.ServerError(ctx, err.Error())
		return
	}
	response.OK(ctx, dto.OAuthCallbackResp{Token: token, User: user})
}
