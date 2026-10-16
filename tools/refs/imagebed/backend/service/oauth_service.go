package service

import (
	"bytes"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"imagebed/config"
	"imagebed/model"
	"imagebed/repository"
	"imagebed/util"

	"gorm.io/gorm"
)

const (
	stateNonceLen = 48 // state 中随机 nonce 的 hex 长度
	stateSigLen   = 16 // state 中 HMAC 签名的 hex 长度
	sessionTTL    = 5 * time.Minute
)

// OAuthService 对接 SSE Market 统一 OAuth（授权码模式）：
// state 生成/校验、code 换 access_token、拉取 userinfo、upsert 本地用户、签发本地 JWT。
type OAuthService struct {
	cfg   *config.Config
	users *repository.UserRepo
	auth  *AuthService
	http  *http.Client

	mu       sync.Mutex
	sessions map[string]oauthSession
}

type oauthSession struct {
	accessToken string
	expiresAt   time.Time
}

// OAuthUserInfo SSE Market userinfo 返回的用户资料。
type OAuthUserInfo struct {
	UserID    interface{} `json:"user_id"`
	Name      string      `json:"name"`
	Email     string      `json:"email"`
	AvatarURL string      `json:"avatar_url"`
	Intro     string      `json:"intro"`
	Identity  string      `json:"identity"`
}

// OAuthID 将 user_id 归一化为字符串（兼容 IdP 返回数字或字符串）。
func (i *OAuthUserInfo) OAuthID() string {
	switch v := i.UserID.(type) {
	case float64:
		return fmt.Sprintf("%.0f", v)
	case string:
		return v
	case json.Number:
		return v.String()
	default:
		return ""
	}
}

func NewOAuthService(users *repository.UserRepo, auth *AuthService, cfg *config.Config) *OAuthService {
	return &OAuthService{
		cfg:      cfg,
		users:    users,
		auth:     auth,
		http:     &http.Client{Timeout: 10 * time.Second},
		sessions: make(map[string]oauthSession),
	}
}

func (s *OAuthService) IsConfigured() bool {
	return s.cfg.OAuthConfigured()
}

// ---- state（防 CSRF）----

func (s *OAuthService) sign(nonce string) string {
	secret := s.cfg.OAuth.AppSecret
	if secret == "" {
		secret = "imagebed-oauth-state"
	}
	mac := hmac.New(sha256.New, []byte(secret))
	mac.Write([]byte(nonce))
	return hex.EncodeToString(mac.Sum(nil))[:stateSigLen]
}

// CreateState 生成「nonce + HMAC 签名」的纯 hex state，共 64 位。
func (s *OAuthService) CreateState() (string, error) {
	nonce, err := util.RandomHex(stateNonceLen / 2) // 24 字节 = 48 hex 字符
	if err != nil {
		return "", err
	}
	return nonce + s.sign(nonce), nil
}

// ConsumeState 校验 state 的 hex 格式与 HMAC 签名，防篡改。
func (s *OAuthService) ConsumeState(state string) bool {
	if len(state) != stateNonceLen+stateSigLen || !isHex(state) {
		return false
	}
	nonce := state[:stateNonceLen]
	expected := s.sign(nonce)
	return hmac.Equal([]byte(state[stateNonceLen:]), []byte(expected))
}

func isHex(s string) bool {
	for _, c := range s {
		if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
			return false
		}
	}
	return true
}

// BuildAuthorizeURL 拼装 SSE Market 授权页跳转地址。
func (s *OAuthService) BuildAuthorizeURL(state string) string {
	q := url.Values{}
	q.Set("appid", s.cfg.OAuth.AppID)
	q.Set("app_id", s.cfg.OAuth.AppID)
	q.Set("redirect_uri", s.cfg.OAuth.RedirectURI)
	q.Set("response_type", "code")
	q.Set("scope", s.scope())
	q.Set("state", state)
	base := strings.TrimRight(s.cfg.OAuth.BaseURL, "/")
	return base + s.cfg.OAuthAuthorizePath() + "?" + q.Encode()
}

func (s *OAuthService) scope() string {
	if s.cfg.OAuth.Scope != "" {
		return s.cfg.OAuth.Scope
	}
	return "read_basic"
}

// ---- 短期回调会话（access_token 不下发浏览器，仅以一次性 sessionId 暂存）----

func (s *OAuthService) CreateCallbackSession(accessToken string) (string, error) {
	id, err := util.RandomHex(16) // 32 hex 字符
	if err != nil {
		return "", err
	}
	s.mu.Lock()
	s.sessions[id] = oauthSession{accessToken: accessToken, expiresAt: time.Now().Add(sessionTTL)}
	s.mu.Unlock()
	return id, nil
}

func (s *OAuthService) ConsumeCallbackSession(id string) (string, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	sess, ok := s.sessions[id]
	if !ok {
		return "", false
	}
	delete(s.sessions, id)
	if time.Now().After(sess.expiresAt) {
		return "", false
	}
	return sess.accessToken, true
}

// ---- IdP 客户端 ----

// ExchangeCode 用一次性 code 向 IdP 换取 access_token。
func (s *OAuthService) ExchangeCode(code string) (string, error) {
	form := url.Values{}
	form.Set("code", code)
	form.Set("appid", s.cfg.OAuth.AppID)
	form.Set("app_id", s.cfg.OAuth.AppID)
	form.Set("app_secret", s.cfg.OAuth.AppSecret)

	resp, body, err := s.doRequest(http.MethodPost,
		s.cfg.OAuthAPIBase()+"/api/auth/connect/token",
		strings.NewReader(form.Encode()), "application/x-www-form-urlencoded", "")
	if err != nil {
		return "", errors.New("无法连接 OAuth 服务")
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", errors.New(errMessage(body, "换取 access_token 失败"))
	}
	var tok struct {
		AccessToken string `json:"access_token"`
	}
	if err := unwrapJSON(body, &tok); err != nil || tok.AccessToken == "" {
		return "", errors.New("未获取到 access_token")
	}
	return tok.AccessToken, nil
}

// FetchUserInfo 用 access_token 拉取集市用户资料。
func (s *OAuthService) FetchUserInfo(accessToken string) (*OAuthUserInfo, error) {
	resp, body, err := s.doRequest(http.MethodPost,
		s.cfg.OAuthAPIBase()+"/api/auth/connect/userinfo",
		nil, "application/json", accessToken)
	if err != nil {
		return nil, errors.New("无法连接 OAuth 服务")
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, errors.New(errMessage(body, "获取用户信息失败"))
	}
	var info OAuthUserInfo
	if err := unwrapJSON(body, &info); err != nil {
		return nil, errors.New("解析用户信息失败")
	}
	if info.OAuthID() == "" || info.Name == "" {
		return nil, errors.New("用户信息不完整")
	}
	return &info, nil
}

// CheckApp 校验应用并返回展示信息（用于登录页展示）。
func (s *OAuthService) CheckApp() (appName, appIcon string, err error) {
	payload, _ := json.Marshal(map[string]string{"appid": s.cfg.OAuth.AppID, "app_id": s.cfg.OAuth.AppID})
	resp, body, err := s.doRequest(http.MethodPost,
		s.cfg.OAuthAPIBase()+"/api/auth/connect/check",
		bytes.NewReader(payload), "application/json", "")
	if err != nil {
		return "", "", errors.New("无法连接 OAuth 服务")
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", "", errors.New(errMessage(body, "OAuth 应用校验失败"))
	}
	var app struct {
		AppName string `json:"app_name"`
		AppIcon string `json:"app_icon"`
	}
	_ = unwrapJSON(body, &app)
	return app.AppName, app.AppIcon, nil
}

// ---- 本地用户 ----

// UpsertUser 按 OAuth ID 创建或更新本地用户并返回。
func (s *OAuthService) UpsertUser(info *OAuthUserInfo) (*model.User, error) {
	oauthID := info.OAuthID()
	if oauthID == "" {
		return nil, errors.New("用户信息缺少 user_id")
	}

	u, err := s.users.FindByOAuthID(oauthID)
	if err == nil {
		if e := s.users.UpdateProfile(u.ID, info.Name, info.Email, info.AvatarURL); e != nil {
			return nil, e
		}
		u.Name, u.Email, u.AvatarURL = info.Name, info.Email, info.AvatarURL
		return u, nil
	}
	if !errors.Is(err, gorm.ErrRecordNotFound) {
		return nil, err
	}

	nu := &model.User{OAuthID: oauthID, Name: info.Name, Email: info.Email, AvatarURL: info.AvatarURL}
	if err := s.users.Create(nu); err != nil {
		return nil, err
	}
	return nu, nil
}

// FinishLogin 为本地用户签发会话 JWT。
func (s *OAuthService) FinishLogin(u *model.User) (string, error) {
	return s.auth.IssueToken(u)
}

// ---- 通用 HTTP / 解析 ----

func (s *OAuthService) doRequest(method, rawURL string, body io.Reader, contentType, bearer string) (*http.Response, []byte, error) {
	req, err := http.NewRequest(method, rawURL, body)
	if err != nil {
		return nil, nil, err
	}
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	if bearer != "" {
		req.Header.Set("Authorization", "Bearer "+bearer)
	}
	resp, err := s.http.Do(req)
	if err != nil {
		return nil, nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, nil, err
	}
	return resp, b, nil
}

// unwrapJSON 兼容 `{code, data}` 包裹与裸数据两种响应。
func unwrapJSON(body []byte, target interface{}) error {
	var env struct {
		Data json.RawMessage `json:"data"`
	}
	if err := json.Unmarshal(body, &env); err == nil && len(env.Data) > 0 {
		return json.Unmarshal(env.Data, target)
	}
	return json.Unmarshal(body, target)
}

// errMessage 从 IdP 错误响应里提取可读信息。
func errMessage(body []byte, fallback string) string {
	var m struct {
		Message string `json:"message"`
		Msg     string `json:"msg"`
		Error   string `json:"error"`
	}
	if json.Unmarshal(body, &m) == nil {
		for _, s := range []string{m.Message, m.Msg, m.Error} {
			if s != "" {
				return s
			}
		}
	}
	return fallback
}
