package dto

import "time"

// ---- OAuth 登录 ----

type OAuthTokenReq struct {
	Code  string `json:"code" binding:"required"`
	State string `json:"state" binding:"required"`
}

type OAuthUserInfoReq struct {
	SessionID string `json:"session_id" binding:"required"`
}

type OAuthLoginURLResp struct {
	AuthorizeURL string `json:"authorize_url"`
	State        string `json:"state"`
}

type OAuthTokenResp struct {
	SessionID string `json:"session_id"`
}

type OAuthProfile struct {
	UserID    string `json:"user_id"`
	Name      string `json:"name"`
	Email     string `json:"email"`
	AvatarURL string `json:"avatar_url"`
	Intro     string `json:"intro"`
	Identity  string `json:"identity"`
}

type OAuthUserResp struct {
	Token   string       `json:"token"`
	User    interface{}  `json:"user"`
	Profile OAuthProfile `json:"profile"`
}

type OAuthCallbackResp struct {
	Token string      `json:"token"`
	User  interface{} `json:"user"`
}

type CreateTokenReq struct {
	Name      string     `json:"name" binding:"required"`
	ExpiresAt *time.Time `json:"expires_at"`
}

type CreateTokenResp struct {
	Token     string     `json:"token"`
	ID        uint       `json:"id"`
	Name      string     `json:"name"`
	ExpiresAt *time.Time `json:"expires_at"`
	CreatedAt time.Time  `json:"created_at"`
}

type UpdateImageReq struct {
	Visibility string `json:"visibility" binding:"omitempty,oneof=public private"`
}

// UploadJSONReq JSON 方式上传（base64）。
type UploadJSONReq struct {
	Image    string `json:"image" binding:"required"`
	Filename string `json:"filename"`
}

// UploadResp API 上传的返回结构。
type UploadResp struct {
	URL      string `json:"url"`
	ThumbURL string `json:"thumb_url"`
	Markdown string `json:"markdown"`
	HTML     string `json:"html"`
	MimeType string `json:"mime_type"`
	Size     int64  `json:"size"`
	Width    int    `json:"width"`
	Height   int    `json:"height"`
}

// PageData 通用分页返回。
type PageData struct {
	List     interface{} `json:"list"`
	Total    int64       `json:"total"`
	Page     int         `json:"page"`
	PageSize int         `json:"page_size"`
}
