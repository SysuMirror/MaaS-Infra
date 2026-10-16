package config

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/viper"
)

type Config struct {
	Server   ServerConfig   `mapstructure:"server"`
	Database DatabaseConfig `mapstructure:"database"`
	JWT      JWTConfig      `mapstructure:"jwt"`
	Upload   UploadConfig   `mapstructure:"upload"`
	Storage  StorageConfig  `mapstructure:"storage"`
	OAuth    OAuthConfig    `mapstructure:"oauth"`
}

type ServerConfig struct {
	Port          string `mapstructure:"port"`
	Mode          string `mapstructure:"mode"`
	PublicBaseURL string `mapstructure:"public_base_url"`
	FrontendDist  string `mapstructure:"frontend_dist"`
}

type DatabaseConfig struct {
	Path string `mapstructure:"path"`
}

type JWTConfig struct {
	Secret      string `mapstructure:"secret"`
	ExpireHours int    `mapstructure:"expire_hours"`
}

type UploadConfig struct {
	MaxSizeMB    int `mapstructure:"max_size_mb"`
	ThumbMaxEdge int `mapstructure:"thumb_max_edge"`
}

type StorageConfig struct {
	DataDir string `mapstructure:"data_dir"`
}

// OAuthConfig SSE Market OAuth（软工集市统一身份认证）配置。
// AppID / AppSecret / RedirectURI 须在 SSE Market 控制台登记后通过环境变量注入，
// 缺失时视为未配置，登录接口返回 503。
type OAuthConfig struct {
	BaseURL       string `mapstructure:"base_url"`       // 授权页根地址，如 https://ssemarket.cn/new
	APIBaseURL    string `mapstructure:"api_base_url"`   // OAuth API 根地址（无 /new），如 https://ssemarket.cn
	AppID         string `mapstructure:"app_id"`         // 应用标识
	AppSecret     string `mapstructure:"app_secret"`     // 应用密钥，仅后端持有
	RedirectURI   string `mapstructure:"redirect_uri"`   // 授权回调地址，须与控制台登记完全一致
	AuthorizePath string `mapstructure:"authorize_path"` // 授权页路径，默认 /connect
	Scope         string `mapstructure:"scope"`          // 默认 read_basic
}

var Cfg *Config

// Load 读取配置文件并填充默认值；找不到配置文件时使用默认值。
func Load(path string) (*Config, error) {
	viper.SetConfigFile(path)
	viper.SetConfigType("yaml")
	setDefaults()
	// 不要用 viper.AutomaticEnv()：它会把 oauth.app_id 等键自动映射到 OAUTH_APP_ID 这类
	// 裸环境变量，与部署平台自身注入的 OAUTH_*（如 ssemarket-sdpy）冲突。所有环境变量覆盖
	// 统一由 applyEnvOverrides 显式处理（OAuth 变量带 IMAGEBED_ 前缀）。

	if err := viper.ReadInConfig(); err != nil {
		if _, ok := err.(viper.ConfigFileNotFoundError); !ok {
			return nil, err
		}
	}

	var c Config
	if err := viper.Unmarshal(&c); err != nil {
		return nil, err
	}
	applyEnvOverrides(&c)
	Cfg = &c
	return &c, nil
}

// applyEnvOverrides 用环境变量覆盖关键配置，便于容器化部署（SSE Deploy 平台约定）。
// OAuth 变量统一加 IMAGEBED_ 前缀，避免与部署平台自身注入的 OAUTH_*（如 ssemarket-sdpy）冲突。
// 优先级：环境变量 > config.yaml > 默认值。
func applyEnvOverrides(c *Config) {
	if v := os.Getenv("PORT"); v != "" {
		c.Server.Port = v
	}
	if v := os.Getenv("SERVER_MODE"); v != "" {
		c.Server.Mode = v
	}
	if v := os.Getenv("PUBLIC_BASE"); v != "" {
		c.Server.PublicBaseURL = v
	}
	if v := os.Getenv("DATA_DIR"); v != "" {
		c.Storage.DataDir = v
	}
	if v := os.Getenv("DB_PATH"); v != "" {
		c.Database.Path = v
	}
	if v := os.Getenv("JWT_SECRET"); v != "" {
		c.JWT.Secret = v
	}
	if v := os.Getenv("IMAGEBED_OAUTH_BASE_URL"); v != "" {
		c.OAuth.BaseURL = v
	}
	if v := os.Getenv("IMAGEBED_OAUTH_API_BASE_URL"); v != "" {
		c.OAuth.APIBaseURL = v
	}
	if v := os.Getenv("IMAGEBED_OAUTH_APP_ID"); v != "" {
		c.OAuth.AppID = v
	}
	if v := os.Getenv("IMAGEBED_OAUTH_APP_SECRET"); v != "" {
		c.OAuth.AppSecret = v
	}
	if v := os.Getenv("IMAGEBED_OAUTH_REDIRECT_URI"); v != "" {
		c.OAuth.RedirectURI = v
	}
	if v := os.Getenv("IMAGEBED_OAUTH_AUTHORIZE_PATH"); v != "" {
		c.OAuth.AuthorizePath = v
	}
}

func setDefaults() {
	viper.SetDefault("server.port", "8080")
	viper.SetDefault("server.mode", "debug")
	viper.SetDefault("server.public_base_url", "")
	viper.SetDefault("server.frontend_dist", "")
	viper.SetDefault("database.path", "data/imagebed.db")
	viper.SetDefault("jwt.secret", "change-me-to-a-long-random-secret-string")
	viper.SetDefault("jwt.expire_hours", 168)
	viper.SetDefault("upload.max_size_mb", 20)
	viper.SetDefault("upload.thumb_max_edge", 400)
	viper.SetDefault("storage.data_dir", "data")
	viper.SetDefault("oauth.base_url", "https://ssemarket.cn/new")
	viper.SetDefault("oauth.api_base_url", "")
	viper.SetDefault("oauth.app_id", "")
	viper.SetDefault("oauth.app_secret", "")
	viper.SetDefault("oauth.redirect_uri", "")
	viper.SetDefault("oauth.authorize_path", "/connect")
	viper.SetDefault("oauth.scope", "read_basic")
}

func (c *Config) DataDir() string   { return c.Storage.DataDir }
func (c *Config) ImagesDir() string { return filepath.Join(c.Storage.DataDir, "images") }
func (c *Config) ThumbsDir() string { return filepath.Join(c.Storage.DataDir, "thumbs") }

func (c *Config) MaxUploadBytes() int64 {
	return int64(c.Upload.MaxSizeMB) * 1024 * 1024
}

// PublicURL 由相对存储路径拼出可访问的图片直链。
// 配置了 public_base_url 时返回绝对地址，否则返回相对地址（/i/...）。
func (c *Config) PublicURL(rel string) string {
	rel = strings.TrimLeft(rel, "/")
	base := strings.TrimRight(c.Server.PublicBaseURL, "/")
	if base == "" {
		return "/i/" + rel
	}
	return base + "/i/" + rel
}

// OAuthConfigured 是否已配置 OAuth 应用凭证（AppID 与 AppSecret 同时非空）。
func (c *Config) OAuthConfigured() bool {
	return c.OAuth.AppID != "" && c.OAuth.AppSecret != ""
}

// OAuthAPIBase 返回 IdP API 根地址；未显式配置时由授权页地址去掉 /new 后缀推导。
func (c *Config) OAuthAPIBase() string {
	if base := strings.TrimRight(c.OAuth.APIBaseURL, "/"); base != "" {
		return base
	}
	web := strings.TrimRight(c.OAuth.BaseURL, "/")
	return strings.TrimSuffix(web, "/new")
}

// OAuthAuthorizePath 返回授权页路径，保证以 / 开头。
func (c *Config) OAuthAuthorizePath() string {
	p := c.OAuth.AuthorizePath
	if p == "" {
		return "/connect"
	}
	if !strings.HasPrefix(p, "/") {
		return "/" + p
	}
	return p
}
