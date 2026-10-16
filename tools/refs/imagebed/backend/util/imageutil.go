package util

import (
	"bytes"
	"errors"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/disintegration/imaging"
	_ "golang.org/x/image/bmp"
	_ "golang.org/x/image/webp"
)

var allowedImageTypes = map[string]bool{
	"image/jpeg":    true,
	"image/png":     true,
	"image/gif":     true,
	"image/webp":    true,
	"image/bmp":     true,
	"image/svg+xml": true,
}

var extToMime = map[string]string{
	".jpg":  "image/jpeg",
	".jpeg": "image/jpeg",
	".png":  "image/png",
	".gif":  "image/gif",
	".webp": "image/webp",
	".bmp":  "image/bmp",
	".svg":  "image/svg+xml",
}

var mimeToExt = map[string]string{
	"image/jpeg":    ".jpg",
	"image/png":     ".png",
	"image/gif":     ".gif",
	"image/webp":    ".webp",
	"image/bmp":     ".bmp",
	"image/svg+xml": ".svg",
}

// ValidateImage 根据文件内容（嗅探）与扩展名校验是否为受支持的图片类型，
// 返回规范化后的 MIME。安全要点：内容嗅探为已知但不受支持的类型（如 text/html）时一律拒绝，
// 即使伪装了 .png 扩展名也无法绕过。
func ValidateImage(data []byte, ext string) (string, error) {
	if len(data) == 0 {
		return "", errors.New("空文件")
	}
	ext = strings.ToLower(ext)

	sniffed := http.DetectContentType(data)
	sniffMime := sniffed
	if i := strings.IndexByte(sniffed, ';'); i >= 0 {
		sniffMime = strings.TrimSpace(sniffed[:i])
	}

	// 内容嗅探已命中白名单 → 以嗅探结果为准。
	if allowedImageTypes[sniffMime] {
		return sniffMime, nil
	}

	// SVG：DetectContentType 常返回 text/xml，需结合扩展名放行。
	if ext == ".svg" && (sniffMime == "text/xml" || sniffMime == "image/svg+xml") {
		return "image/svg+xml", nil
	}

	// 内容无法识别（无特征字节）时，退回按扩展名判定。
	if sniffMime == "application/octet-stream" || sniffMime == "text/plain" {
		if m, ok := extToMime[ext]; ok {
			return m, nil
		}
	}

	return "", errors.New("不支持的文件类型")
}

// MimeToExt 返回 MIME 对应的规范扩展名。
func MimeToExt(mime string) string {
	if e, ok := mimeToExt[mime]; ok {
		return e
	}
	return ""
}

// IsRaster 判断是否为位图（SVG 为矢量图，不参与缩略图/尺寸探测）。
func IsRaster(mime string) bool {
	return mime != "image/svg+xml"
}

// ImageDimensions 从图片头部读取宽高，失败时返回 0,0。
func ImageDimensions(data []byte) (int, int) {
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return 0, 0
	}
	return cfg.Width, cfg.Height
}

// GenerateThumbnail 生成缩略图（保持比例，最长边不超过 maxEdge），输出为 JPEG。
func GenerateThumbnail(srcPath, dstPath string, maxEdge int) error {
	src, err := imaging.Open(srcPath, imaging.AutoOrientation(true))
	if err != nil {
		return err
	}
	thumb := imaging.Fit(src, maxEdge, maxEdge, imaging.Lanczos)
	if err := os.MkdirAll(filepath.Dir(dstPath), 0o755); err != nil {
		return err
	}
	return imaging.Save(thumb, dstPath, imaging.JPEGQuality(82))
}
