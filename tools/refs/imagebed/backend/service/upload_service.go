package service

import (
	"errors"
	"os"
	"path/filepath"
	"time"

	"imagebed/config"
	"imagebed/model"
	"imagebed/repository"
	"imagebed/util"

	"github.com/google/uuid"
)

type UploadService struct {
	images *repository.ImageRepo
	cfg    *config.Config
}

func NewUploadService(images *repository.ImageRepo, cfg *config.Config) *UploadService {
	return &UploadService{images: images, cfg: cfg}
}

// MaxBytes 单文件上传大小上限，供控制器做早期拦截，避免超大请求读入内存。
func (s *UploadService) MaxBytes() int64 {
	return s.cfg.MaxUploadBytes()
}

// Save 校验并落盘一张图片，写入数据库，返回带直链的记录。
func (s *UploadService) Save(userID uint, originalName string, data []byte) (*model.Image, error) {
	if len(data) == 0 {
		return nil, errors.New("空文件")
	}
	if int64(len(data)) > s.cfg.MaxUploadBytes() {
		return nil, errors.New("文件超过大小限制")
	}

	ext := filepath.Ext(originalName)
	mime, err := util.ValidateImage(data, ext)
	if err != nil {
		return nil, err
	}
	ext = util.MimeToExt(mime)

	subDir := time.Now().Format("2006/01/02")
	id := uuid.NewString()
	storedName := id + ext

	relPath := "images/" + subDir + "/" + storedName
	fullPath := filepath.Join(s.cfg.DataDir(), "images", subDir, storedName)
	if err := os.MkdirAll(filepath.Dir(fullPath), 0o755); err != nil {
		return nil, err
	}
	if err := os.WriteFile(fullPath, data, 0o644); err != nil {
		return nil, err
	}

	width, height := 0, 0
	thumbPath := ""
	if util.IsRaster(mime) {
		width, height = util.ImageDimensions(data)
		thumbName := id + ".jpg"
		thumbRel := "thumbs/" + subDir + "/" + thumbName
		thumbFull := filepath.Join(s.cfg.DataDir(), "thumbs", subDir, thumbName)
		if s.cfg.Upload.ThumbMaxEdge > 0 {
			if err := util.GenerateThumbnail(fullPath, thumbFull, s.cfg.Upload.ThumbMaxEdge); err == nil {
				thumbPath = thumbRel
			}
		}
	}

	img := &model.Image{
		UserID:       userID,
		OriginalName: originalName,
		Path:         relPath,
		ThumbPath:    thumbPath,
		MimeType:     mime,
		Size:         int64(len(data)),
		Width:        width,
		Height:       height,
		SHA256:       util.SHA256Bytes(data),
		Visibility:   model.VisibilityPublic,
	}
	if err := s.images.Create(img); err != nil {
		// 入库失败则清理已落盘文件。
		_ = os.Remove(fullPath)
		if thumbPath != "" {
			_ = os.Remove(filepath.Join(s.cfg.DataDir(), thumbPath))
		}
		return nil, err
	}

	img.URL = s.cfg.PublicURL(img.Path)
	if img.ThumbPath != "" {
		img.ThumbURL = s.cfg.PublicURL(img.ThumbPath)
	}
	return img, nil
}
