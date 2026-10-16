package repository

import (
	"imagebed/model"

	"gorm.io/gorm"
)

type UserRepo struct {
	db *gorm.DB
}

func NewUserRepo(db *gorm.DB) *UserRepo {
	return &UserRepo{db: db}
}

func (r *UserRepo) Create(u *model.User) error {
	return r.db.Create(u).Error
}

func (r *UserRepo) FindByID(id uint) (*model.User, error) {
	var u model.User
	if err := r.db.First(&u, id).Error; err != nil {
		return nil, err
	}
	return &u, nil
}

func (r *UserRepo) FindByOAuthID(oauthID string) (*model.User, error) {
	var u model.User
	if err := r.db.Where("oauth_id = ?", oauthID).First(&u).Error; err != nil {
		return nil, err
	}
	return &u, nil
}

// UpdateProfile 同步 OAuth 拉取到的用户资料。
func (r *UserRepo) UpdateProfile(id uint, name, email, avatar string) error {
	return r.db.Model(&model.User{}).Where("id = ?", id).
		Updates(map[string]interface{}{"name": name, "email": email, "avatar_url": avatar}).Error
}
