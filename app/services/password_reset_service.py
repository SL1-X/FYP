import hashlib
import secrets
from datetime import datetime, timedelta
from app.config import Config
from app.models.user import User
from app.models.password_reset_token import PasswordResetToken
from app.services.base_service import BaseService
from app.services.user_service import user_service
from app.services.email_service import email_service


class PasswordResetService(BaseService[PasswordResetToken]):
    def _hash_token(self, raw_token):
        return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

    def _build_reset_email_html(self, username, code):
        return f"""
        <div style="font-family: Arial, sans-serif; line-height: 1.6; color: #333;">
          <h2>密码重置请求</h2>
          <p>您好，{username}：</p>
          <p>我们收到了您的密码重置请求，验证码如下：</p>
          <p style="font-size: 24px; font-weight: bold; letter-spacing: 4px;">{code}</p>
          <p>该验证码将在 {Config.PASSWORD_RESET_TOKEN_EXPIRE_MINUTES} 分钟后失效。</p>
          <p>如果这不是您的操作，请忽略此邮件。</p>
        </div>
        """

    def create_reset_request(self, email):
        if not email:
            return
        with self.transaction() as session:
            user = session.query(User).filter_by(email=email).first()
            # 账户存在性保护：无论邮箱是否存在都不暴露状态
            if not user or not user.is_active:
                return
            # 使当前用户历史验证码失效，避免多个码同时有效
            session.query(PasswordResetToken).filter_by(
                user_id=user.id, is_used=False
            ).update({"is_used": True, "used_at": datetime.utcnow()})

            raw_code = f"{secrets.randbelow(1000000):06d}"
            token_hash = self._hash_token(raw_code)
            expires_at = datetime.utcnow() + timedelta(
                minutes=Config.PASSWORD_RESET_TOKEN_EXPIRE_MINUTES
            )
            token_obj = PasswordResetToken(
                user_id=user.id, token_hash=token_hash, expires_at=expires_at, is_used=False
            )
            session.add(token_obj)
            html = self._build_reset_email_html(user.username, raw_code)
            email_service.send_html_email(user.email, "密码重置", html)

    def reset_password(self, email, verification_code, new_password):
        if not email:
            raise ValueError("邮箱不能为空")
        if not verification_code:
            raise ValueError("验证码不能为空")
        if not new_password or len(new_password) < 6:
            raise ValueError("密码至少需要6个字符")

        token_hash = self._hash_token(verification_code.strip())
        with self.transaction() as session:
            user = session.query(User).filter_by(email=email).first()
            if not user:
                raise ValueError("邮箱或验证码错误")
            if not user.is_active:
                raise ValueError("用户已被禁用")

            token_obj = (
                session.query(PasswordResetToken)
                .filter_by(user_id=user.id, token_hash=token_hash, is_used=False)
                .first()
            )
            if not token_obj:
                raise ValueError("验证码错误")
            if token_obj.expires_at < datetime.utcnow():
                raise ValueError("验证码已过期")

            user.password_hash = user_service.hash_password(new_password)
            token_obj.is_used = True
            token_obj.used_at = datetime.utcnow()
            session.flush()


password_reset_service = PasswordResetService()
