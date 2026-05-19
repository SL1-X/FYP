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
          <h2>Password Reset Request</h2>
          <p>Hello, {username}:</p>
          <p>We received your password reset request. Your verification code is:</p>
          <p style="font-size: 24px; font-weight: bold; letter-spacing: 4px;">{code}</p>
          <p>This code will expire in {Config.PASSWORD_RESET_TOKEN_EXPIRE_MINUTES} minutes.</p>
          <p>If this was not you, please ignore this email.</p>
        </div>
        """

    def create_reset_request(self, email):
        if not email:
            return
        with self.transaction() as session:
            user = session.query(User).filter_by(email=email).first()
            # :NoneEmail
            if not user or not user.is_active:
                return
            # CurrentUser,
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
            email_service.send_html_email(user.email, "Password Reset", html)

    def reset_password(self, email, verification_code, new_password):
        if not email:
            raise ValueError("Email cannot be empty")
        if not verification_code:
            raise ValueError("Verification code cannot be empty")
        if not new_password or len(new_password) < 6:
            raise ValueError("Password must be at least 6 characters long")

        token_hash = self._hash_token(verification_code.strip())
        with self.transaction() as session:
            user = session.query(User).filter_by(email=email).first()
            if not user:
                raise ValueError("Invalid email or verification code")
            if not user.is_active:
                raise ValueError("User is disabled")

            token_obj = (
                session.query(PasswordResetToken)
                .filter_by(user_id=user.id, token_hash=token_hash, is_used=False)
                .first()
            )
            if not token_obj:
                raise ValueError("Invalid verification code")
            if token_obj.expires_at < datetime.utcnow():
                raise ValueError("Verification code has expired")

            user.password_hash = user_service.hash_password(new_password)
            token_obj.is_used = True
            token_obj.used_at = datetime.utcnow()
            session.flush()


password_reset_service = PasswordResetService()
