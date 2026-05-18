import hashlib
import hmac
from werkzeug.security import check_password_hash, generate_password_hash
from app.models.user import User
from app.services.base_service import BaseService


class UserService(BaseService[User]):
    def _is_legacy_sha256_hash(self, password_hash):
        if not password_hash or len(password_hash) != 64:
            return False
        return all(ch in "0123456789abcdef" for ch in password_hash.lower())

    def hash_password(self, password):
        # 使用 werkzeug 的强哈希（pbkdf2）存储密码
        return generate_password_hash(password)

    def register(self, username, password, email):
        if not username or not password:
            raise ValueError("用户名和密码不能为空")
        if not email:
            raise ValueError("邮箱不能为空")
        if len(username) < 3:
            raise ValueError("用户名至少需要3个字符")
        if len(password) < 6:
            raise ValueError("密码至少需要6个字符")
        with self.transaction() as session:
            # 检查用户名是否存在
            existing_user = session.query(User).filter_by(username=username).first()
            if existing_user:
                raise ValueError("用户名已经被占用")
            existing_email = session.query(User).filter_by(email=email).first()
            if existing_email:
                raise ValueError("邮箱已经被占用")
            password_hash = self.hash_password(password)
            # .1 创建模型的实例
            user = User(
                username=username,
                email=email,
                password_hash=password_hash,
                is_active=True,
            )
            # 用户的ID是在插入数据库的时候生成的
            # 添加新的用户到会话中
            session.add(user)
            # 刷新用户实例，得到用户ID
            session.flush()
            self.logger.info(f"用户{username}注册成功")
            return user.to_dict()

    def verify_password(self, password, password_hash):
        # 兼容历史 SHA256 哈希
        if self._is_legacy_sha256_hash(password_hash):
            legacy_hash = hashlib.sha256(password.encode("utf-8")).hexdigest()
            return hmac.compare_digest(legacy_hash, password_hash)
        try:
            return check_password_hash(password_hash, password)
        except Exception:
            return False

    def login(self, email, password):
        if not email or not password:
            raise ValueError("邮箱和密码不能为空")
        with self.session() as db_session:
            existing_user = db_session.query(User).filter_by(email=email).first()
            if not existing_user:
                raise ValueError("邮箱未注册")
            if not existing_user.is_active:
                raise ValueError("此用户已经被封禁")
            if not self.verify_password(password, existing_user.password_hash):
                raise ValueError("密码错误")
            # 老 SHA256 密码在首次成功登录后自动升级到强哈希
            if self._is_legacy_sha256_hash(existing_user.password_hash):
                with self.transaction() as tx_session:
                    user_for_update = tx_session.query(User).filter_by(id=existing_user.id).first()
                    if user_for_update:
                        user_for_update.password_hash = self.hash_password(password)
                self.logger.info(f"用户{email}密码哈希已从 legacy SHA256 升级")
            self.logger.info(f"用户{email}登录成功")
            return existing_user.to_dict()

    def get_by_id(self, user_id):
        user = super().get_by_id(User, user_id)
        if user:
            return user.to_dict()
        else:
            return None


user_service = UserService()
