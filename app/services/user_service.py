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
        # Using  werkzeug (pbkdf2)Password
        return generate_password_hash(password)

    def register(self, username, password, email):
        if not username or not password:
            raise ValueError("Username and password cannot be empty")
        if not email:
            raise ValueError("Email cannot be empty")
        if len(username) < 3:
            raise ValueError("Username must be at least 3 characters")
        if len(password) < 6:
            raise ValueError("Password6")
        with self.transaction() as session:
            # Username
            existing_user = session.query(User).filter_by(username=username).first()
            if existing_user:
                raise ValueError("Username is already taken")
            existing_email = session.query(User).filter_by(email=email).first()
            if existing_email:
                raise ValueError("Email is already taken")
            password_hash = self.hash_password(password)
            # .1 
            user = User(
                username=username,
                email=email,
                password_hash=password_hash,
                is_active=True,
            )
            # UserID
            # User
            session.add(user)
            # User,UserID
            session.flush()
            self.logger.info(f"User{username}Register")
            return user.to_dict()

    def verify_password(self, password, password_hash):
        #  SHA256 
        if self._is_legacy_sha256_hash(password_hash):
            legacy_hash = hashlib.sha256(password.encode("utf-8")).hexdigest()
            return hmac.compare_digest(legacy_hash, password_hash)
        try:
            return check_password_hash(password_hash, password)
        except Exception:
            return False

    def login(self, email, password):
        if not email or not password:
            raise ValueError("Email and password cannot be empty")
        with self.session() as db_session:
            existing_user = db_session.query(User).filter_by(email=email).first()
            if not existing_user:
                raise ValueError("Email is not registered")
            if not existing_user.is_active:
                raise ValueError("This user has been disabled")
            if not self.verify_password(password, existing_user.password_hash):
                raise ValueError("Incorrect password")
            #  SHA256 PasswordLogin
            if self._is_legacy_sha256_hash(existing_user.password_hash):
                with self.transaction() as tx_session:
                    user_for_update = tx_session.query(User).filter_by(id=existing_user.id).first()
                    if user_for_update:
                        user_for_update.password_hash = self.hash_password(password)
                self.logger.info(f"User{email}Password legacy SHA256 ")
            self.logger.info(f"User{email}Login")
            return existing_user.to_dict()

    def get_by_id(self, user_id):
        user = super().get_by_id(User, user_id)
        if user:
            return user.to_dict()
        else:
            return None


user_service = UserService()
