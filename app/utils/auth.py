from flask import session, g, url_for, redirect, request, jsonify
from app.utils.logger import get_logger
from app.services.user_service import user_service
from functools import wraps

logger = get_logger(__name__)


# CurrentLoginUser
def get_current_user():
    if not hasattr(g, "current_user"):
        #  session["user_id"]
        if "user_id" in session:  # session["user_id"]
            g.current_user = user_service.get_by_id(session["user_id"])
        else:
            g.current_user = None
    return g.current_user


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        # Userrequest.url,/kb,UserLogin
        # Login,LoginLogin,next/kb
        # Login/kb
        if "user_id" not in session:
            return redirect(url_for("auth.login", next=request.url))
        return f(*args, **kwargs)

    return decorated_function


#  API Login
def api_login_required(f):
    """
    API Login
     API , JSON 
    """

    # 
    @wraps(f)
    # 
    def decorated_function(*args, **kwargs):
        #  session  user_id,Login
        if "user_id" not in session:
            # Unauthorized JSON  401 
            return jsonify({"code": 401, "message": "Unauthorized", "data": None}), 401
        # Login,
        return f(*args, **kwargs)

    # 
    return decorated_function
