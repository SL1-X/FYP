from flask import Flask, request, jsonify, session, redirect, url_for
from functools import wraps

app = Flask(__name__)


# 
@app.before_request
def authenticate():
    # 
    auth_required_paths = ["/kb", "/api/v1/kb"]
    # Current
    current_path = request.path
    # Current
    if current_path in auth_required_paths:
        # ,CurrentUserLogin,UserLogin
        if "user_id" not in session:
            return redirect(url_for("auth.login", next=request.url))
    # ,or UserLogin,
    return None
