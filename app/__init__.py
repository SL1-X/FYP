from flask import Flask
import os
from flask_cors import CORS
from app.config import Config
from app.utils.logger import get_logger
from app.utils.auth import get_current_user
from app.utils.ui_i18n import get_ui_translations, normalize_ui_language

# 
from app.utils.db import init_db


def create_app(config_class=Config):
    # Current
    logger = get_logger(__name__)
    try:
        logger.info("Initializing database...")
        init_db()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.warning(f"Database initialization failed")
    # Current
    base_dir = os.path.abspath(os.path.dirname(__file__))
    app = Flask(
        __name__,
        # 
        template_folder=os.path.join(base_dir, "templates"),
        # 
        static_folder=os.path.join(base_dir, "static"),
    )

    # Register,current_userCurrentLoginUser,
    @app.context_processor
    def inject_user():
        ui_language = "en"
        try:
            from app.services.settings_service import settings_service

            settings = settings_service.get()
            ui_language = normalize_ui_language(settings.get("language"))
        except Exception:
            ui_language = "en"
        return dict(
            current_user=get_current_user(),
            ui_language=ui_language,
            ui_translations=get_ui_translations(ui_language),
        )

    from app.blueprints import auth, knowledgebase, settings, document, chat

    app.register_blueprint(auth.bp)
    app.register_blueprint(knowledgebase.bp)
    app.register_blueprint(settings.bp)
    app.register_blueprint(document.bp)
    app.register_blueprint(chat.bp)
    # ,Config.SECRET_KEYflask app
    #  nodeexpresssession,session
    app.config.from_object(config_class)
    # 
    CORS(app)

    return app
