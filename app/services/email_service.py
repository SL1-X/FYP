import smtplib
from email.mime.text import MIMEText
from email.header import Header
from email.utils import formataddr
from app.config import Config
from app.utils.logger import get_logger


class EmailService:
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    def is_configured(self):
        return bool(Config.SMTP_HOST and Config.SMTP_FROM_EMAIL)

    def send_html_email(self, to_email, subject, html_content):
        if not self.is_configured():
            raise ValueError("Email service is not configured. Set SMTP_HOST and SMTP_FROM_EMAIL.")

        msg = MIMEText(html_content, "html", "utf-8")
        msg["Subject"] = Header(subject, "utf-8")
        msg["From"] = formataddr(
            (str(Header(Config.SMTP_FROM_NAME, "utf-8")), Config.SMTP_FROM_EMAIL)
        )
        msg["To"] = to_email

        if Config.SMTP_USE_SSL:
            server = smtplib.SMTP_SSL(Config.SMTP_HOST, Config.SMTP_PORT, timeout=20)
        else:
            server = smtplib.SMTP(Config.SMTP_HOST, Config.SMTP_PORT, timeout=20)
            server.starttls()

        try:
            if Config.SMTP_USER:
                server.login(Config.SMTP_USER, Config.SMTP_PASSWORD)
            server.sendmail(Config.SMTP_FROM_EMAIL, [to_email], msg.as_string())
            self.logger.info("Password reset email sent to %s", to_email)
        finally:
            server.quit()


email_service = EmailService()
