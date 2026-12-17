"""Localized token delivery to the configured local SMTP mailbox."""

import os
import smtplib
from email.message import EmailMessage

SUBJECTS = {
    "vi": {"verify": "Xác minh email TDM", "reset": "Đặt lại mật khẩu TDM", "invite": "Lời mời vào nhóm TDM"},
    "en": {"verify": "Verify your TDM email", "reset": "Reset your TDM password", "invite": "Join your TDM organization"},
}


def deliver(recipient: str, purpose: str, token: str, language: str) -> None:
    host = os.environ.get("CARDIO_SMTP_HOST", "127.0.0.1")
    port = int(os.environ.get("CARDIO_SMTP_PORT", "1025"))
    origin = os.environ.get("CARDIO_PORTAL_ORIGIN", "http://127.0.0.1:8001").rstrip("/")
    message = EmailMessage()
    message["From"] = "TDM <tdm@example.test>"
    message["To"] = recipient
    message["Subject"] = SUBJECTS[language][purpose]
    message.set_content(f"{message['Subject']}\n\n{origin}/workspace#{purpose}={token}\n")
    with smtplib.SMTP(host, port, timeout=3) as server:
        server.send_message(message)
