# backend/utils/email_sender.py
# Gmail SMTP sender for enrollment verification and anomaly alerts.

import os
import smtplib
import ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr
from dotenv import load_dotenv

load_dotenv()

SMTP_HOST     = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT     = int(os.getenv("SMTP_PORT", "465"))
SMTP_USER     = os.getenv("SMTP_USER", "").strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "").strip()
SMTP_FROM_NAME = os.getenv("SMTP_FROM_NAME", "Biometric Authentication").strip()


# ---------------------------------------------------------------------------
# Shared design tokens (mirror frontend/pages/login.html :root variables)
# ---------------------------------------------------------------------------
_BG              = "#f9f9ff"
_SURFACE         = "#ffffff"
_SURFACE_LOW     = "#f1f3ff"
_SURFACE_HIGH    = "#dce2f7"
_ON_SURFACE      = "#141b2b"
_ON_SURFACE_VAR  = "#434655"
_OUTLINE_VAR     = "#c3c6d7"
_PRIMARY         = "#004ac6"
_PRIMARY_CONT    = "#2563eb"
_ON_PRIMARY      = "#ffffff"
_ERROR           = "#ba1a1a"
_WARN            = "#b56300"
_SUCCESS         = "#16a34a"
_FONT_STACK      = "'Inter','Segoe UI',Roboto,Helvetica,Arial,sans-serif"
_MONO_STACK      = "'JetBrains Mono','Courier New',monospace"


def _shell(title_color: str, icon: str, title: str, inner_html: str) -> str:
    """Wrap email body in the shared card layout matching the website."""
    return f"""\
<html><body style="margin:0;padding:24px;background:{_BG};font-family:{_FONT_STACK};color:{_ON_SURFACE};-webkit-font-smoothing:antialiased;">
  <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width:520px;margin:0 auto;">
    <tr><td style="padding:0 0 16px 0;text-align:center;">
      <div style="display:inline-block;background:linear-gradient(135deg,#004ac6 0%,#2563eb 100%);color:#fff;font-weight:700;font-size:13px;letter-spacing:0.04em;padding:8px 14px;border-radius:9999px;">
        BIOMETRIC AUTHENTICATION
      </div>
    </td></tr>
    <tr><td style="background:{_SURFACE};border:1px solid {_OUTLINE_VAR};border-radius:24px;padding:32px;box-shadow:0 32px 64px -12px rgba(20,27,43,0.06);">
      <div style="text-align:center;margin-bottom:20px;">
        <div style="display:inline-block;width:56px;height:56px;line-height:56px;border-radius:9999px;background:{title_color}1A;color:{title_color};font-size:28px;text-align:center;">
          {icon}
        </div>
      </div>
      <h2 style="margin:0 0 12px 0;color:{title_color};font-size:22px;font-weight:700;text-align:center;">{title}</h2>
      {inner_html}
    </td></tr>
    <tr><td style="padding:16px 8px 0 8px;text-align:center;color:{_ON_SURFACE_VAR};font-size:12px;line-height:1.5;">
      You're receiving this because this email is registered with Biometric Authentication.<br>
      &copy; Biometric Authentication
    </td></tr>
  </table>
</body></html>
"""


def _btn(href: str, label: str) -> str:
    return (
        f'<table role="presentation" cellpadding="0" cellspacing="0" style="margin:24px auto;">'
        f'<tr><td style="border-radius:8px;background:{_PRIMARY_CONT};">'
        f'<a href="{href}" style="display:inline-block;padding:14px 28px;font-family:{_FONT_STACK};'
        f'font-weight:600;font-size:15px;color:{_ON_PRIMARY};text-decoration:none;border-radius:8px;">'
        f'{label}</a></td></tr></table>'
    )


def _link_fallback(link: str) -> str:
    return (
        f'<p style="color:{_ON_SURFACE_VAR};font-size:12px;text-align:center;margin:0 0 8px 0;">'
        f'Or paste this link into your browser:</p>'
        f'<p style="color:{_PRIMARY};font-family:{_MONO_STACK};font-size:12px;word-break:break-all;'
        f'background:{_SURFACE_LOW};border:1px solid {_OUTLINE_VAR};border-radius:8px;padding:10px 12px;'
        f'margin:0 0 8px 0;text-align:center;">{link}</p>'
    )


def _divider() -> str:
    return f'<hr style="border:none;border-top:1px solid {_OUTLINE_VAR};margin:24px 0;">'


def _send(to_email: str, subject: str, html_body: str, text_body: str) -> bool:
    if not SMTP_USER or not SMTP_PASSWORD:
        print("[email] SMTP_USER or SMTP_PASSWORD missing; skipping send")
        return False

    msg = MIMEMultipart("alternative")
    msg["From"]    = formataddr((SMTP_FROM_NAME, SMTP_USER))
    msg["To"]      = to_email
    msg["Subject"] = subject
    msg.attach(MIMEText(text_body, "plain"))
    msg.attach(MIMEText(html_body, "html"))

    try:
        ctx = ssl.create_default_context()
        with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=ctx, timeout=15) as server:
            server.login(SMTP_USER, SMTP_PASSWORD)
            server.sendmail(SMTP_USER, [to_email], msg.as_string())
        print(f"[email] sent to {to_email}: {subject}")
        return True
    except Exception as e:
        print(f"[email] send failed to {to_email}: {type(e).__name__}: {e}")
        return False


def send_anomaly_alert(to_email: str, event_type: str, details: dict) -> bool:
    """
    Sends a security alert email to the account owner when an authentication
    anomaly is detected.

    details dict keys (all optional):
      summary     – one-line plain-English description
      timestamp   – ISO 8601 string (UTC)
      local_time  – human-readable Asia/Manila time
      ip          – remote IP of the attempt
      user_agent  – browser / OS string
      scores      – dict of relevant scores (keystroke confidence, voice sim, etc.)
      reason      – technical reason (e.g. "dwell_mean z=6.2")
    """
    ts_local   = details.get("local_time", "-")
    ip         = details.get("ip", "-")
    ua         = details.get("user_agent", "-")

    def _row(label, value, mono=True):
        val_style = (
            f'color:{_ON_SURFACE};font-family:{_MONO_STACK};font-size:13px;word-break:break-all;'
            if mono else f'color:{_ON_SURFACE};font-size:13px;'
        )
        return (
            f'<tr><td style="color:{_ON_SURFACE_VAR};font-size:13px;padding:6px 16px 6px 0;white-space:nowrap;">{label}</td>'
            f'<td style="{val_style}padding:6px 0;">{value}</td></tr>'
        )

    detail_rows  = _row("When", ts_local)
    detail_rows += _row("IP", ip) + _row("Browser/OS", ua)

    subject = "[Security Alert] Someone is trying to access your account — Biometric Authentication"

    message = (
        "Someone is trying to access your account. We've detected suspicious "
        "activity on your Biometric Authentication account."
    )

    text = (
        f"Security alert on your Biometric Authentication account ({to_email}).\n\n"
        f"{message}\n\n"
        f"When:        {ts_local}\n"
        f"IP:          {ip}\n"
        f"Browser/OS:  {ua}\n\n"
        f"If this was you, you can ignore this email.\n"
        f"If this wasn't you, change your password immediately."
    )

    inner = f"""\
      <p style="color:{_ON_SURFACE_VAR};font-size:14px;line-height:1.6;text-align:center;margin:0 0 20px 0;">{message}</p>
      <p style="color:{_ON_SURFACE_VAR};font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:0.06em;margin:20px 0 8px 0;">Attempt details</p>
      <table role="presentation" cellpadding="0" cellspacing="0" style="width:100%;background:{_SURFACE_LOW};border:1px solid {_OUTLINE_VAR};border-radius:8px;padding:8px 12px;">{detail_rows}</table>
      {_divider()}
      <p style="color:{_ON_SURFACE_VAR};font-size:13px;line-height:1.6;margin:0;">
        <strong style="color:{_ON_SURFACE};">Was this you?</strong><br>
        If yes, you can safely ignore this email.<br>
        If no, change your password immediately — someone may be attempting to access your account.
      </p>
"""
    html = _shell(_ERROR, "&#9888;", "Security Alert", inner)
    return _send(to_email, subject, html, text)


def send_unlock_email(to_email: str, unlock_link: str) -> bool:
    subject = "Account Locked — Recovery Link Inside"
    text = (
        f"Your Biometric Authentication account was locked after 3 failed "
        f"security-question attempts.\n\n"
        f"If this was you, click the link below to unlock your account:\n\n"
        f"{unlock_link}\n\n"
        f"This link expires in 30 minutes and can only be used once.\n\n"
        f"If this was NOT you, someone may be trying to access your account. "
        f"Do not click the link — change your password as soon as possible."
    )
    inner = f"""\
      <p style="color:{_ON_SURFACE_VAR};font-size:14px;line-height:1.6;text-align:center;margin:0 0 8px 0;">
        Your account was locked after <strong style="color:{_ON_SURFACE};">3 failed security-question attempts</strong>.
      </p>
      {_btn(unlock_link, "Unlock My Account")}
      {_link_fallback(unlock_link)}
      {_divider()}
      <p style="color:{_ON_SURFACE_VAR};font-size:13px;line-height:1.6;margin:0;">
        <strong style="color:{_ON_SURFACE};">Was this you?</strong><br>
        If yes, click the button above to restore access. The link expires in 30 minutes and is single-use.<br>
        If no, someone may be trying to access your account — do <strong>not</strong> click the link and change your password immediately.
      </p>
"""
    html = _shell(_ERROR, "&#128274;", "Account Locked", inner)
    return _send(to_email, subject, html, text)


def send_password_reset_email(to_email: str, reset_link: str) -> bool:
    subject = "Password Reset Requested — Biometric Authentication"
    text = (
        f"A password reset was requested for your Biometric Authentication account.\n\n"
        f"If this was you, click the link below to continue. You will be asked to "
        f"verify your identity via keystroke + voice biometrics before setting a new password:\n\n"
        f"{reset_link}\n\n"
        f"This link expires in 15 minutes and can only be used once.\n\n"
        f"If you did NOT request this reset, someone may be attempting to access your account. "
        f"Do not click the link. Your account is still protected — the attacker would also need "
        f"to pass your biometric challenge, which they cannot do."
    )
    inner = f"""\
      <p style="color:{_ON_SURFACE_VAR};font-size:14px;line-height:1.6;text-align:center;margin:0 0 8px 0;">
        Someone asked to reset the password on your account.
        To continue, you'll need to pass a biometric challenge — type and speak your passphrase.
      </p>
      {_btn(reset_link, "Continue Reset")}
      {_link_fallback(reset_link)}
      {_divider()}
      <p style="color:{_ON_SURFACE_VAR};font-size:13px;line-height:1.6;margin:0;">
        <strong style="color:{_ON_SURFACE};">Didn't request this?</strong><br>
        Do not click the link. Your account is still safe — the attacker would also need to pass
        your keystroke + voice biometric challenge, which they cannot do.
        Link expires in 15 minutes and is single-use.
      </p>
"""
    html = _shell(_WARN, "&#128273;", "Password Reset Requested", inner)
    return _send(to_email, subject, html, text)


def send_password_changed_email(to_email: str) -> bool:
    subject = "Your password was changed — Biometric Authentication"
    text = (
        f"The password on your Biometric Authentication account was just changed via the reset flow.\n\n"
        f"If this was you, you can ignore this email.\n\n"
        f"If this was NOT you, contact support immediately — someone may have compromised "
        f"both your email inbox and completed a biometric challenge on your account."
    )
    inner = f"""\
      <p style="color:{_ON_SURFACE_VAR};font-size:14px;line-height:1.6;text-align:center;margin:0 0 16px 0;">
        The password on your account was just changed via the password-reset flow.
        The biometric challenge was passed successfully.
      </p>
      {_divider()}
      <p style="color:{_ON_SURFACE_VAR};font-size:13px;line-height:1.6;margin:0;">
        <strong style="color:{_ON_SURFACE};">Was this you?</strong><br>
        If yes, you can safely ignore this email.<br>
        If no, contact support immediately — someone may have gained access to both your
        email inbox and completed a biometric challenge on your account.
      </p>
"""
    html = _shell(_SUCCESS, "&#10003;", "Password Changed", inner)
    return _send(to_email, subject, html, text)


def send_device_recovery_email(to_email: str, recovery_link: str) -> bool:
    """
    Sent when biometric retries fail repeatedly inside SQ-recovery mode.
    Single magic link → password-gated dashboard access. From the dashboard
    the user can optionally re-record keystroke/voice tagged with this
    device's id, which fixes future logins on the same browser.
    """
    subject = "Access Recovery Link — Biometric Authentication"
    text = (
        f"We had trouble verifying you with biometrics. If this is really you,\n"
        f"use the link below to recover access. You will be asked to enter\n"
        f"your password to continue:\n\n"
        f"{recovery_link}\n\n"
        f"This link expires in 15 minutes and can only be used once.\n\n"
        f"Tips once you're in:\n"
        f"  • If you're on a new device (different laptop, browser, or "
        f"keyboard), open the dashboard and use 'Re-record keystroke' and "
        f"'Re-record voice' to teach this device's pattern.\n"
        f"  • If you were just having a rough biometric day, simply close "
        f"the tab when you're done.\n\n"
        f"If this was NOT you, do not click the link and change your "
        f"password immediately."
    )
    inner = f"""\
      <p style="color:{_ON_SURFACE_VAR};font-size:14px;line-height:1.6;text-align:center;margin:0 0 16px 0;">
        We had trouble verifying you with keystroke and voice.
        If this is really you, use the button below to recover access.
        You'll be asked to enter your password to continue.
      </p>
      {_btn(recovery_link, "Recover Access")}
      {_link_fallback(recovery_link)}
      {_divider()}
      <p style="color:{_ON_SURFACE_VAR};font-size:13px;line-height:1.6;margin:0 0 12px 0;">
        <strong style="color:{_ON_SURFACE};">On a new device?</strong><br>
        Once you're in the dashboard, use <em>Re-record keystroke</em> and
        <em>Re-record voice</em> to register this device's biometric pattern.
        Future logins here will pass without needing this email again.
      </p>
      <p style="color:{_ON_SURFACE_VAR};font-size:13px;line-height:1.6;margin:0;">
        <strong style="color:{_ON_SURFACE};">Just a bad biometric day?</strong><br>
        Close the tab after you're done — nothing on your account changes.
      </p>
      {_divider()}
      <p style="color:{_ON_SURFACE_VAR};font-size:13px;line-height:1.6;margin:0;">
        <strong style="color:{_ON_SURFACE};">Wasn't you?</strong><br>
        Do not click the link. Your account is locked while this link is
        outstanding; the attacker still needs your password to redeem it,
        but you should change your password to be safe. Link expires in
        15 minutes and is single-use.
      </p>
"""
    html = _shell(_WARN, "&#128274;&#65039;", "Access Recovery", inner)
    return _send(to_email, subject, html, text)


def send_verification_email(to_email: str, verify_link: str) -> bool:
    subject = "Verify your email — Biometric Authentication"
    text = (
        f"Welcome to Biometric Authentication.\n\n"
        f"Click the link below to verify your email and continue enrollment:\n\n"
        f"{verify_link}\n\n"
        f"This link expires in 15 minutes.\n"
        f"If you did not request this, ignore this email."
    )
    inner = f"""\
      <p style="color:{_ON_SURFACE_VAR};font-size:14px;line-height:1.6;text-align:center;margin:0 0 8px 0;">
        You're one click away from finishing enrollment.
        Click the button below to verify this email address.
      </p>
      {_btn(verify_link, "Verify Email")}
      {_link_fallback(verify_link)}
      <p style="color:{_ON_SURFACE_VAR};font-size:12px;line-height:1.6;text-align:center;margin:16px 0 0 0;">
        This link expires in 15 minutes. If you did not request this, you can safely ignore this email.
      </p>
"""
    html = _shell(_PRIMARY, "&#9993;", "Verify your email", inner)
    return _send(to_email, subject, html, text)
