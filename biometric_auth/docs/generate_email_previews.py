"""
Render all five email templates to a single HTML preview page for paper documentation.
Run from project root:  python docs/generate_email_previews.py
Then open docs/email_previews.html in a browser and screenshot each card.
"""
import sys, os, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

# Patch _send to capture html instead of sending
import utils.email_sender as es
captured = {}

# Inline copy of backend/routers/enroll.py :: _result_page (avoids importing
# the full router and its heavy deps just to render a static HTML preview).
def _result_page(ok: bool, title: str, msg: str) -> str:
    icon  = "&#10003;" if ok else "&#9888;"
    color = "#16a34a" if ok else "#b56300"
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet"/>
<style>
  body {{ margin:0; font-family:'Inter','Segoe UI',Roboto,Helvetica,Arial,sans-serif;
         background:#f9f9ff; color:#141b2b;
         min-height:100vh; display:flex; align-items:center; justify-content:center; padding:24px;
         -webkit-font-smoothing:antialiased; }}
  .wrap {{ max-width:520px; width:100%; }}
  .brand {{ text-align:center; margin-bottom:16px; }}
  .pill {{ display:inline-block; background:linear-gradient(135deg,#004ac6 0%,#2563eb 100%);
          color:#fff; font-weight:700; font-size:13px; letter-spacing:0.04em;
          padding:8px 14px; border-radius:9999px; }}
  .card {{ background:#ffffff; border:1px solid #c3c6d7; border-radius:24px; padding:40px;
          text-align:center; box-shadow:0 32px 64px -12px rgba(20,27,43,0.06); }}
  .icon {{ display:inline-block; width:64px; height:64px; line-height:64px; border-radius:9999px;
          background:{color}1A; color:{color}; font-size:32px; margin-bottom:16px; }}
  h1 {{ color:{color}; margin:0 0 12px 0; font-size:22px; font-weight:700; }}
  p  {{ color:#434655; line-height:1.6; margin:0; font-size:14px; }}
  .foot {{ text-align:center; color:#434655; font-size:12px; margin-top:16px; line-height:1.5; }}
</style></head>
<body><div class="wrap">
  <div class="brand"><span class="pill">BIOMETRIC AUTHENTICATION</span></div>
  <div class="card">
    <div class="icon">{icon}</div>
    <h1>{title}</h1>
    <p>{msg}</p>
  </div>
  <div class="foot">&copy; Biometric Authentication</div>
</div></body></html>"""
def _capture(to_email, subject, html_body, text_body):
    captured[subject] = html_body
    return True
es._send = _capture

es.send_verification_email("user@example.com", "https://biometric.app/verify?token=abc123def456")
es.send_password_reset_email("user@example.com", "https://biometric.app/reset?token=xyz789uvw012")
es.send_password_changed_email("user@example.com")
es.send_unlock_email("user@example.com", "https://biometric.app/unlock?token=lmn345opq678")
es.send_anomaly_alert(
    "user@example.com",
    "biometric_failure",
    {
        "local_time": "May 10, 2026 — 02:32 PM (Asia/Manila)",
        "ip": "203.0.113.42",
        "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64) Chrome/120.0",
    },
)

# Pull just the inner card markup (strip the outer <html><body> shell so the
# preview page's own background shows through).
def extract_body(html: str) -> str:
    m = re.search(r"<body[^>]*>(.*)</body>", html, re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else html

verify  = extract_body([h for s,h in captured.items() if "Verify your email"   in s][0])
reset   = extract_body([h for s,h in captured.items() if "Password Reset"      in s][0])
changed = extract_body([h for s,h in captured.items() if "password was changed" in s][0])
unlock  = extract_body([h for s,h in captured.items() if "Account Locked"      in s][0])
alert   = extract_body([h for s,h in captured.items() if "Security Alert"      in s][0])

verified_page = extract_body(_result_page(
    ok=True,
    title="Email Verified!",
    msg="You can close this tab and return to the enrollment page — it will continue automatically.",
))

template = (ROOT / "docs" / "email_previews.html").read_text(encoding="utf-8")
template = (template
    .replace("__VERIFY__",  verify)
    .replace("__RESET__",   reset)
    .replace("__CHANGED__", changed)
    .replace("__UNLOCK__",  unlock)
    .replace("__ALERT__",   alert)
    .replace("__VERIFIED__", verified_page))

(ROOT / "docs" / "email_previews.html").write_text(template, encoding="utf-8")
print("[ok] wrote docs/email_previews.html")
print("     Open in a browser, then screenshot each figure or 'Print > Save as PDF'.")
