import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import datetime

# --- CONFIGURATION ---
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SENDER_EMAIL = "aswinisuga6104@gmail.com"
SENDER_PASSWORD = "ooqc dnek kgcc ryrd"  # <--- USER: Replace this with your 16-character App Password
RECIPIENT_EMAIL = "aswinisuga6104@gmail.com"

def send_sadness_alert(user_name):
    """Sends an email alert when a person is detected as Sad for a prolonged period."""
    try:
        if SENDER_PASSWORD == "YOUR_APP_PASSWORD_HERE":
            print("[EMAIL] Error: SENDER_PASSWORD not set. Skipping email.")
            return

        subject = f"🚨 URGENT: Sadness Alert for {user_name}"
        body = f"""
        Dear Admin,

        This is an automated alert from the AI Monitoring System.
        
        A person ({user_name}) has been detected as 'Sad' for more than 30 seconds.
        Detection Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

        Please check the monitoring dashboard for more details.

        Regards,
        AI Monitoring System
        """

        msg = MIMEMultipart()
        msg['From'] = SENDER_EMAIL
        msg['To'] = RECIPIENT_EMAIL
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))

        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.send_message(msg)
        server.quit()
        
        print(f"[EMAIL] Alert sent successfully for {user_name}!")
    except Exception as e:
        print(f"[EMAIL] Failed to send email: {e}")
