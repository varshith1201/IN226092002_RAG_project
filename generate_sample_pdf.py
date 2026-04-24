"""
Generate a realistic customer support knowledge base PDF.

Run:  python generate_sample_pdf.py

Creates  data/knowledge_base.pdf  with product info, billing, troubleshooting,
account management, returns policy, and privacy sections.
"""

import os
from fpdf import FPDF

SECTIONS = [
    (
        "TechFlow Solutions - Customer Support Knowledge Base",
        """\
Welcome to TechFlow Solutions! This document serves as the official knowledge \
base for our customer support team and self-service assistant. It covers \
product information, billing, troubleshooting, account management, returns, \
and privacy policies.""",
    ),
    (
        "1. Company Overview",
        """\
TechFlow Solutions is a SaaS company specializing in project management and \
team collaboration tools. Founded in 2019, we serve over 50,000 businesses \
worldwide. Our flagship product, TechFlow Pro, helps teams plan, track, and \
deliver projects with real-time collaboration features.

Our mission: Empower teams to do their best work through intuitive, powerful \
software.

Headquarters: San Francisco, CA
Support Hours: Monday-Friday 9 AM - 6 PM PST
Emergency Support: 24/7 for Enterprise customers""",
    ),
    (
        "2. Products and Pricing",
        """\
TechFlow Free:
- Up to 5 users
- 3 active projects
- Basic task management
- 1 GB storage
- Community support
- Price: $0/month

TechFlow Pro:
- Up to 50 users
- Unlimited projects
- Advanced task management with dependencies
- Gantt charts and timeline views
- 50 GB storage
- Email support (24h response)
- Custom workflows
- API access
- Price: $12/user/month (billed annually) or $15/user/month (billed monthly)

TechFlow Enterprise:
- Unlimited users
- Unlimited projects
- All Pro features
- Advanced security (SSO, SAML, 2FA enforcement)
- 500 GB storage
- Priority support (4h response SLA)
- Dedicated account manager
- Custom integrations
- On-premise deployment option
- Price: Custom pricing, contact sales

All paid plans include a 14-day free trial with full feature access.""",
    ),
    (
        "3. Common Technical Issues and Troubleshooting",
        """\
Issue: Unable to log in
Solution: 1) Clear browser cache and cookies. 2) Try an incognito/private \
window. 3) Reset password via the "Forgot Password" link. 4) Check if your \
account has been deactivated by your organization admin. 5) If using SSO, \
contact your IT department.

Issue: Slow performance or loading times
Solution: 1) Check your internet connection speed (minimum 5 Mbps \
recommended). 2) Disable browser extensions that may interfere. 3) Try a \
different browser (Chrome, Firefox, Edge recommended). 4) Clear browser \
cache. 5) If the issue persists, check our status page at \
status.techflow.com.

Issue: File upload failures
Solution: 1) Maximum file size is 100 MB for Pro, 250 MB for Enterprise. \
2) Supported formats: PDF, DOCX, XLSX, PNG, JPG, GIF, MP4. 3) Check \
remaining storage quota in Settings > Storage. 4) Disable VPN temporarily \
as some VPNs block large uploads.

Issue: Notifications not working
Solution: 1) Check notification settings in Settings > Notifications. \
2) Verify email address is correct. 3) Check spam/junk folder. 4) For \
mobile push notifications, ensure the app has notification permissions. \
5) For Slack integration, re-authorize the connection.

Issue: Integration sync failures
Solution: 1) Disconnect and reconnect the integration. 2) Check that API \
keys have not expired. 3) Verify the third-party service is operational. \
4) For webhook issues, check the webhook URL and authentication headers.""",
    ),
    (
        "4. Billing and Payments",
        """\
Accepted payment methods: Visa, Mastercard, American Express, PayPal, \
wire transfer (Enterprise only).

Billing cycle: Monthly or annual. Annual billing saves 20%.

Invoice access: Settings > Billing > Invoice History. Invoices are \
generated on the 1st of each month.

Upgrading plans: Prorated charges apply. The difference is calculated \
for the remaining billing period and charged immediately.

Downgrading plans: Takes effect at the end of the current billing \
period. No refund for the remaining period.

Failed payments: We retry failed payments 3 times over 7 days. After \
the third failure, the account is suspended. All data is preserved \
for 30 days.

Tax: Prices are exclusive of tax. VAT/GST is applied based on your \
billing address.

Cancellation: Go to Settings > Billing > Cancel Subscription. Your \
data remains accessible until the end of the billing period. After \
that, data is retained for 30 days before permanent deletion.

Refund policy: We offer a full refund within 7 days of initial \
purchase. No refunds for renewals, but you can cancel anytime.""",
    ),
    (
        "5. Account Management",
        """\
Creating an account: Visit app.techflow.com/signup. Enter your email, \
create a password, and verify your email address.

Adding team members: Go to Settings > Team > Invite Members. Enter \
email addresses. New members receive an invitation link valid for 7 days.

User roles:
- Owner: Full access, billing management, can delete workspace.
- Admin: Full access except billing. Can manage members and settings.
- Member: Can create and edit projects, tasks, and files.
- Guest: View-only access to specific projects they are invited to.

Changing email: Settings > Profile > Change Email. Requires current \
password verification.

Two-factor authentication (2FA): Settings > Security > Enable 2FA. \
Supports authenticator apps (Google Authenticator, Authy) and SMS.

Deactivating an account: Contact support or go to Settings > Account \
> Deactivate. This removes your access but preserves workspace data \
for other team members.

Data export: Settings > Account > Export Data. Available in JSON and \
CSV formats. Export includes projects, tasks, comments, and files.""",
    ),
    (
        "6. Returns and Refunds",
        """\
As a SaaS provider, TechFlow Solutions does not ship physical products.

Subscription refund policy:
- Full refund within 7 days of initial purchase (first-time subscribers).
- No refunds for renewal charges, but cancellation stops future billing.
- Enterprise contracts: Refunds governed by individual contract terms.

How to request a refund:
1) Email support@techflow.com with subject "Refund Request".
2) Include your account email and reason for refund.
3) Refunds are processed within 5-10 business days to the original \
payment method.

Credits: If you experience significant downtime (>99.9% SLA breach for \
Enterprise), service credits are applied automatically to the next \
billing cycle.""",
    ),
    (
        "7. Privacy and Data Security",
        """\
Data storage: All data is stored in AWS data centers (US-East and \
EU-West regions). Enterprise customers can choose their preferred \
data region.

Encryption: Data is encrypted at rest (AES-256) and in transit (TLS 1.3).

Compliance: TechFlow is SOC 2 Type II certified, GDPR compliant, and \
CCPA compliant.

Data retention: Active account data is retained indefinitely. After \
account deletion, data is purged within 30 days. Backups are purged \
within 90 days.

Third-party access: We do not sell or share personal data with third \
parties for marketing purposes. Data processors (AWS, Stripe) are \
bound by Data Processing Agreements.

Right to erasure (GDPR): EU users can request complete data deletion \
by emailing privacy@techflow.com. Requests are fulfilled within 30 days.

Security incidents: In the event of a data breach, affected users are \
notified within 72 hours as required by GDPR.""",
    ),
    (
        "8. Contact Information",
        """\
General Support: support@techflow.com
Sales: sales@techflow.com
Privacy: privacy@techflow.com
Phone: +1-800-TECHFLOW (832-4356)
Live Chat: Available in-app during support hours
Status Page: status.techflow.com
Documentation: docs.techflow.com
Community Forum: community.techflow.com""",
    ),
]


def generate_pdf(output_path: str):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=20)

    for title, body in SECTIONS:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, body)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    pdf.output(output_path)
    print(f"Generated: {output_path} ({os.path.getsize(output_path):,} bytes)")


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "data", "knowledge_base.pdf")
    generate_pdf(out)
