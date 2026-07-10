"""Generates two sample PDFs so the assistant has something to demo against
out of the box: a mock software license (legal doc) and mock API docs
(technical doc). Run once: python3 generate_sample_docs.py
"""
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch

styles = getSampleStyleSheet()


def build_pdf(path, title, sections):
    doc = SimpleDocTemplate(path, pagesize=letter)
    story = [Paragraph(title, styles["Title"]), Spacer(1, 0.3 * inch)]
    for heading, body in sections:
        story.append(Paragraph(heading, styles["Heading2"]))
        story.append(Paragraph(body, styles["BodyText"]))
        story.append(Spacer(1, 0.2 * inch))
    doc.build(story)
    print(f"Wrote {path}")


contract_sections = [
    ("1. License Grant", "Licensor grants Licensee a non-exclusive, non-transferable "
     "license to use the Software solely for Licensee's internal business operations, "
     "for a term of 24 months from the Effective Date."),
    ("2. Fees", "Licensee shall pay an annual subscription fee of $48,000, payable in "
     "quarterly installments of $12,000, due on the first day of each quarter."),
    ("3. Termination", "Either party may terminate this Agreement with 60 days written "
     "notice. Licensor may terminate immediately if Licensee fails to pay any fee within "
     "30 days of the due date."),
    ("4. Data Ownership", "All data uploaded by Licensee into the Software remains the "
     "exclusive property of Licensee. Licensor may not use Licensee data for purposes "
     "other than providing the Software services."),
    ("5. Liability Cap", "Licensor's total liability under this Agreement shall not "
     "exceed the total fees paid by Licensee in the 12 months preceding the claim."),
    ("6. Renewal", "This Agreement automatically renews for successive 12-month terms "
     "unless either party provides 90 days written notice of non-renewal."),
]

api_sections = [
    ("Authentication", "All requests must include an Authorization header with a bearer "
     "token: Authorization: Bearer YOUR_API_KEY. Tokens expire after 90 days and can be "
     "rotated from the developer dashboard."),
    ("Rate Limits", "The API allows 100 requests per minute per API key on the standard "
     "tier, and 1,000 requests per minute on the enterprise tier. Exceeding the limit "
     "returns HTTP 429 with a Retry-After header."),
    ("Endpoint: GET /v1/records", "Returns a paginated list of records. Accepts query "
     "parameters limit (default 20, max 100) and cursor for pagination. Response includes "
     "a next_cursor field when more results are available."),
    ("Endpoint: POST /v1/records", "Creates a new record. Requires a JSON body with "
     "fields name (string, required) and metadata (object, optional). Returns HTTP 201 "
     "with the created record on success."),
    ("Error Codes", "400 indicates a malformed request. 401 indicates an invalid or "
     "expired token. 404 indicates the resource does not exist. 429 indicates the rate "
     "limit has been exceeded. 500 indicates an internal server error."),
    ("Webhooks", "Configure a webhook URL in the dashboard to receive event notifications. "
     "Events are signed with an HMAC-SHA256 signature in the X-Signature header, which "
     "should be verified against your webhook secret before processing."),
]

build_pdf("sample_software_license.pdf", "Software License Agreement", contract_sections)
build_pdf("sample_api_docs.pdf", "Widget API Documentation", api_sections)
