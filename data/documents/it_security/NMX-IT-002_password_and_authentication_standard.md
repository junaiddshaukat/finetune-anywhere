# Password and Authentication Standard

- **Document ID:** NMX-IT-002
- **Department:** IT & Information Security
- **Version:** 1.0
- **Effective date:** 2026-02-01
- **Last revised:** 2026-01-25
- **Approval authority:** Chief Information Officer
- **Status:** ACTIVE

---

## 1. Password construction

Where passwords are used, they must be at least 14 characters and must not contain the user's name, employee number or common predictable phrases. Passphrases are encouraged. The identity platform blocks known-compromised and commonly used passwords. Passwords must not be reused across company and personal services.

## 2. Multi-factor authentication

Multi-factor authentication (MFA) is mandatory for remote access, email, finance systems, privileged accounts and cloud administration. Approved methods are authenticator applications, hardware security keys or platform passkeys. SMS is permitted only as a temporary fallback approved by Information Security where stronger methods are unavailable.

## 3. Storage and reset

Passwords must be stored only in the approved enterprise password manager or system-managed credential store. They must never be sent in plain text, placed in shared spreadsheets or disclosed to IT staff. A suspected compromise requires immediate reset through the verified identity process and reporting to the service desk.

## 4. Session and exception controls

Systems should lock after 15 minutes of inactivity where supported. Service accounts use managed secrets and rotation intervals defined by the system owner. Any exception requires a documented risk assessment, compensating controls, owner and expiry date approved by the CIO and Information Security.
