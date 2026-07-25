# Security Audit Report

## Methodology
Codebase static analysis to verify RBAC enforcement, secret management, and injection resilience.

## Findings & Resolutions

### 1. Secrets Exposure
- **Issue**: Hardcoded paths and config values.
- **Resolution**: Migrated config into a centralized `config/` module. Added `.env.example` to ensure secrets (like Auth Cookies) are not stored in raw text in production. Hashed passwords securely using `bcrypt` in `auth/users.yaml`.

### 2. Path Traversal & Unsafe File Reads
- **Issue**: Dynamic file loading using string concatenation in early versions.
- **Resolution**: Forced absolute path resolution using `pathlib.Path(__file__).resolve()` globally. Enforced `safe_load_csv` wrapper.

### 3. Access Control (RBAC)
- **Issue**: Previously, the application lacked page-level security.
- **Resolution**: Implemented `streamlit-authenticator` and injected `enforce_page_access(__file__)` directly into the AST of every single page. Admin, Executive, Analyst, and Viewer roles are strictly segmented.

### 4. XSS & Injection Risks
- **Issue**: Markdown injection via user-supplied text.
- **Resolution**: All user-supplied inputs (filters) are validated against exact Enums (e.g., `["Bronze", "Silver"]`). No raw text inputs are rendered as unsafe HTML.
