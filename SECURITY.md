# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 1.x.x   | ✅ Yes    |

## Reporting a Vulnerability

**DO NOT** open a public GitHub issue for security vulnerabilities.

Please report security vulnerabilities via email to: security@quantai.io

Include:
- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

We will respond within 48 hours and aim to patch within 7 days for critical issues.

## Security Best Practices

- Always use environment variables for API keys (never commit to git)
- Use JWT tokens with short expiry for API authentication
- Enable rate limiting on all public endpoints
- Use HTTPS in production (TLS 1.2+)
- Regularly rotate database passwords and API keys
- Keep dependencies updated (`pip install --upgrade -r requirements.txt`)
