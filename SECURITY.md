# Security bug process

This is how Antinet receives, rates, fixes and discloses security bugs (AGENTS.md section 1, specs/0019). It covers the engine and the tools in this repository. The threat model is in `security/threat-model.md`.

## Reporting a vulnerability

Report privately. Do not open a public issue, pull request or discussion for a suspected vulnerability.

Send reports by email to hi@antinet.co. Where Antinet was supplied through a vendor, the vendor's product security team may also forward a report under that contract; Antinet answers the vendor. A report should say which Antinet release and platform it concerns, what an attacker needs (an account, a role, local access, a crafted file), how to reproduce it, and whether it is known to be exploited.

## What happens to a report

| Step | Deadline from receipt |
|---|---|
| Acknowledge the report to the reporter | 2 business days |
| Triage: reproduce, decide whether it is a vulnerability, rate it, decide whether it is actively exploited | 5 business days |
| EU early warning, when actively exploited (see below) | 24 hours from becoming aware |

A report is rated with the CVSS 4.0 base score, because the security teams of vendors and sites already read it. A vulnerability that is known to be exploited is handled as Critical whatever its score.

| Rating | CVSS 4.0 base | Fix or mitigation available within |
|---|---|---|
| Critical, or actively exploited | 9.0 to 10.0 | 7 days |
| High | 7.0 to 8.9 | 30 days |
| Medium | 4.0 to 6.9 | 90 days |
| Low | 0.1 to 3.9 | The next release |

A mitigation is a change a site can apply before the fixed release, such as a setting, a policy or a binding. Every release is supported with security fixes for at least five years (AGENTS.md section 2).

## Telling customers

When a fix or mitigation is available, every customer that runs or ships an affected release receives an advisory within 24 hours, and before the details are public: sites Antinet supplies directly, and vendors that offer or embed Antinet. The advisory names the affected releases and platforms, the CVSS rating and vector, what an attacker needs, the mitigation, the fixed release, and the SBOM component that changed (specs/0006). For an actively exploited vulnerability, customers are told at the time of the EU early warning, with whatever mitigation exists then. Vendors tell the sites they supplied under their own contracts. Details are published after the fix is available and customers have had the advisory. An air-gapped site receives the advisory and the fixed release through whatever channel its contract names, since nothing reaches it over a network.

## The EU Cyber Resilience Act

Since 11 September 2026, Article 14 of Regulation (EU) 2024/2847 requires a manufacturer to report through the Single Reporting Platform to the CSIRT designated as coordinator and to ENISA:

| Event | Early warning | Notification | Final report |
|---|---|---|---|
| An actively exploited vulnerability | Within 24 hours of becoming aware | Within 72 hours of becoming aware | No later than 14 days after a corrective or mitigating measure is available |
| A severe incident affecting the security of the product | Within 24 hours of becoming aware | Within 72 hours of becoming aware | Within one month of the notification |

The 72-hour notification describes the vulnerability and the exploit, an initial assessment, the measures taken and the measures users can take. Antinet, as the manufacturer of the anet engine and its tools, submits these reports for Antinet's own releases, to the CSIRT of the member state of its main establishment in the Union. A vendor that offers or embeds Antinet is the manufacturer of its own product and reports for that product. Antinet and the vendor tell each other within the same 24 hours: Antinet sends the vendor's product security contact the early warning's content when it submits, and a vendor that learns of an actively exploited vulnerability in Antinet writes to hi@antinet.co at once with the same content, and Antinet submits for Antinet. Each vendor contract names its security contact and this duty (decided 2026-12-09). The deadlines above are copied from a guide to the Regulation (specs/0019, Context); the binding text of Articles 14 to 17 prevails.

## Records

Every report is kept with the dates of receipt, acknowledgement, triage, rating, fix, each advisory and each EU submission, so that the deadlines above can be shown to have been met (IEC 62443-4-1 asks for the records, not the intentions). The record stays private until the details are published. The records are kept as private security advisories of the private `antinet-ai/antinet` repository, one advisory per report, readable only by the people who handle reports; the advisory's history holds the dates, and an air-gapped site's report is entered there by whoever received it (decided 2026-12-09).
