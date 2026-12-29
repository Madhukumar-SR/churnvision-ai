# ChurnVision AI rebuild — 29 December 2026

Implementation: `a09917ea46a7c069e30c468c007736f95fed15a4`.

## Six reference products
Compared published descriptions, not copied interfaces: Gainsight (health scoring and playbooks), ChurnZero (risk alerts and engagement), Totango (segment health), Planhat (account views), Vitally (collaborative workflows), Custify (customer health and retention). Reference: https://www.vitally.io/post/best-renewal-management-software-for-cs-teams and https://www.vitally.io/post/best-churn-management-software .

## Changes
Retention-first account inbox, searchable flagged accounts, keyboard-operable review selection, account details, outreach action/status and session-only shortlist with CSV export. Purple/lavender visual identity with rounded typography and split account-review workspace. Existing model inference, validation, scenario, batch and reporting APIs unchanged. No messages sent or CRM updates; shortlist is in-memory only and is lost on refresh.

## Verification
New inline script and existing app.js compile. Original DOM identifiers preserved. Browser interaction, model runtime, mobile layout, API regression tests and new live deployment still need verification. Existing Render service is free with auto-deploy enabled; no resource changes.
