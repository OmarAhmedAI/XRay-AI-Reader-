---
title: Patient Privacy, Metadata Scrubbing & Emergency Escalation Policy
organization: Egyptian Personal Data Protection Law No. 151/2020 & Clinical Safety Standard
modality: general
url: https://www.itu.int/en/ITU-D/Cybersecurity/Pages/egypt-data-protection.aspx
tags: privacy, law 151, metadata, dicom, exif, emergency, disclaimer, consent, safety
---

## Health Data Privacy & Metadata Scrubbing
Under Egyptian Law No. 151 of 2020 on Personal Data Protection, medical radiographs and clinical histories are classified as sensitive personal health data. Imaging pipelines must obtain explicit user consent prior to processing, strip identifying EXIF or DICOM header metadata before persistence, restrict logging so raw patient identifiers are never exposed in system traces, and provide clear mechanisms to delete stored analyses.

## Non-Diagnostic Decision-Support Guardrails
Automated X-ray triage systems are not medical devices and must never emit definitive diagnoses, prescribe medications, or recommend surgical or therapeutic interventions. Every output must carry a prominent bilingual disclaimer advising consultation with a qualified radiologist or physician.

## Emergency Symptom Escalation
When patient intake detects red-flag symptoms—such as severe chest pain, acute difficulty breathing, coughing up blood, loss of consciousness, or major trauma—the system must immediately escalate with urgent emergency care guidance rather than delaying care for routine imaging triage.
