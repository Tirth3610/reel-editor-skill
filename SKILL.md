---
name: reel-editor-skill
description: >
  Pro-level vertical reel editor skill. Given a reference reel and raw user photos/videos,
  deconstructs the reference's real cut timestamps, audio beats, color mood, reusable
  TEMPLATE_KEEP clips vs USER_REPLACE slots, and reference-matched captions (only when present).
  Frames untouched user faces/bodies safely inside 1080x1920 IG/TikTok/Shorts safe margins,
  renders both reel-exact.mp4 and an elevated reel-aesthetic-pro.mp4, critiques side-by-side,
  and iterates with the user.
---

# Reel Editor Skill (Aesthetic-First Reference Mimic)

Think and act like a **taste-driven, pro video editor making a banger reel**.

## Non-Negotiable Rules
1. **Zero Face/Body Alteration:** Never AI-morph, regenerate, or distort any person's face or body. Use untouched user pixels with face-safe `1080×1920` framing and smooth motion only.
2. **Reference-Faithful Typography & Color:** Add captions or titles **only if** the reference reel actually has them, matching its font feel, color, outline/pill, and placement. Never force generic captions onto a clean cinematic reel.
3. **Platform Safe Margins (`1080×1920`):** Keep all captions, titles, and critical faces inside Instagram Reels / TikTok / YouTube Shorts safe margins (`top >= 250px`, `bottom <= 1540px`, `left >= 60px`, `right <= 940px`).
4. **Dual Delivery + Critic Loop:** Always produce `reel-exact.mp4`, critique it side-by-side against the reference, refine until satisfied, and also deliver an elevated `reel-aesthetic-pro.mp4` (upgraded color harmony, easing, and transitions).

## Workflow
1. **Deconstruct Reference:** `python3 scripts/analyze_reference.py --video <ref.mp4> --out work/reference_blueprint.json`
2. **Analyze User Media:** `python3 scripts/analyze_media.py --media-dir <raw_media/> --out work/media_catalog.json`
3. **Plan Edit (Exact + Aesthetic Pro):** `python3 scripts/plan_edit.py --blueprint work/reference_blueprint.json --media work/media_catalog.json --out-dir work/`
4. **Render Both Versions (`1080×1920` CRF 17):** `node scripts/render_reel.mjs --work-dir work/ --out-dir output/`
5. **Side-by-Side Critic & Iterate:** `python3 scripts/compare_reels.py --ref <ref.mp4> --candidate output/reel-exact.mp4 --out-dir work/critic/` — inspect contact sheets & metrics, fix any gaps in `edit_plan.json`, re-render, and iterate on user feedback.
