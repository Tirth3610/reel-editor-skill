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

## Workflow (AI Creative Director at the Center)
1. **Deconstruct Reference:** `.venv/bin/python scripts/analyze_reference.py --video <ref.mp4> [--audio <custom_audio>] --out work/reference_blueprint.json`
   - Visually inspect all extracted keyframes in `work/ref_frames/` to understand the story, hook, color mood, transitions, and caption style.
2. **Analyze User Media:** `.venv/bin/python scripts/analyze_media.py --media-dir <raw_media/> --out work/media_inventory.json`
   - Visually inspect user photos/videos and each video's `highlight_windows` (distinct non-overlapping best moments).
3. **Draft & Customize Edit Plan (Never Autopilot):** `.venv/bin/python scripts/plan_edit.py --blueprint work/reference_blueprint.json --inventory work/media_inventory.json [--prompt "<user notes>"] [--keep-original-color] --out work/edit_plan.json`
   - Review `work/edit_plan.json` and use your own creative judgment (`set_custom_timeline` / `patch_plan` in MCP, or editing `edit_plan.json` directly) to choose the best clip order, distinct `source_start_s` timestamps, transitions, captions, and color grading (or zero color grading if the user asks to keep original colors).
4. **Render Exact First (`1080×1920` CRF 17, Zero AI Fingerprints):** `.venv/bin/python scripts/render_reel.py --plan work/edit_plan.json --out-dir output --variant exact`
5. **Side-by-Side Critic & Iterate:** `.venv/bin/python scripts/compare_reels.py --reference <ref.mp4> --candidate output/reel-exact.mp4 --blueprint work/reference_blueprint.json --out-report work/critique_report.json --out-strip output/comparison_strip.jpg`
   - Visually inspect `output/comparison_strip.jpg` and metrics, refine any gaps, re-render `exact` if needed, then craft and render `aesthetic_pro` (`--variant aesthetic_pro`).
