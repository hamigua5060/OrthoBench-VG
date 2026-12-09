# OrthoBench-VG confirmed release: homogeneity-audit report

Date: 2026-09-15 (second pass on the same day added the patient-level independence rules)
Input: `OrthoBench-VG-unified-v2/annotations.jsonl` (9,500 items)
Output: `OrthoBench-VG-final` (8,497 items, 8,083 unique images, 245 MB)
Build script: `code/build_final_confirmed.py` (deterministic rules, no random sampling, repeatable)

## 1. Conclusion

All 9,500 records of T1–T6 were audited per task for homogeneity at the image level (MD5),
the patient level and the study level. Five kinds of redundancy were confirmed and 1,003 items
were removed (-10.6%); image files fell from 9,500 to 8,083 (-1,417):

| Task | Source | Before | After | Removed | Reason |
|---|---|---|---|---|---|
| T1 abnormality detection | MURA | 2,000 | 1,814 | 186 | 127 items: 120 studies had 2–3 views sharing one label, 1 view kept per study; 59 items: 55 patients had several studies, 1 study kept per patient (rarer label preferred) |
| T2 fracture localisation | GRAZPEDWRI-DX | 2,000 | 2,000 | 0 | no duplicate images, no patient overlap (also none with T3); all kept |
| T3 fracture classification | GRAZPEDWRI-DX | 1,500 | 1,500 | 0 | as above |
| T4 degeneration grading | OAI-KL | 1,500 | 1,452 | 48 | 48 patients with both knees, 1 knee kept per patient (rarer KL grade preferred) |
| T4 compression-fracture grading | VerSe-Genant | 500 | 257 | 243 | 500 items on only 159 unique images; ≤3 kept per image (at most 2 positives + 1 negative) |
| T5 vertebra counting | VerSe | 1,000 | 474 | 526 | 1,000 items on only 158 unique images (842 are further questions on identical images); 3 kept per image |
| T6 bone-age estimation | RSNA | 1,000 | 1,000 | 0 | unique patients, balanced sex (523 male / 477 female); all kept |
| **Total** | | **9,500** | **8,497** | **1,003** | |

## 2. Evidence of homogeneity

1. **T5 (most severe)**: the 1,000 questions use only 158 unique images (byte-level MD5),
   and one image carries up to 14 questions (visible count, highest/lowest boundary, ordinal_N).
   The answers are consistent with each other (count, boundary and ordinal of one image can be
   derived from one another), but the ordinal questions are highly correlated: they are derived
   questions on one image and add little information.
2. **T4-VerSe-Genant**: 500 questions on only 159 unique images (1 image per subject);
   one image carries Genant grades for up to 10 different vertebrae.
3. **T1-MURA**: at the study level, 120 studies have 2–3 views sharing one label;
   at the patient level, 55 patients have several studies (30 of them with different labels).
   Keeping 1 study per patient for independence leaves normal/abnormal = 934/880, still balanced.
4. **T4-OAI**: 48 patients contribute both knees (19 with the same grade on both). Left and right
   knees are different anatomical sites with separately collected labels and were kept in the first
   pass; the second pass keeps 1 knee per patient for patient-level independence.
5. **T2/T3/T6**: no MD5 duplicates; no patient overlap between the two GRAZ tasks;
   the cross-task "duplicates" flagged by a perceptual hash (dHash) were all hash collisions
   on pixel-level MSE review, not real duplicates.

## 3. Retention rules (deterministic, no randomness)

- **T1**: keep the view with the lowest file number in each study (image1 first); keep 1 study per
  patient, preferring the label that is rarer overall when a patient has several studies.
- **T4-OAI**: keep 1 knee per patient, preferring the KL grade that is rarer overall.
- **T5**: keep 3 items per unique image: 1 visible count + 1 boundary question
  (highest/lowest alternating globally in image order to balance the answers) + 1 ordinal
  (the median available position). This leaves anchored 316 / visible 158;
  the anchored answers cover 24 vertebral levels and the visible answers the full range 4–20.
- **T4-Genant**: keep ≤3 items per image, positives (grade > 0) first (at most 2 per image, highest
  grade first), plus 1 negative; images without positives keep 1 negative. The resulting grade
  distribution is 0:138 / 1:18 / 2:43 / 3:58 (46% positive, up from 35%, which better tests grading).
- **Image files**: byte-identical images within a task point to the first file of their group,
  so the number of image files equals the number of unique images (8,083).

## 4. Checks (independent review after the build)

- All 8,497 records have complete fields, every image file exists, and every Image path lies under
  `images/T*/`: 0 errors.
- Unique images (MD5) per task: T1 1,814 / T2 2,000 / T3 1,500 / T4 1,611 / T5 158 / T6 1,000.
- Patient-level independence: T1 1,814 patients, one record each; T4-OAI 1,452 patients, one record each.
- Disk: `images/` holds 8,083 JPEGs, 245 MB (previously 9,500 files, 299 MB).
- Removals: `removed_records.jsonl` (1,003 items with ID / task / source / reason code).
- Summary statistics: `dedup_summary.json`.

## 5. Known remaining points (not changed)

1. **T5 and T4-Genant share 103 byte-identical VerSe slices** (different tasks, different questions).
   Using one image for several tasks is normal in a multi-task benchmark, so no cross-task
   de-duplication was done.
2. **The T3 PCCF answers have a natural long tail** (91 distinct answers, the top 12 combinations
   cover ~43%). This is the clinical distribution, not sampling redundancy, so all items are kept.
3. **Further reduction is only possible by lossy stratified sampling** (e.g. a cap per T3 code,
   sampling stratified by answer), at the cost of fewer samples per class; this is not part of the
   confirmed release.
4. The v1/v2 directories were not modified.
