# Capture guide

The photographed A4 sheets already contain the drawings. Put a plain white paper window over each selected cell and take a new photo in which only that symbol is visible. Frame the symbol and a little blank paper. Use the same sheet ID if more than one symbol came from the same physical sheet. One photograph per distinct drawing is enough.

| Split | Circle | Square | Triangle | Plus | Total |
|---|---:|---:|---:|---:|---:|
| Train | 56 | 56 | 56 | 56 | 224 |
| Validation | 12 | 12 | 12 | 12 | 48 |
| Test | 12 | 12 | 12 | 12 | 48 |
| Total | 80 | 80 | 80 | 80 | 320 |

An easy division for two students is two training batches of 14 photos per class each, one validation batch of six per class, and one test batch of six per class per student. Assign complete physical sheets and camera sessions to a split before taking the photos. Keep separate sheets for the other splits. Mix conditions across classes and include fresh drawings in each split. The test set works best with fresh camera sessions and a good variety of authors, stroke weights, and lighting.

Name each upload batch with its split and one unique capture-session ID. Within each batch, use a folder for the physical sheet and folders named `circle`, `square`, `triangle`, and `plus`. A path can look like:

```text
originals/train/student-a-session-01/sheet-001/circle/circle-01.HEIC
```

If placing individual photos from the phone is easier, upload them together with a list of the capture session, source sheet, and class for each photo. Preserve the original filename. Exclude clipped, ambiguous, and badly blurred drawings. Retain the original HEIC or JPEG files for the submission and count all captures against the budget. With the 58 grid photos counted conservatively, 320 new photographs leave room for up to 22 other photographs.

Before the final run, inspect the original photos and crops in each split. Confirm that the shape is complete and that no second symbol or grid line remains. Review any duplicate-looking images manually as well as using the session, sheet, and exact-file checks in the preparation script.
