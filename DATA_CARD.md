# Data card: course-project data (CS 441, Fall 2026)

The videos and labels are unpublished research data and are not released with this repository. This card
describes them. Course staff who need to look at the data can ask the group members named in the report.

## What the data is

Short multi-person video clips with, for every social gesture, a triplet and its time:
sender (person ID) - gesture class (pointing / showing / giving / reaching) - recipient(s) (person IDs, the camera
viewer, someone out of frame, or no particular recipient) - start and end in seconds.

## Sources and collection

- **Our collection (evaluation and part of training).** 213 video segments from 92 YouTube videos of everyday
  multi-person scenes (board and card games, classrooms and tutoring, play-therapy sessions, meals, and a few cooking, service-counter, in-car and podcast videos), collected by us for this work. They are not part of any existing
  machine-learning dataset.
- **External (training only).** The published SocialGesture dataset (372 videos, 96% of gestures are pointing).
  It is never used for the final evaluation.

## Processing

1. Videos are resampled to 5 frames per second.
2. Every person is tracked with SAM 3, which gives a box per frame and a stable ID per person.
3. Each person's timeline is labeled piece by piece. A model proposes first-pass labels; an annotator then
   reviews every piece against the video and confirms it, corrects it, or marks it as undecidable.
4. For the recipient classifier, 2D body keypoints (Sapiens) are estimated for every tracked person.

## Splits

Split by source video, so no source appears on two sides.

| Part | Segments | Source videos | Labels |
|---|---|---|---|
| Our training side | 168 | 67 | first-pass labels, not reviewed by a person |
| Our test side | 43 (25 used) | 25 (20 used) | reviewed by annotators |
| Unused | 2 | 2 | - |

Only the 25 test segments whose every labeled person is fully reviewed are used; the other 18 were not finished.

## Test set (`test_cs441_v0`)

| | |
|---|---|
| Videos | 25 segments from 20 source videos, 124 minutes |
| Annotators | 6, one per video |
| Labeled people | 72 (of 87 tracked) |
| Reviewed label pieces | 3,595: 2,685 confirmed, 854 corrected, 56 undecidable |
| Social gestures | 580: reaching 274, pointing 160, giving 81, showing 65 (403 confirmed first-pass labels, 177 annotator corrections) |
| Gestures with a graded recipient | 509: one person 447, several people or out of frame 23, camera 17, no particular recipient 22 |
| Evaluation clips | 540: 270 with gestures, 270 without; 70.6 minutes; median 5.2 s |

Clips: one clip per gesture or group of overlapping gestures, padded by 1 s on each side, at least 5 s long.
Gesture-free clips: one per gesture clip, with the same length distribution, at least 1 s away from any social
gesture. The models see the frames with boxes, IDs and a time strip drawn in, without audio.

Scoring rules that follow from how the labels were made:
- People who are tracked but not labeled can be recipients; predictions about gestures they make are not scored.
- Pieces an annotator marked undecidable are neither required nor penalized.
- A recipient is graded when the label names one who has a box in at least half of the gesture's frames;
  "no particular recipient" is graded as an empty set.
- There is no "object involved" label for these videos, so that field of the answer is not graded.

## Training data

| Set | Size | Source | Labels |
|---|---|---|---|
| Fine-tuning, original | 1,200 / 3,600 / 21,762 question-answer items (three question types on the same videos) | SocialGesture training videos | dataset annotations; for the single-person question type also model first-pass labels |
| Fine-tuning, ours | 1,200 clips (600 with, 600 without gestures; 1,424 gestures) | our 168 training segments | first-pass labels, not reviewed |
| Recipient classifier | 4,323 gestures (3,611 fit / 712 validation, split by source) | SocialGesture training videos | dataset recipient annotations |

## Known limitations

- The test labels started from model proposals that annotators reviewed; they were not made blind. A blind
  re-annotation pack for 100 clips is included in the code (`make_blind_pack_cs441.py`).
- 25 videos is a small test set; results are reported with intervals from a bootstrap over videos.
- Reaching is frequent in these videos and rare in the external training data.
- The videos show identifiable people in publicly posted videos; the data is used for research only and is not
  redistributed.
