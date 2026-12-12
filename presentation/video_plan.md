# Video presentation plan (10–15 min)

The slides (17) carry the full script in their speaker notes. This file gives the timing,
the live-demo steps and a recording checklist. Speaking rate assumed: about 140 words per
minute.

## Timing

| # | Slide | Words | Time | Running |
|---|---|---|---|---|
| 1 | Title | 84 | 0:35 | 0:35 |
| 2 | The problem ("You should never do it.") | 106 | 0:45 | 1:20 |
| 3 | Three research questions | 66 | 0:30 | 1:50 |
| 4 | Approach: three model families, four datasets | 96 | 0:40 | 2:30 |
| 5 | How M3 scores a pair | 118 | 0:50 | 3:20 |
| 6 | RQ1: accuracy | 106 | 0:45 | 4:05 |
| 7 | RQ2: post-hoc methods vs M3's exact explanation | 93 | 0:40 | 4:45 |
| 8 | RQ2: faithfulness and plausibility | 108 | 0:45 | 5:30 |
| 9 | Answer to RQ1 and RQ2 | 50 | 0:20 | 5:50 |
| 10 | Ablations | 115 | 0:50 | 6:40 |
| 11 | Robustness: SICK and PAWS | 98 | 0:40 | 7:20 |
| 12 | RQ3: error analysis | 121 | 0:50 | 8:10 |
| 13 | M3 sees the difference but under-weights it | 112 | 0:50 | 9:00 |
| 14 | Four failure modes | 102 | 0:45 | 9:45 |
| 15 | Live demo | 86 + clicks | 2:30 | 12:15 |
| 16 | Limitations and ethics | 109 | 0:45 | 13:00 |
| 17 | Conclusion and future work | 97 | 0:40 | 13:40 |

Target: about 13–14 minutes. If a take runs long, shorten slides 7 and 11 first (their
points are repeated on slides 9 and 14), then the demo.

## Live demo (slide 15, about 2.5 min)

Start the app before recording (`streamlit run app.py`, or the Docker image) and open
http://localhost:8501 in a second window. Load each model once beforehand so the first
score is not slowed by loading.

1. **Default pair, M3, "M3 exact explanation".** Point at the score with its STS-B wording,
   the inference time (~20 ms), parameters and size. Explain blue = raises, red = lowers.
2. **Example "Negation"** ("You should do it." / "You should never do it."). M3 marks
   *never* red (−0.30) but still scores 3.88 (slide 2 says 3.85: the 3-seed mean; the demo
   uses the seed-42 checkpoint). The failure from slide 13, live.
3. **Scroll to the alignment table and heatmap.** Show that *never* has no good match.
4. **Switch the model to the cross-encoder, method "Occlusion".** It scores 2.22, and
   occlusion puts most of the weight on *never* (−1.99).
5. **"Compare models" tab.** The same pair scored by the three models side by side.
6. **Example "Word order"** ("The dog chased the cat." / "The cat chased the dog."): high
   score, no word to blame.
7. **Clear one sentence.** The warning appears instead of a crash (input validation).
8. *(optional, 15 s)* Show the terminal with `docker run -p 8501:8501 nlp-project` to
   prove the same app runs from the image.

## Recording checklist

- Screen at 1920×1080, browser zoom 100%, notifications off.
- Present the slides full screen and keep the speaker notes on a second screen or printed.
- Record voice and screen together (e.g. OBS or QuickTime), a quiet room, an external
  microphone if possible.
- Do a 30-second test recording and check the audio level.
- Before the demo, close unrelated tabs and make the terminal font large.
- Check the final length (10–15 min) before exporting, then export as MP4 (1080p).
- Send the video to the teacher by email as the brief asks, with the repository link
  (the repository is private: add the teacher as a collaborator or make it public) and
  `report.pdf`.
