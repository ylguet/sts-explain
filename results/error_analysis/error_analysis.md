# Error analysis (STS-B test)

Error = |prediction − gold| > 1, predictions averaged over seeds. Explanations from the `m3_minilm` seed-42 checkpoint (its scores correlate at r = 0.9995 with the 3-seed mean; 354 of the 364 errors are also errors of that checkpoint alone).

## How many errors, and in which direction

| Model | Errors | Over-rated | Under-rated | Mean signed error on errors |
|---|---|---|---|---|
| GloVe SIF | 506 (37%) | 301 | 205 | +0.48 |
| Bi-encoder | 289 (21%) | 229 | 60 | +0.83 |
| Cross-encoder | 236 (17%) | 119 | 117 | -0.05 |
| M3 alignment | 364 (26%) | 328 | 36 | +1.19 |

## By gold score

| Gold | Pairs | GloVe SIF: mean pred / error rate | Bi-encoder: mean pred / error rate | Cross-encoder: mean pred / error rate | M3 alignment: mean pred / error rate |
|---|---|---|---|---|---|
| 0–1 | 243 | 1.34 / 47% | 0.87 / 26% | 0.56 / 14% | 0.81 / 20% |
| 1–2 | 197 | 2.56 / 60% | 2.10 / 41% | 1.76 / 26% | 2.27 / 49% |
| 2–3 | 265 | 2.86 / 27% | 2.75 / 27% | 2.49 / 19% | 3.08 / 45% |
| 3–4 | 335 | 3.10 / 12% | 3.55 / 10% | 3.28 / 10% | 3.94 / 23% |
| 4–5 | 338 | 3.45 / 48% | 4.14 / 12% | 4.01 / 20% | 4.32 / 7% |

## By genre (error rate)

| Model | captions | forum | news |
|---|---|---|---|
| GloVe SIF | 33% | 64% | 27% |
| Bi-encoder | 13% | 43% | 19% |
| Cross-encoder | 12% | 44% | 10% |
| M3 alignment | 21% | 37% | 28% |

## Shared and model-specific errors

| Errors made by | Pairs |
|---|---|
| all 3 neural models | 117 |
| Bi-encoder only | 25 |
| Cross-encoder only | 84 |
| M3 alignment only | 113 |

## By phenomenon (rule-based tags)

Error rate = share of the pairs with the tag that the model gets wrong; compare with the first row.

| Phenomenon | Pairs | Share of M3 errors | Error rate GloVe SIF | Error rate Bi-encoder | Error rate Cross-encoder | Error rate M3 alignment |
|---|---|---|---|---|---|---|
| *All test pairs* | 1378 | 100% (364) | 37% | 21% | 17% | 26% |
| Negation in one sentence | 53 | 5% | 55% | 40% | 32% | 36% |
| Different numbers | 266 | 24% | 33% | 22% | 14% | 33% |
| Same words, other order | 6 | 0% | 0% | 0% | 0% | 0% |
| One-word substitution | 153 | 12% | 40% | 21% | 22% | 28% |
| Different proper names | 381 | 28% | 31% | 22% | 13% | 27% |
| Length mismatch (×2) | 68 | 5% | 51% | 26% | 18% | 29% |
| Lexical trap (overlap high, over-rated) | – | 30% | 9% of errors | 19% of errors | 11% of errors | 30% of errors |
| Paraphrase (overlap low, under-rated) | – | 4% | 8% of errors | 6% of errors | 15% of errors | 4% of errors |
| None of the above | – | 30% | 44% of errors | 36% of errors | 37% of errors | 30% of errors |

## What M3's explanations say about its errors

*Different words* = content words of one sentence that are not in the other. *Noticed* = share of them with a negative contribution in M3's exact explanation; *cost* = their summed contribution in score points.

| Pairs | n | Different words noticed | Cost of different words | Gold − pred |
|---|---|---|---|---|
| Correct (\|error\| ≤ 1) | 1014 | 88% | -0.31 | -0.21 |
| Over-rated errors | 328 | 93% | -0.42 | -1.51 |
| Under-rated errors | 36 | 92% | -0.40 | +1.67 |

| Negation pairs | n | Mean contribution of the negation word | Mean gold | Mean M3 |
|---|---|---|---|---|
| errors | 19 | -0.15 | 1.23 | 2.52 |
| correct | 34 | -0.07 | 2.48 | 2.70 |

## Hand-labelled causes

Hand-labelled: the 70 largest M3 errors (a pair can have several labels).

| Cause | Pairs | Share | Mean signed error |
|---|---|---|---|
| different action | 13 | 19% | +2.19 |
| different participant or attribute | 13 | 19% | +2.13 |
| shared frame, different content | 12 | 17% | +2.23 |
| paraphrase missed | 12 | 17% | -2.31 |
| extra or missing information | 8 | 11% | +1.65 |
| negation / polarity | 7 | 10% | +2.66 |
| same topic, different claim | 7 | 10% | +2.10 |
| numbers | 6 | 9% | +1.95 |
| antonym (opposite direction) | 5 | 7% | +2.16 |
| questionable gold | 4 | 6% | -0.47 |
| role reversal | 1 | 1% | +2.20 |

How well do the text rules match the hand labels on these pairs?

| Rule tag vs hand label | Rule fires | Hand label | Both |
|---|---|---|---|
| negation / negation / polarity | 8 | 7 | 5 |
| numbers / numbers | 15 | 6 | 6 |

## The 30 largest M3 errors

| Gold | M3 | S1 | S2 | Rule tags | Hand label | M3's most negative word |
|---|---|---|---|---|---|---|
| 1.0 | 4.36 | It's not a good idea. | It's not just a good idea, it's an excellent idea. | length, lexical_trap | negation / polarity, shared frame, different content | just |
| 4.0 | 0.68 | There are two things to consider: | There are two possible causes for this: | paraphrase | paraphrase missed, questionable gold | consider |
| 1.4 | 4.62 | Someone is on a blanket. | The person is making a blanket. | other | different action | making |
| 5.0 | 1.82 | You may have to experiment and find what you like. | You have to find out what works for you. | paraphrase | paraphrase missed, questionable gold | works |
| 1.0 | 4.13 | Yes, you have to file a tax return in Canada. | You are not required to file a tax return in Canada if you have no taxable income. | negation | negation / polarity, extra or missing information | Yes |
| 1.0 | 3.94 | Yes, there is a rule against this. | There's no rule against it. | negation, one_word_swap, lexical_trap | negation / polarity | no |
| 1.0 | 3.85 | You should do it. | You should never do it. | negation, lexical_trap | negation / polarity | never |
| 1.4 | 4.24 | World Cup live: France 0-0 Germany | World Cup live: Germany 0-0 Ghana | one_word_swap, entity, lexical_trap | different participant or attribute | Ghana |
| 0.0 | 2.64 | Funeral of Ian Paisley to take place in Belfast | Funeral of MH17 victim Liam Sweeney takes place in Newcastle | numbers, entity | different participant or attribute, shared frame, different content | Paisley |
| 1.6 | 4.21 | KL shares higher at mid-afternoon | KL shares lower at mid-morning | other | antonym (opposite direction) | lower |
| 4.0 | 1.46 | You have to decide what you want to get out of this. | You have to find out what works for you. | paraphrase | paraphrase missed | works |
| 0.0 | 2.49 | You will want to clean the area first. | You will also want to remove the seeds. | other | shared frame, different content, different action | seeds |
| 4.0 | 1.58 | There are a few things I think you should do. | There are a few minimally-effective things you can do at the personal level. | entity, length | paraphrase missed, extra or missing information | think |
| 0.0 | 2.41 | The answer to both questions is: Yes. | To directly answer the two questions in your title. | numbers | shared frame, different content | Yes |
| 1.4 | 3.81 | Supreme Court to Hear Voting Rights Act Case | Supreme Court to hear corporate human rights case | entity, lexical_trap | different participant or attribute | Voting |
| 2.2 | 4.59 | A dog under the stairs | A dog is resting on the stairs. | one_word_swap, lexical_trap | different action | resting |
| 4.0 | 1.63 | I'm going to be very direct here. | I'm going to be blunt, here: You don't. | negation, one_word_swap | paraphrase missed | don't |
| 2.2 | 4.54 | Portugal Drownings: UK Girl And Grandad Named | British Girl And Grandad Drown In Portugal | other | questionable gold | Named |
| 0.4 | 2.74 | Opposition leaders emerge to commemorate Cambodian workers' deaths | Cambodia opposition leaders summoned to court | entity | shared frame, different content, different action | summoned |
| 1.2 | 3.59 | Three boys in karate costumes are fighting. | Three men are practicing karate moves in a field. | other | different participant or attribute, different action | costumes |
| 1.0 | 3.29 | The coffee simply picks up the aluminum from the pot, as the coffee is acidic. | One idea is cleaning the coffee residue from the coffee pot. | numbers | same topic, different claim | aluminum |
| 2.2 | 4.49 | Three sheep on a dirt road viewed from a passenger vehicle. | Three sheep on a dirt road shot from a car. | other | questionable gold | shot |
| 2.0 | 4.26 | A man is dancing. | A man and woman is dancing. | lexical_trap | extra or missing information | woman |
| 2.0 | 4.23 | A woman opens a window. | A woman is looking out a window. | one_word_swap, lexical_trap | different action | opens |
| 1.0 | 3.23 | If you haven't, you should. | You should, but you don't have to. | other | negation / polarity, same topic, different claim | haven't |
| 2.2 | 4.40 | Afghan police kill 5 Taliban fighters | 5 Taliban, 5 Afghan police killed in ambushes | one_word_swap, entity, lexical_trap | role reversal | ambushes |
| 2.0 | 4.17 | Blue couch and twin bed in a living room. | Blue couch in room with sun shining in. | other | extra or missing information | sun |
| 2.2 | 4.42 | McGill also detailed the hole that had been cut in the Caprice's trunk. | McGill also said a dark glove was stuffed into a hole that had been cut in the Caprice's trunk. | lexical_trap | extra or missing information | dark |
| 1.8 | 3.87 | Several swimmers jump into the water. | Swimmers are racing in a lake. | other | different action | racing |
| 1.0 | 3.12 | if you don't want to derail the meeting, but the key is to speak up. | The key thing you need to do in this meeting is listen. | negation | antonym (opposite direction), same topic, different claim | listen |
