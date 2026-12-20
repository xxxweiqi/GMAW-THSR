# profile: paper_writing/fig&table/draft_03/source/length_summary.csv  (4 rows x 8 cols)

## columns
  L                                  continuous   uniq=4       range=[1, 16] med=6
  samples                            continuous   uniq=4       range=[4.743e+04, 8.18e+04] med=6.325e+04
  normal                             continuous   uniq=4       range=[4.681e+04, 8.09e+04] med=6.251e+04
  undercut                           continuous   uniq=4       range=[618, 895] med=742
  covered                            continuous   uniq=4       range=[79, 118] med=98
  full                               continuous   uniq=4       range=[63, 102] med=75.5
  partial                            continuous   uniq=3       range=[16, 26] med=17.5
  missed                             continuous   uniq=4       range=[2, 41] med=22

## composition sets (parts verified to sum to the total)
  samples = L + normal + undercut + covered + full + partial + missed
  normal = L + samples + undercut + covered + full + partial + missed

## intents this table can express
  relationship       8 measures can be crossed
  composition        7 parts sum to samples

## open choices -- the user decides these.
## Phrase each in their language using these column names and
## numbers. Do not ask about anything not listed here.
  [composition:samples] 7 columns verified to sum to samples
      opens: absolute amounts or shares; level and mix are different claims and one figure cannot carry both
  [composition:normal] 7 columns verified to sum to normal
      opens: absolute amounts or shares; level and mix are different claims and one figure cannot carry both

