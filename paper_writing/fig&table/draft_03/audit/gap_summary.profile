# profile: paper_writing/fig&table/draft_03/source/gap_summary.csv  (4 rows x 9 cols)

## columns
  gap_ms                             continuous   uniq=4       range=[150, 300] med=225
  samples                            continuous   uniq=4       range=[5.279e+04, 6.36e+04] med=6.056e+04
  normal                             continuous   uniq=4       range=[5.216e+04, 6.285e+04] med=5.984e+04
  undercut                           continuous   uniq=4       range=[623, 748] med=718
  covered                            continuous   uniq=4       range=[90, 98] med=93.5
  full                               continuous   uniq=4       range=[55, 84] med=75.5
  partial                            continuous   uniq=4       range=[14, 35] med=18
  missed                             continuous   uniq=4       range=[22, 30] med=26.5
  per_valid_frame                    continuous   uniq=4       range=[0.6454, 0.7776] med=0.7404

## composition sets (parts verified to sum to the total)
  samples = gap_ms + normal + undercut + covered + full + partial + missed + per_valid_frame
  normal = gap_ms + samples + undercut + covered + full + partial + missed + per_valid_frame

## intents this table can express
  relationship       9 measures can be crossed
  composition        8 parts sum to samples

## open choices -- the user decides these.
## Phrase each in their language using these column names and
## numbers. Do not ask about anything not listed here.
  [composition:samples] 8 columns verified to sum to samples
      opens: absolute amounts or shares; level and mix are different claims and one figure cannot carry both
  [composition:normal] 8 columns verified to sum to normal
      opens: absolute amounts or shares; level and mix are different claims and one figure cannot carry both

