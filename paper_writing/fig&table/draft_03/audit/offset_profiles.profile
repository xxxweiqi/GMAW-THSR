# profile: paper_writing/fig&table/draft_03/source/offset_profiles.csv  (805 rows x 9 cols)

## columns
  seam_id                            categorical  uniq=1     
  offset_ms                          continuous   uniq=161     range=[-2000, 2000] med=0  signed
  feature                            categorical  uniq=5     
  n                                  continuous   uniq=1       range=[159, 159] med=159
  rho                                continuous   uniq=804     range=[-0.7328, -0.06044] med=-0.5131  signed
  pairs                              continuous   uniq=1       range=[94, 94] med=94
  delta_rho                          continuous   uniq=805     range=[-0.4612, 0.4838] med=0.0009103  tail=531x  signed
  first_half_rho                     continuous   uniq=792     range=[-0.6993, -0.2396] med=-0.5973  signed
  second_half_rho                    continuous   uniq=799     range=[-0.4327, 0.5461] med=0.06403  tail=9x  signed

## candidate grouping columns (group sizes, no cutoff applied)
  feature                            5 levels   n = 161, 161, 161, 161, 161
  -> no threshold is applied here on purpose. Pick one in Step 2
     against these counts and record it with its reason.

## measures taking both signs (zero may be a real threshold)
  offset_ms, rho, delta_rho, first_half_rho, second_half_rho

## intents this table can express
  comparison         1 categorical column(s) x 7 measure(s)
  distribution       per-group distributions of any measure; check group sizes before choosing a form
  relationship       7 measures can be crossed

## open choices -- the user decides these.
## Phrase each in their language using these column names and
## numbers. Do not ask about anything not listed here.
  [split:feature] feature has 5 levels, group n runs 161-161 (median 161)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [marks] smallest feature group has n = 161, largest n = 161
      opens: how each group is drawn. A fitted density needs enough points to be credible and the threshold is a judgement call, so decide it against these counts; showing the observations as well as the summary avoids the question entirely
  [zero:offset_ms] offset_ms takes both signs (-2000 to 2000)
      opens: whether zero is a real threshold in this quantity -- if it is, it needs a reference line and a diverging ramp centred on it
  [zero:rho] rho takes both signs (-0.7328 to -0.06044)
      opens: whether zero is a real threshold in this quantity -- if it is, it needs a reference line and a diverging ramp centred on it
  [zero:delta_rho] delta_rho takes both signs (-0.4612 to 0.4838)
      opens: whether zero is a real threshold in this quantity -- if it is, it needs a reference line and a diverging ramp centred on it
  [zero:first_half_rho] first_half_rho takes both signs (-0.6993 to -0.2396)
      opens: whether zero is a real threshold in this quantity -- if it is, it needs a reference line and a diverging ramp centred on it
  [zero:second_half_rho] second_half_rho takes both signs (-0.4327 to 0.5461)
      opens: whether zero is a real threshold in this quantity -- if it is, it needs a reference line and a diverging ramp centred on it

