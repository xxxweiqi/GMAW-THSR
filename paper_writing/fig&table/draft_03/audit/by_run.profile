# profile: paper_writing/fig&table/draft_03/tables/by_run.csv  (16 rows x 15 cols)

## columns
  protocol                           categorical  uniq=2     
  run                                continuous   uniq=8       range=[1, 73] med=4.5  tail=16x
  model                              categorical  uniq=2     
  frames                             continuous   uniq=6       range=[370, 432] med=410
  positive                           continuous   uniq=6       range=[163, 199] med=176
  ap                                 continuous   uniq=16      range=[0.3801, 0.7006] med=0.6002
  overall                            continuous   uniq=16      range=[0.4631, 0.7594] med=0.6993
  within                             continuous   uniq=16      range=[0.4381, 0.645] med=0.5353
  across                             continuous   uniq=16      range=[0.467, 0.8309] med=0.7293
  macro                              continuous   uniq=16      range=[0.3753, 0.6227] med=0.4989
  pairs                              continuous   uniq=6       range=[3.374e+04, 4.637e+04] med=4.119e+04
  within_pairs                       continuous   uniq=6       range=[2473, 1.571e+04] med=1.373e+04
  across_share                       continuous   uniq=6       range=[0.6612, 0.9267] med=0.6668
  tp                                 continuous   uniq=15      range=[52, 170] med=121.5
  fp                                 continuous   uniq=16      range=[35, 172] med=91

## candidate grouping columns (group sizes, no cutoff applied)
  protocol                           2 levels   n = 10, 6
  model                              2 levels   n = 8, 8
  -> no threshold is applied here on purpose. Pick one in Step 2
     against these counts and record it with its reason.

## long-tailed measures (max/median > 8)
  run

## intents this table can express
  comparison         2 categorical column(s) x 13 measure(s)
  distribution       per-group distributions of any measure; check group sizes before choosing a form
  relationship       13 measures can be crossed

## open choices -- the user decides these.
## Phrase each in their language using these column names and
## numbers. Do not ask about anything not listed here.
  [split:protocol] protocol has 2 levels, group n runs 6-10 (median 10)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [split:model] model has 2 levels, group n runs 8-8 (median 8)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [marks] smallest protocol group has n = 6, largest n = 10
      opens: how each group is drawn. A fitted density needs enough points to be credible and the threshold is a judgement call, so decide it against these counts; showing the observations as well as the summary avoids the question entirely
  [scale:run] run spans 16x its median (1 to 73)
      opens: log or linear axis; on linear most marks collapse together, on log the reader compares ratios instead of differences

