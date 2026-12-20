# profile: paper_writing/fig&table/draft_03/source/pairs.csv  (360 rows x 8 cols)

## columns
  weld                               categorical  uniq=15    
  gap                                continuous   uniq=2       range=[0, 1.5] med=0.75
  fraction                           continuous   uniq=4       range=[5, 100] med=15
  history                            categorical  uniq=3     
  n                                  continuous   uniq=228     range=[70, 3.551e+04] med=781  tail=45x
  discordant                         continuous   uniq=246     range=[0, 1.485e+04] med=289  tail=51x
  rate                               continuous   uniq=286     range=[0, 0.6231] med=0.3992
  cutoff                             continuous   uniq=100     range=[0.6333, 4.956] med=0.9012

## candidate grouping columns (group sizes, no cutoff applied)
  weld                               15 levels   n = 24, 24, 24, 24, 24, 24, 24, 24, ... (15 groups)
  history                            3 levels   n = 120, 120, 120
  -> no threshold is applied here on purpose. Pick one in Step 2
     against these counts and record it with its reason.

## long-tailed measures (max/median > 8)
  n, discordant

## intents this table can express
  comparison         2 categorical column(s) x 6 measure(s)
  distribution       per-group distributions of any measure; check group sizes before choosing a form
  relationship       6 measures can be crossed

## open choices -- the user decides these.
## Phrase each in their language using these column names and
## numbers. Do not ask about anything not listed here.
  [split:weld] weld has 15 levels, group n runs 24-24 (median 24)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [split:history] history has 3 levels, group n runs 120-120 (median 120)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [marks] smallest weld group has n = 24, largest n = 24
      opens: how each group is drawn. A fitted density needs enough points to be credible and the threshold is a judgement call, so decide it against these counts; showing the observations as well as the summary avoids the question entirely
  [scale:n] n spans 45x its median (70 to 3.551e+04)
      opens: log or linear axis; on linear most marks collapse together, on log the reader compares ratios instead of differences
  [scale:discordant] discordant spans 51x its median (0 to 1.485e+04)
      opens: log or linear axis; on linear most marks collapse together, on log the reader compares ratios instead of differences

