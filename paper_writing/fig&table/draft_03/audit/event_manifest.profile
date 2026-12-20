# profile: paper_writing/fig&table/draft_03/source/event_manifest.csv  (130 rows x 23 cols)

## columns
  event_id                           identifier   uniq=130   
  seam_id                            categorical  uniq=13    
  group                              categorical  uniq=5       missing=10
  begin                              identifier   uniq=130   
  end                                identifier   uniq=130   
  first_ms                           identifier   uniq=130   
  last_ms                            identifier   uniq=130   
  frames                             continuous   uniq=17      range=[1, 89] med=6.5  tail=14x
  max_internal_gap_ms                continuous   uniq=48      range=[68, 902] med=130  missing=9
  duration_ms                        continuous   uniq=113     range=[0, 7448] med=733.5  tail=10x
  interval_ms                        continuous   uniq=117     range=[336, 5.621e+05] med=3.19e+04  tail=18x  missing=13
  hits_1                             continuous   uniq=18      range=[0, 89] med=6  tail=15x
  coverage_1                         categorical  uniq=3     
  causes_1                           categorical  uniq=2       missing=102
  hits_4                             continuous   uniq=18      range=[0, 89] med=6  tail=15x
  coverage_4                         categorical  uniq=3     
  causes_4                           categorical  uniq=6       missing=79
  hits_8                             continuous   uniq=18      range=[0, 89] med=5  tail=18x
  coverage_8                         categorical  uniq=3     
  causes_8                           categorical  uniq=6       missing=72
  hits_16                            continuous   uniq=18      range=[0, 89] med=4  tail=22x
  coverage_16                        categorical  uniq=3     
  causes_16                          categorical  uniq=6       missing=63

## candidate grouping columns (group sizes, no cutoff applied)
  seam_id                            13 levels   n = 25, 18, 16, 15, 13, 11, 10, 7, ... (13 groups)
  group                              5 levels   n = 27, 27, 26, 25, 15
  coverage_1                         3 levels   n = 102, 16, 12
  causes_1                           2 levels   n = 18, 10
  coverage_4                         3 levels   n = 79, 26, 25
  causes_4                           6 levels   n = 21, 13, 10, 5, 1, 1
  coverage_8                         3 levels   n = 72, 39, 19
  causes_8                           6 levels   n = 27, 13, 10, 6, 1, 1
  coverage_16                        3 levels   n = 63, 51, 16
  causes_16                          6 levels   n = 34, 11, 10, 9, 2, 1
  -> no threshold is applied here on purpose. Pick one in Step 2
     against these counts and record it with its reason.

## wide-format scenario families
  hits_*: 1, 4, 8, 16

## long-tailed measures (max/median > 8)
  frames, duration_ms, interval_ms, hits_1, hits_4, hits_8, hits_16

## intents this table can express
  comparison         10 categorical column(s) x 8 measure(s)
  distribution       per-group distributions of any measure; check group sizes before choosing a form
  relationship       8 measures can be crossed
  flow_and_network   same entities observed under multiple scenarios -- category transitions can be traced
  uncertainty        repeated measures per entity -- spread can be shown

## open choices -- the user decides these.
## Phrase each in their language using these column names and
## numbers. Do not ask about anything not listed here.
  [split:seam_id] seam_id has 13 levels, group n runs 2-25 (median 10)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [split:group] group has 5 levels, group n runs 15-27 (median 26)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [split:coverage_1] coverage_1 has 3 levels, group n runs 12-102 (median 16)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [split:causes_1] causes_1 has 2 levels, group n runs 10-18 (median 18)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [split:coverage_4] coverage_4 has 3 levels, group n runs 25-79 (median 26)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [split:causes_4] causes_4 has 6 levels, group n runs 1-21 (median 10)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [split:coverage_8] coverage_8 has 3 levels, group n runs 19-72 (median 39)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [split:causes_8] causes_8 has 6 levels, group n runs 1-27 (median 10)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [split:coverage_16] coverage_16 has 3 levels, group n runs 16-63 (median 51)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [split:causes_16] causes_16 has 6 levels, group n runs 1-34 (median 10)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [marks] smallest causes_4 group has n = 1, largest n = 21
      opens: how each group is drawn. A fitted density needs enough points to be credible and the threshold is a judgement call, so decide it against these counts; showing the observations as well as the summary avoids the question entirely
  [scale:frames] frames spans 14x its median (1 to 89)
      opens: log or linear axis; on linear most marks collapse together, on log the reader compares ratios instead of differences
  [scale:duration_ms] duration_ms spans 10x its median (0 to 7448)
      opens: log or linear axis; on linear most marks collapse together, on log the reader compares ratios instead of differences
  [scale:interval_ms] interval_ms spans 18x its median (336 to 5.621e+05)
      opens: log or linear axis; on linear most marks collapse together, on log the reader compares ratios instead of differences
  [scale:hits_1] hits_1 spans 15x its median (0 to 89)
      opens: log or linear axis; on linear most marks collapse together, on log the reader compares ratios instead of differences
  [scale:hits_4] hits_4 spans 15x its median (0 to 89)
      opens: log or linear axis; on linear most marks collapse together, on log the reader compares ratios instead of differences
  [scale:hits_8] hits_8 spans 18x its median (0 to 89)
      opens: log or linear axis; on linear most marks collapse together, on log the reader compares ratios instead of differences
  [scale:hits_16] hits_16 spans 22x its median (0 to 89)
      opens: log or linear axis; on linear most marks collapse together, on log the reader compares ratios instead of differences
  [wide:hits] wide-format family hits_* (1, 4, 8, 16)
      opens: which of these to show together, and whether as levels or as differences from a reference level

