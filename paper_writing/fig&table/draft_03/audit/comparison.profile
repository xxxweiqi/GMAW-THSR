# profile: paper_writing/fig&table/draft_03/source/comparison.csv  (6 rows x 25 cols)

## columns
  model                              categorical  uniq=3     
  rule                               categorical  uniq=2     
  epochs                             temporal     uniq=2       range=[11, 12] med=11
  best_epoch                         temporal     uniq=2       range=[1, 2] med=1
  AP                                 continuous   uniq=3       range=[0.5259, 0.5438] med=0.5341
  AUROC                              continuous   uniq=3       range=[0.7368, 0.7437] med=0.7382
  same_auc                           continuous   uniq=3       range=[0.5028, 0.5557] med=0.5169
  across_auc                         continuous   uniq=3       range=[0.7587, 0.7624] med=0.7617
  macro_auc                          continuous   uniq=3       range=[0.4828, 0.5043] med=0.5
  eta                                continuous   uniq=3       range=[0.9261, 0.9808] med=0.9696
  val_BCE                            continuous   uniq=3       range=[0.5717, 0.6178] med=0.5919
  Brier                              continuous   uniq=3       range=[0.1962, 0.2092] med=0.2074
  threshold                          continuous   uniq=4       range=[0.06904, 0.5] med=0.4216
  precision                          continuous   uniq=6       range=[0.4415, 0.5512] med=0.4635
  recall                             continuous   uniq=6       range=[0.4965, 0.9574] med=0.8582
  F1                                 continuous   uniq=6       range=[0.5224, 0.6194] med=0.5913
  TP                                 continuous   uniq=6       range=[70, 135] med=121
  FP                                 continuous   uniq=6       range=[57, 167] med=140
  FN                                 continuous   uniq=6       range=[6, 71] med=20
  TN                                 continuous   uniq=6       range=[114, 224] med=141
  matched                            continuous   uniq=3       range=[9, 19] med=18
  alarms                             continuous   uniq=6       range=[53, 152] med=130.5
  event_recall                       continuous   uniq=3       range=[0.4286, 0.9048] med=0.8571
  event_precision                    continuous   uniq=6       range=[0.1111, 0.1452] med=0.1213
  event_F1                           continuous   uniq=6       range=[0.1979, 0.2169] med=0.2125

## candidate grouping columns (group sizes, no cutoff applied)
  model                              3 levels   n = 2, 2, 2
  rule                               2 levels   n = 3, 3
  -> no threshold is applied here on purpose. Pick one in Step 2
     against these counts and record it with its reason.

## wide-format scenario families
  event_*: recall, precision, F1

## intents this table can express
  comparison         2 categorical column(s) x 21 measure(s)
  distribution       per-group distributions of any measure; check group sizes before choosing a form
  relationship       21 measures can be crossed
  trend              temporal column(s): epochs, best_epoch
  flow_and_network   same entities observed under multiple scenarios -- category transitions can be traced
  uncertainty        repeated measures per entity -- spread can be shown

## open choices -- the user decides these.
## Phrase each in their language using these column names and
## numbers. Do not ask about anything not listed here.
  [split:model] model has 3 levels, group n runs 2-2 (median 2)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [split:rule] rule has 2 levels, group n runs 3-3 (median 3)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [marks] smallest model group has n = 2, largest n = 2
      opens: how each group is drawn. A fitted density needs enough points to be credible and the threshold is a judgement call, so decide it against these counts; showing the observations as well as the summary avoids the question entirely
  [wide:event] wide-format family event_* (recall, precision, F1)
      opens: which of these to show together, and whether as levels or as differences from a reference level
  [time:epochs] temporal column epochs
      opens: the resolution to plot it at; the native resolution is rarely the right one and aggregating is a decision, not a default
  [time:best_epoch] temporal column best_epoch
      opens: the resolution to plot it at; the native resolution is rarely the right one and aggregating is a decision, not a default

