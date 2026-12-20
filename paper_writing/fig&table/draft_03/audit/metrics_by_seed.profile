# profile: paper_writing/fig&table/draft_03/source/metrics_by_seed.csv  (25 rows x 56 cols)

## columns
  model                              categorical  uniq=9     
  seed                               continuous   uniq=3       range=[17, 73] med=42
  frame_n                            continuous   uniq=1       range=[255, 255] med=255
  frame_positives                    continuous   uniq=1       range=[100, 100] med=100
  frame_negatives                    continuous   uniq=1       range=[155, 155] med=155
  frame_tp                           continuous   uniq=12      range=[10, 73] med=25
  frame_fp                           continuous   uniq=12      range=[35, 92] med=39
  frame_tn                           continuous   uniq=12      range=[63, 120] med=116
  frame_fn                           continuous   uniq=12      range=[27, 90] med=75
  frame_accuracy                     continuous   uniq=8       range=[0.3412, 0.5686] med=0.5529
  frame_balanced_accuracy            continuous   uniq=16      range=[0.2984, 0.5682] med=0.5039
  frame_macro_f1                     continuous   uniq=16      range=[0.2923, 0.5442] med=0.49
  frame_average_precision            continuous   uniq=19      range=[0.2749, 0.4874] med=0.4346
  frame_auroc                        continuous   uniq=19      range=[0.2628, 0.6112] med=0.5761
  frame_brier                        continuous   uniq=19      range=[0.2412, 0.3401] med=0.2415
  frame_ece                          continuous   uniq=19      range=[0.05364, 0.3552] med=0.05713
  core_n                             continuous   uniq=1       range=[197, 197] med=197
  core_positives                     continuous   uniq=1       range=[43, 43] med=43
  core_negatives                     continuous   uniq=1       range=[154, 154] med=154
  core_tp                            continuous   uniq=11      range=[3, 32] med=9
  core_fp                            continuous   uniq=12      range=[35, 92] med=39
  core_tn                            continuous   uniq=12      range=[62, 119] med=115
  core_fn                            continuous   uniq=11      range=[11, 40] med=34
  core_accuracy                      continuous   uniq=10      range=[0.401, 0.6447] med=0.6345
  core_balanced_accuracy             continuous   uniq=15      range=[0.2816, 0.5734] med=0.4856
  core_macro_f1                      continuous   uniq=15      range=[0.3057, 0.5272] med=0.4816
  core_average_precision             continuous   uniq=19      range=[0.1442, 0.2765] med=0.2461
  core_auroc                         continuous   uniq=19      range=[0.2434, 0.6031] med=0.5637
  core_brier                         continuous   uniq=19      range=[0.2223, 0.2263] med=0.2239
  core_ece                           continuous   uniq=19      range=[0.2275, 0.2561] med=0.231
  event_tp                           continuous   uniq=10      range=[5, 16] med=10
  event_fp                           continuous   uniq=13      range=[44, 127] med=51
  event_fn                           continuous   uniq=10      range=[0, 11] med=6
  event_predicted_events             continuous   uniq=13      range=[51, 143] med=61
  event_observed_gt_events           continuous   uniq=1       range=[16, 16] med=16
  event_fully_covered_gt_events      continuous   uniq=1       range=[2, 2] med=2
  event_partially_covered_gt_events  continuous   uniq=1       range=[14, 14] med=14
  event_unobserved_gt_events         continuous   uniq=1       range=[5, 5] med=5
  event_precision                    continuous   uniq=15      range=[0.0814, 0.2105] med=0.1628
  event_recall                       continuous   uniq=10      range=[0.3125, 1] med=0.625
  event_f1                           continuous   uniq=15      range=[0.1373, 0.3288] med=0.2597
  event_false_positive_events_per_evaluated_m continuous   uniq=13      range=[350.6, 1012] med=406.3
  event_full_coverage_recall         continuous   uniq=3       range=[0, 1] med=0.5
  event_matched_full_coverage_events continuous   uniq=3       range=[0, 2] med=1
  event_matched_boundary_mae_mm      continuous   uniq=3       range=[0, 0.142] med=0.142  missing=1
  event_boundary_metric_n            continuous   uniq=3       range=[0, 2] med=1
  event_first_threshold_hit_delay_s_mean continuous   uniq=0       missing=25
  event_first_threshold_hit_delay_s_median continuous   uniq=0       missing=25
  event_delay_metric_n               continuous   uniq=1       range=[0, 0] med=0
  threshold                          continuous   uniq=19      range=[0.19, 0.4553] med=0.4495
  fp_overlap                         continuous   uniq=8       range=[2, 35] med=10
  fp_no_overlap                      continuous   uniq=12      range=[35, 92] med=39
  p_min                              continuous   uniq=19      range=[0.02903, 0.4524] med=0.4468
  p_max                              continuous   uniq=19      range=[0.4482, 0.5862] med=0.4508
  p_std                              continuous   uniq=19      range=[0.0002429, 0.1216] med=0.0006095  tail=200x
  n_ge_half                          continuous   uniq=2       range=[0, 6] med=0

## candidate grouping columns (group sizes, no cutoff applied)
  model                              9 levels   n = 3, 3, 3, 3, 3, 3, 3, 3, ... (9 groups)
  -> no threshold is applied here on purpose. Pick one in Step 2
     against these counts and record it with its reason.

## wide-format scenario families
  frame_*: n, positives, negatives, tp, fp, tn, fn, accuracy, auroc, brier, ece
  core_*: n, positives, negatives, tp, fp, tn, fn, accuracy, auroc, brier, ece
  event_*: tp, fp, fn, precision, recall, f1
  p_*: min, max, std

## long-tailed measures (max/median > 8)
  p_std

## intents this table can express
  comparison         1 categorical column(s) x 55 measure(s)
  distribution       per-group distributions of any measure; check group sizes before choosing a form
  relationship       55 measures can be crossed
  flow_and_network   same entities observed under multiple scenarios -- category transitions can be traced
  uncertainty        repeated measures per entity -- spread can be shown

## open choices -- the user decides these.
## Phrase each in their language using these column names and
## numbers. Do not ask about anything not listed here.
  [split:model] model has 9 levels, group n runs 1-3 (median 3)
      opens: whether to split on it or pool over it, and -- if the group sizes above are uneven -- whether to drop the small ones, pool them, or keep them all. There is no default cutoff: any cutoff changes how many levels survive and therefore what number the figure states, so it is a decision to record, not one to inherit
  [marks] smallest model group has n = 1, largest n = 3
      opens: how each group is drawn. A fitted density needs enough points to be credible and the threshold is a judgement call, so decide it against these counts; showing the observations as well as the summary avoids the question entirely
  [scale:p_std] p_std spans 200x its median (0.0002429 to 0.1216)
      opens: log or linear axis; on linear most marks collapse together, on log the reader compares ratios instead of differences
  [wide:frame] wide-format family frame_* (n, positives, negatives, tp)
      opens: which of these to show together, and whether as levels or as differences from a reference level
  [wide:core] wide-format family core_* (n, positives, negatives, tp)
      opens: which of these to show together, and whether as levels or as differences from a reference level
  [wide:event] wide-format family event_* (tp, fp, fn, precision)
      opens: which of these to show together, and whether as levels or as differences from a reference level
  [wide:p] wide-format family p_* (min, max, std)
      opens: which of these to show together, and whether as levels or as differences from a reference level

