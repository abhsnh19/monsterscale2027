# Measuring real EBS tiers (the stronger experiment)

`iopscap` emulates a storage tier by capping cgroup read IOPS on a faster disk. It limits
throughput, adds no latency, and on EBS the instance and volume have their own limits too. The
stronger result is to re-run the **uncapped** sweep on volumes with real, different limits and
compare. The data does not need rebuilding: build once, change the volume's performance in place,
re-measure.

## Why in place

gp3 IOPS/throughput and volume type can be changed live (Elastic Volumes), data intact. The
golden volume, corpus, `build.json` and `recall.json` stay as they are. Only the measurements are
re-taken.

## Procedure (per tier)

Tier 1 is the first full run (`STORAGE_LABEL=gp3-3000iops`). For each next tier:

```
# 1. archive the measurements of the tier just finished (keeps build.json / recall.json / golden volume)
./ec2/archive_tier.sh auto gp3-3000iops

# 2. change the volume, from your laptop (or the console). Find the data volume id first.
aws ec2 modify-volume --volume-id vol-XXXX --volume-type gp3 --iops 16000 --throughput 1000
aws ec2 describe-volumes-modifications --volume-ids vol-XXXX   # wait for "optimizing" or "completed"

# 3. re-measure: skip the emulated caps and the already-done one-off stages
SKIP_IOPSCAP=1 SKIP_SIZING=1 STORAGE_LABEL=gp3-16000iops PROFILE=auto ./ec2/run_all_ec2.sh
```

Suggested tiers: `gp3-3000iops` (default), `gp3-16000iops` (+ 1000 MB/s), `io2-32000iops`
(`--volume-type io2 --iops 32000`; io2 needs an instance type that supports it at that IOPS), and
optionally an instance-store NVMe run (`nvme`) on a separate `r6id` instance, which needs its own
build because the data lives on the instance store.

## Notes

- Wait for the modification to reach `optimizing`/`completed` before step 3, and wait until the
  fio baseline in the new run reports the new IOPS ceiling (`disk_baseline.json`). The run records
  it at the start, which is your proof the tier is in effect.
- The instance has its own EBS bandwidth and IOPS ceilings. If qd128 IOPS in `disk_baseline.json`
  stops at a number below the volume's setting, the instance is the limit; use a bigger instance
  for the high tiers and note it.
- Change one thing at a time. Same instance, same data, same container limits; only the volume
  differs. `storage_label` in every row keeps the tiers apart; archived runs sit in
  `results-archive/<profile>-<label>/`.
- Plot: the per-tier `summary.csv` files share columns, so overlay `tps` vs `ratio` for each tier
  to show how the knee and depth move with real storage.
- Archiving and re-measuring a tier resets only measurements. Do not delete `/data/containers`
  (it holds the golden volume), or the build has to be redone.
