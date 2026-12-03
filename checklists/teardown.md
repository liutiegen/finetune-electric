# Checklist - teardown

generated: 2026-12-03T17:01:53Z

Verified twice: once by hand during the run (when the scripted pass aborted early),
and again by the fixed `scripts/teardown.sh`, which now treats an already-deleted
cluster as a terminal state and reports a verdict instead of waiting.

| item | value |
|---|---|
| cluster c8e961b19862545eb8a23501ac78cbc31 | deleted (delete-cluster task `success`) |
| GPU node pool `fe-gpu-np` (npfa1e075fc2024050bf16f20a659d4ba3) | scaled to 0, removed with the cluster |
| CPU node pool `fe-cpu-np` (np1cfdd3e150c342ecaae2645312d0019d) | scaled to 0, removed with the cluster |
| stray pool `fegpu` (np4dfb3326ebc54507b180eae766096ce1) | deleted mid-run (bad CLI call; never above 0 nodes) |
| worker ECS i-uf6cw6wogksr1j32w46r (gn7t, **GPU**) | deletion protection cleared -> force-deleted |
| worker ECS i-uf6hqrz99ijw40g851c9 (g7) | force-deleted |
| worker ECS i-uf6cme1qht4wvvvnc1in (g7) | force-deleted |
| vSwitch `fe-node-vsw` (vsw-uf6auijikoytm85ozyzwf) | SNAT entry removed -> deleted |
| vSwitch `fe-pod-vsw` (vsw-uf6g6imomnahze8itl37b) | SNAT entry removed -> deleted |
| shared VPC vpc-uf60rmh8tz5wdtl4kwrdx | kept: the ACR-linked VPC, shared with other projects |

## Verified after teardown

    clusters in cn-shanghai:    dm-deploy, tt-compress, tt-train      (none of them mine)
    ECS in rg-aek62v7zhc2g5wy:  0
    fe-* vSwitches:             0
    GPU ECS in cn-shanghai:     3, all worker nodes of those other clusters

**TEARDOWN COMPLETE** — nothing from this run is billing.

## Retained on purpose

- OSS `bucket-finetune-electric`: merged checkpoints, adapters, results, comparison.
- ACR image `repo-finetune-electric:elec-v1` (10.3 GB).

## Lessons that cost time here

1. `delete-instance` fails on an ESS-created node while deletion protection is on;
   clear it first with `modify-instance-attribute --deletion-protection false`
   (that call takes `--region`, not `--biz-region-id`).
2. Deleting a cluster does not remove the SNAT entries it created, so its vSwitches
   stay undeletable with `DependencyViolation.SNAT`. `delete-snat-entry` needs
   `--snat-table-id`; there is no `--nat-gateway-id` flag.
3. `desired_size=0` is not a released instance — verify by listing ECS per resource
   group, not by trusting the pool.
4. Under `set -u`, one undefined variable (`$RESOURCE_GROUP_ID`) aborted the script at
   its *last* step, after everything had already been released. The run then looked
   like a failed teardown and the verification never printed.
5. A wait loop whose condition can never become true (`LEFT` empty because the API
   call failed, compared against `"0"`) burns its full timeout and reads as a hang.
   Every wait needs an "already in the target state" exit, and teardown above all
   must be safe to re-run.