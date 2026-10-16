# Internal reports (copies)

Verbatim copies of the project's working documents that `docs/*.md` cite. They were written
during development on the author's machine, so absolute paths in them (`/home/...`,
`~/handoff/spot/...`, `spot_container:/root/...`) point at that machine; the files they name are
in this repo under the layout described in `docs/ARCHITECTURE.md` (find a file by name in
`docs/FILE_MANIFEST.md`). Logs, bags and episode artifacts they mention are not shipped.

| file | what |
|---|---|
| `isaac_stack_integration_plan.md` | The Isaac full-stack port, stage by stage (S0-S4), with every measurement, failure and fix through 2026-08-15. Sections 8-14 are the recipe. The single most useful document. |
| `RUN_ISAAC6_STACK.md` | The Isaac Sim 6.1 run recipe and validation record (`expsmall4v6`, 2026-09-18). |
| `expsmall4v6_vs_expsmall3.txt` | Side-by-side metrics of the validated 6.1 episode and its 5.1 reference. |
| `seal_v2_design.md` | Design of frontier seal v2 (why v1 parked the robot). |
| `dune_world_small_report.md`, `dune_world_report.md`, `ramp_world_README.md` | The test worlds. |
| `HARDWARE_PORT_CHECKLIST.md` | Real-robot bring-up checklist for the Nav2 chain (2026-07-22/23). Its §8 md5 table for the `nav2r_*` files is stale (later revisions); `docs/FILE_MANIFEST.md` is current. |
| `nav2_ab_report.md` | Webots controller A/B that chose MPPI + the A* relay. |
| `sessions/2026-07-2*.md` | Session handoffs of the last hardware sessions: proven real launch recipe, hardware findings, the stage-1b policy deployment. |
| `SYNTHESIS.md`, `rough_env_training_report.md`, `stage1c_report.md`, `stage1d_report.md`, `deploy_stage1_report.md` | RL walking-policy research, training and deployment. |
