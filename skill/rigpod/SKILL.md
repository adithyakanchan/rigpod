---
name: rigpod
description: Run GPU pods and training/inference jobs on your local Linux GPU machine via rigpod MCP tools or CLI. Use when creating GPU pods, checking GPU capacity, running PyTorch/CUDA workloads, monitoring long GPU processes, fetching results, or cleaning up pods.
---

# rigpod Workflow Skill

`rigpod` manages local Linux GPU pods over Docker. Follow this workflow whenever running GPU workloads.

## Standard Workflow

1. **Check capacity first (`get-capacity`)**
   - Confirm free GPU count, VRAM, external GPU usage, and free disk space before creating a pod.
   - If another process is using VRAM on the GPU, check whether enough free VRAM remains for the job.

2. **Create a pod (`create-pod`)**
   - Always pass `keepAlive: true` for interactive/development/training pods whose image default command would exit immediately (such as `nvidia/cuda:*` or `pytorch/pytorch:*` base images).
   - Pass a `requestKey` when retrying a pod creation so retries don't allocate duplicate pods.
   - Use `gpuCount: 0` for CPU-only pods (rigpod isolates them from GPUs automatically).
   - `create-pod` returns immediately in `PROVISIONING` state. Poll `get-pod` until `status` is `RUNNING` (or `ERROR`), watching `pullProgress` during image pulls.
   - Verify `gpuHealthy: true` on GPU pods before launching training.

3. **Run short setup commands (`exec-pod`)**
   - `exec-pod` takes an `argv` array (e.g. `["python3", "-c", "import torch; print(torch.cuda.is_available())"]` or `["sh", "-c", "..."]`) and is strictly capped at 25 seconds.
   - Use `exec-pod` for environment checks, installing small packages, writing scripts into `/workspace`, or inspecting outputs.
   - Never run multi-minute training or large downloads inside `exec-pod` — it will time out and kill the process group.

4. **Run long GPU jobs (`start-process`, `get-process`, `list-processes`, `stop-process`)**
   - Use `start-process` for training, evaluation, large downloads, or inference servers.
   - Pass an explicit `argv` array, e.g. `["python3", "/workspace/train.py"]`, and a descriptive `name`.
   - Write checkpoints, metrics, and final artifacts into `/workspace` so they persist across `stop-pod` and can be copied out.
   - Monitor progress with `get-process` (returns live status `RUNNING`/`COMPLETED`/`FAILED`/`STOPPED`/`INTERRUPTED`, `exitCode`, and bounded `outputTail`).
   - Stop a runaway or finished server job with `stop-process` (sends `TERM` to the whole process group, then `KILL` after `graceSeconds`).

5. **Fetch results and clean up**
   - Before deleting a pod, fetch any needed files from `/workspace` (via `exec-pod` for small text/JSON outputs or `rigpod cp <pod>:/workspace/... <local>` / `scp` for binary artifacts).
   - `stop-pod` releases the GPU while keeping the container disk and `/workspace` intact (restart later with `start-pod`).
   - `delete-pod` permanently removes the container AND deletes `/workspace`. Always confirm results are saved before calling `delete-pod`.

## Troubleshooting

- **`PROVISIONING` stuck or `ERROR`**: check `get-pod` `pullProgress` and `error`.
- **`gpuHealthy: false`**: check `gpuHealthDetail` in `get-pod` and run `rigpod doctor` on the GPU host.
- **409 Conflict on `create-pod` or `start-pod`**: another pod holds the GPU. Run `list-pods` and stop or delete unused pods.
- **Container deleted externally**: `start-pod` refuses to recreate silently because container disk changes are lost (`/workspace` is still intact). Pass `recreateIfMissing: true` only when that is acceptable.
