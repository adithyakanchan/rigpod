---
name: rigpod
description: Run GPU pods and training/inference jobs on your local Linux GPU machine via rigpod MCP tools or CLI. Use when creating GPU pods, checking GPU capacity, sharing or queuing GPUs, managing templates/volumes/secrets/registries, running PyTorch/CUDA workloads, monitoring long GPU processes, fetching results, or cleaning up pods.
---

# rigpod Workflow Skill

`rigpod` manages local Linux GPU pods over Docker. Follow this workflow whenever running GPU workloads.

## Standard Workflow

1. **Check capacity first (`get-capacity`)**
   - Confirm free/shared GPU count, VRAM, external GPU usage, queued pods, and free disk space before creating a pod.
   - Check `list-templates` and `list-volumes` if reusable templates or dataset/model volumes already exist.

2. **Create a pod (`create-pod`)**
   - Always pass `keepAlive: true` for interactive/development/training pods whose image default command would exit immediately (such as `nvidia/cuda:*` or `pytorch/pytorch:*` base images).
   - Use `templateId` to launch from a saved template; any explicitly provided field overrides the template.
   - Use `gpuCount: 0` for CPU-only pods (rigpod isolates them from GPUs automatically).
   - Use `gpuShared: true` only when intentionally co-locating multiple pods on one GPU (VRAM is not hard-capped per pod).
   - Use `queueIfBusy: true` to queue the pod in FIFO order if the GPU is currently busy; it starts automatically as soon as capacity frees up.
   - Set `autoStopAfterMinutes` on exploratory or training pods so forgotten pods release the GPU automatically.
   - Attach persistent datasets or HuggingFace/model caches with `volumes: [{"volumeId": "...", "mountPath": "/data", "readOnly": false}]`.
   - Inject stored credentials with `secretNames: ["HF_TOKEN", "WANDB_API_KEY"]` instead of hardcoding tokens in commands.
   - `secretNames` replaces the template's list, and `[]` means none. If you use a different `image` than a template that has secrets, you must pass it. Ask the user which secrets the new image may have; don't just repeat the old list.
   - Template `env` values are always passed on, even to a different image.
   - Use `enableSsh: true` and/or `enableJupyter: true` when interactive SSH or JupyterLab access is needed; check `accessInfo` in `get-pod` for the SSH jump command or Jupyter tunnel. If several SSH keys exist on the server, ask the user which one to pass as `sshPublicKey`.
   - The Jupyter address in `accessInfo` has no token. Have the user run `rigpod jupyter <pod>` on the GPU server to get the sign-in link, so the token stays out of this conversation.
   - Pass a `requestKey` when retrying creation so retries never allocate duplicate pods.
   - `create-pod` returns immediately in `PROVISIONING` or `QUEUED` state. Poll `get-pod` until `status` is `RUNNING` and `gpuHealthy` is `true`.

3. **Run short setup commands (`exec-pod`)**
   - `exec-pod` takes an `argv` array (no shell interpolation) and is strictly capped at 25 seconds.
   - Never run multi-minute training or large downloads inside `exec-pod` — it will time out and kill the entire process group.

4. **Run long GPU jobs (`start-process`, `get-process`, `list-processes`, `stop-process`)**
   - Use `start-process` for training, evaluation, large downloads, or inference servers.
   - Jobs survive `rigpod serve` restarts. Write checkpoints and artifacts into `/workspace` (per-pod) or a mounted shared volume.
   - Monitor progress with `get-process` (`RUNNING`, `COMPLETED`, `FAILED`, `STOPPED`, `INTERRUPTED`, `exitCode`, bounded `outputTail`).
   - Stop jobs cleanly with `stop-process` (`TERM` → grace → `KILL` across the whole process group).

5. **Update, fetch results, and clean up**
   - Use `update-pod` to rename a pod or adjust/clear `autoStopAfterMinutes` live. Container-spec changes (`image`, `env`, `ports`, `volumes`, `gpuCount`, `secretNames`) require `recreate: true`, which keeps `/workspace` and shared volumes but **discards everything else on the container disk**. Changing `image` on a pod with secrets also requires `secretNames`.
   - Before deleting a pod, fetch any needed files from `/workspace` (via `exec-pod` for small text/JSON or `rigpod cp <pod>:/workspace/... <local>` for binary checkpoints).
   - `stop-pod` releases the GPU (and promotes queued pods) while keeping the container disk and `/workspace` intact.
   - `delete-pod` permanently removes the container AND `/workspace` (shared volumes are NOT deleted). Always confirm results are saved first.

## Handling Credentials

- Don't ask the user to paste a secret or password into the conversation. Have them run `rigpod secrets set NAME` or `rigpod registries add` on the GPU server, which prompts privately, then refer to it by name.
- Don't put credentials in `env`, commands, or job inputs. Job inputs and outputs are stored unencrypted.
- Don't print environment variables of a pod that has secrets.

## Using the Server From Outside the Local Network

If the user wants to reach rigpod from another network, or the connection fails while they are away from home, have them run `rigpod remote-setup` on the GPU server. It prints the laptop steps for Tailscale and changes nothing. Agent configuration does not change; only `HostName` in the laptop's SSH alias does.

## Local Serverless Workflow (Scale-to-Zero Endpoints)

Use serverless endpoints when you want on-demand JSON inference or to multiplex multiple GPU models on one GPU without manually stopping/starting pods:

1. Check `get-capacity` (note `reclaimableGpuCount` — GPUs held only by idle scale-to-zero workers can be reclaimed immediately).
2. Create an endpoint with `create-endpoint`:
   - Choose `workerMode: "http"` for standard HTTP inference servers (set `httpPort`, `httpHealthPath`, `httpInvokePath`) or `workerMode: "sdk"` for pull-based serverless worker images.
   - Attach a shared volume for HuggingFace / model weights so cold starts don't re-download weights.
   - Keep `minWorkers: 0` on single-GPU hosts so idle workers scale to zero and can be preempted by pods or other endpoints.
3. Submit work with `run-job` (pass `waitSeconds` up to `45` for fast sync responses, or omit it for async).
4. Poll status, progress, output, and incremental stream chunks with `get-job` (pass `sinceSeq: 0`, then `nextSinceSeq`).
5. Cancel stuck/unwanted jobs with `cancel-job` or clear a backlog with `purge-endpoint-queue`.
