# Provisioning a GPU VM

How to get a 2 L4 VM for training. Project `ai-e41b2`. Ask the user before
creating, stopping or deleting anything. VMs bill by the hour.

## How this works

A custom image is the saved state of the VM: Nix, the Flox cache config and the
Nix store with torch. We do not keep stopped VMs. When a VM is done, make an
image from it (section 1), copy results off (section 5), and delete the VM. The
next VM boots from that image. The image holds an old copy of `alphazero/`, so
sync it from the Mac after every boot (section 4).

The agent's last step after provisioning is to give the user the ssh command for
the VM it kept, with its real name and zone filled in:

```
gcloud compute ssh NAME --zone=ZONE --project=ai-e41b2
```

## Why Flex-start

Standard requests for L4 GPUs hit stockouts in every zone we tried. Flex-start
requests wait in a queue for up to 2 hours, and we send one to every North
American zone at once. The machine is `g2-standard-24` (24 vCPUs, 94 GB, 2 L4).
The 8 L4 `g2-standard-96` has never been available.

- A Flex-start VM stops itself at `--max-run-duration`, at most 7 days.
- 8 hour requests were granted in about 30 minutes. 2 day requests failed in
  every zone, twice. That is weak evidence that a shorter cap is easier to get.
  A 4 hour request to the three `us-central1` zones was granted in under a
  minute. Capacity varies by time of day, and one batch of 16 requests expired
  without a VM.
- A 300 iteration run takes about 2 hours, and the VM needs a few minutes at the
  end to copy results off. Pick a cap that leaves room for both.
- A stopped Flex-start VM keeps its disk, but restarting it needs capacity again
  and fails at once without it. Do not count on a restart.

## 1. Save the old VM's work as an image

Skip this on the first run. A new VM boots from an image, not from the old disk,
so anything on the old disk is lost unless it goes into an image. Copy `runs/`
off first if you want it locally (section 5). The image keeps it too, so a new
VM starts with the same `runs/`.

```
gcloud compute images create alphazero-nix-cuda-YYYYMMDD \
  --project=ai-e41b2 \
  --source-disk=OLD_VM_NAME --source-disk-zone=OLD_ZONE \
  --storage-location=us
```

The source VM must be stopped. A VM that hit its time cap is already stopped.
The image is 10 to 20 GB and bills for storage. The command has no `--async` and
can take over 15 minutes. If your shell times out, the image still finishes, so
list the images to check. Use a new image name if the date is taken. The latest
one is listed by `gcloud compute images list --no-standard-images`.

## 2. Request a VM in every zone

Use a new name each time. A stopped VM keeps its name in its zone, and a new
request with the same name fails there. Dated names avoid that. A VM cannot be
renamed while it runs, and a Flex-start VM may not come back after a stop, so
pick the name before you send the requests.

```
NAME=world-model-playground-az-l4-2x-YYYYMMDD
IMAGE=alphazero-nix-cuda-YYYYMMDD

for ZONE in us-central1-a us-central1-b us-central1-c us-east1-b us-east1-c \
  us-east4-a us-east4-c us-west1-a us-west1-b us-west1-c us-west4-a us-west4-c \
  northamerica-northeast1-b northamerica-northeast1-c \
  northamerica-northeast2-a northamerica-northeast2-b; do
  gcloud compute instances create $NAME --async --project=ai-e41b2 --zone=$ZONE \
    --machine-type=g2-standard-24 --provisioning-model=FLEX_START \
    --request-valid-for-duration=2h --max-run-duration=8h \
    --instance-termination-action=STOP --maintenance-policy=TERMINATE \
    --image=$IMAGE --image-project=ai-e41b2 \
    --boot-disk-size=200GB --boot-disk-type=pd-balanced \
    --shielded-vtpm --shielded-integrity-monitoring
done
```

- `us-east1-d` is left out. It rejects this configuration.
- `--async` returns at once. Without it, each command blocks while it waits.
- Image licences carry the NVIDIA driver, so no extra flags are needed.
- To start from a clean Ubuntu with the driver instead, swap the image flags for
  `--image-family=ubuntu-pro-accel-2404-amd64-nvidia-595` and
  `--image-project=ubuntu-os-accelerator-images`, then do section 6.

## 3. Check, and cancel the extras

```
gcloud compute instances list --filter="name=$NAME" \
  --format="table(name,zone.basename(),status,networkInterfaces[0].accessConfigs[0].natIP)"
```

`PENDING` is waiting, `RUNNING` is granted. Requests that fail drop off the list
after the 2 hour wait. Every `RUNNING` VM bills at once, so keep one and delete
the others. Deleting a `PENDING` request cancels it.

```
gcloud compute instances delete $NAME --project=ai-e41b2 --zone=ZONE --quiet
```

`delete` has no `--async`, so give the command a long timeout. One request can
start while you delete the rest, so list again afterwards.

## 4. Set up the new VM

Log in:

```
gcloud compute ssh $NAME --zone=ZONE --project=ai-e41b2
```

Two things need doing on every VM booted from the image. `/run` is cleared at
boot, so the driver symlinks are gone, and the code on the image is old, so sync
`alphazero/` every time.

On the VM, link the driver library for Nix-built torch:

```
sudo mkdir -p /run/opengl-driver/lib
sudo find /usr/lib -name 'libcuda.so*' -exec ln -s {} /run/opengl-driver/lib/ \;
```

From your Mac, in the repo root, copy the current code:

```
gcloud compute scp --recurse --zone=ZONE --project=ai-e41b2 \
  alphazero flake.nix flake.lock pyproject.toml $NAME:alphazero/
```

Check on the VM:

```
nvidia-smi
cd ~/alphazero
nix develop .#cuda --command python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

Expect `True 2`. It should be quick, because the image holds the Nix store. If
it downloads gigabytes, the store did not carry over.

Finish by giving the user the ssh command from the top of this file, with the
VM's name and zone.

Then train from `~/alphazero` with
`nix develop .#cuda --command python -m alphazero train --config PATH`. The
`cuda` shell runs Python 3.14 and torch 2.15. Each run writes `config.json`,
checkpoints and `metrics.jsonl` to `runs/`.

## 5. Copy results back

Do this before the VM stops. It stops at the cap, about 8 hours after it
started. `autoDelete` is on, so deleting the instance deletes its disk too.

```
gcloud compute scp --recurse --zone=ZONE --project=ai-e41b2 \
  $NAME:alphazero/runs ./runs-from-vm
```

Checkpoints load on the Mac with `python -m alphazero eval`, even when trained
on CUDA.

## 6. Setting up from a clean Ubuntu

Only needed if the image is gone. On a VM from the Ubuntu accelerator image:

```
curl --proto '=https' --tlsv1.2 -L https://nixos.org/nix/install | sh -s -- --daemon
```

Open a new shell, then enable flakes and the Flox cache, which holds the CUDA
torch build:

```
sudo tee -a /etc/nix/nix.conf <<'EOF'
experimental-features = nix-command flakes
extra-substituters = https://cache.flox.dev
extra-trusted-public-keys = flox-cache-public-1:7F4OyH7ZCnFhcze3fJdfyXYLQw/aV7GEed86nQ7IsOs=
EOF
sudo systemctl restart nix-daemon
```

Then do the driver symlinks and the code copy from section 4. The first
`nix develop .#cuda` downloads about 4 GiB.

## 7. Clean up

- Stopped VMs keep billing for their disk. Once an image holds what you need,
  delete the VM with `gcloud compute instances delete NAME --zone=ZONE`. Check
  that the image is `READY` first with
  `gcloud compute images list --no-standard-images`.
- Delete images you no longer need with `gcloud compute images delete NAME`.
- The old `world-model-playground-l4` (`g2-standard-96`) in
  `northamerica-northeast1-b` has a 1 TB disk, and other terminated VMs in the
  project (`world-model-playground-a100-on-demand` and
  `world-model-playground-ac-l4-32-20261216`) may keep disks billing. Check them
  with `gcloud compute instances list`.
- Copy results off before the cap. A VM that stops with results only on its disk
  needs a new VM from an image to read them, and capacity may not be there.
