# Data inputs and transfers

Datasets, source code, persistent checkpoints and exported results have separate
identities and lifecycles. Downloading results does not remove datasets or
checkpoint state. The API stores transfer metadata and, for parts sent through it,
bounded part buffers; large dataset payloads live on backend storage or the configured object store.

## Storage model

Every backend has one primary storage: shared storage on Slurm and
personal CPFS on PAI. A Run's `STATE_DIR` and `OUTPUT_DIR` and every verified dataset
tree live there, and it is the only storage training reads and writes.

On cloud backends, objects in OSS carry dataset parts and result archives between the
client and primary storage. The platform and the client move those objects through
signed part URLs, so a dataset's bytes do not pass through the API host.
Training code never reads or writes there. The one exception is a
[public directory](#directories-of-the-oss-bucket) that a job mounts read-only on PAI.
Slurm uses no
object store: parts arrive over SSH and its archive stays on shared storage.

On PAI, OSS is also where registered checkpoints are kept. In a Run that copies
checkpoints, the worker sends each registered generation to OSS while training runs,
the server checks OSS's own CRC-64 of every part against the worker's before it records
the copy, without moving the bytes itself, and that verified copy is the
checkpoint's authority. CPFS is then only a working area: once an Attempt has ended,
its results are published and every checkpoint it registered has a verified copy,
the platform removes that Attempt's `state/` from CPFS, by default 15 minutes later.
Snapshots, unpacked data and anything else in `STATE_DIR` that is not a registered
checkpoint are not copied and go with it; `outputs/` stays. A restore reads the
original CPFS files while they exist and the OSS copy after. See
[persistent checkpoints](persistent-checkpoints.md#object-store-copies-on-pai-dlc) and
[the state purge](recovery.md#checkpoint-copies-and-the-state-purge). For Slurm see
[managed Slurm retention](persistent-checkpoints.md#managed-slurm-retention).

A second location, if one is ever added, would map roles (runs, state, datasets) to
paths on declared mounts in the backend configuration. Clients and training code would
not change: `STATE_DIR` is still `STATE_DIR`. The storage scope that checks
`resume_from` would have to cover where state lives. None of this is implemented.

## Upload and reuse

Upload regular files directly (inheriting `project` and `executor` from `ml-exp.toml` or `ml-exp config` when omitted) and optionally bind a human-friendly `@alias`:

```bash
ml-exp data upload ./data/eval_suite --alias eval-v1
ml-exp data ls
ml-exp data show asset.ACTUAL_HASH
ml-exp data download asset.ACTUAL_HASH -o ./eval_suite.tar
```

Pass datasets to `ml-exp submit` via `--data eval=@eval-v1` (or `[data]` in `ml-exp.toml`). Inside the container:
- `DATASETS_JSON` maps each logical name (`"eval"`) to its verified read-only directory on backend storage; and
- `./data/<name>` (`./data/eval`) is automatically symlinked in the Run's working directory so training code can read relative paths (`data/eval/...`) without platform-specific wrapper scripts. There are two exceptions. On Slurm a Run whose code was delivered beside its image gets no such link, because all its Runs share that read-only copy of the code. A path `data/eval` that your own code already contains is kept. `DATASETS_JSON` is right everywhere.

For multi-gigabyte datasets downloaded or tokenized directly on remote compute nodes (such as FineWeb `.bin` shards), write them under `$PROJECT_CACHE_DIR` (`<mount_root>/project-cache/<project>` on both PAI CPFS and Slurm shared storage), which persists across Runs and is never removed by per-Attempt `state/` purges. Concurrent `ml-exp submit` calls referencing the same unmaterialized `--data` asset automatically coalesce onto one copy job, and once `READY` every subsequent Run mounts the verified tree read-only without re-running copy jobs.

The native client creates a deterministic plain tar in a temporary local file,
then sends 16 MiB parts, holding about one part in memory on the direct path. It needs
client-side space for that archive. Repeating an upload of unchanged bytes queries the
same asset and skips accepted parts; there are no `--state` or `--resume` options on
`data upload`. Keep the returned asset ID when a response is lost. A changed file
creates a different identity.

### Direct upload

On PAI the client sends each part straight to OSS. For each part it asks
the server for a ticket, a signed PUT for that one object of that Project, executor,
asset and part. A ticket lasts 300 seconds and cannot overwrite: it is valid only with
`x-oss-forbid-overwrite`, which is inside its signature. The client checks that the URL
is HTTPS on `*.aliyuncs.com`, has no user information and names that part, and it never
prints one. Each failing part is tried up to 12 times with a fresh ticket, waiting up
to a minute between attempts.

| Situation | What happens |
| --- | --- |
| The server is older and offers no tickets, or only `native-dataset-direct-upload.v1` | The whole upload goes through the server |
| The client is older (it sends no CRC-64) | The server refuses its first ticket with 422 `DATASET_DIRECT_UPLOAD_UNSUPPORTED` (a current server does not list v1, so such a client does not ask), and the client sends the whole upload through the server. Upgrade the client to upload directly |
| The executor has no object store (Slurm) | The whole upload goes through the server, chosen before any part is sent |
| OSS cannot be reached, or refuses | The upload stops and says so. Repeat it to resume, or add `--via-server` to send the remaining parts through the server. It never changes path by itself once parts are moving |

`--via-server` works anywhere, and both paths record the same parts, so one can finish
what the other started.

#### How a direct upload is verified

No byte of a direct upload passes through the server, then or later. The trust model:

- **The object store's CRC binds the stored bytes to what the client hashed.** For each
  part the client computes its SHA256 and its CRC-64/XZ, which OSS also computes and
  reports as `x-oss-hash-crc64ecma`. `part-uploaded` sends both. The server asks OSS for
  the object's size and CRC (`HEAD`) and records the part only when both match; a wrong
  object is removed and 409 `DATASET_PART_REJECTED` asks for it again.
- **The client's SHA256 is trusted.** The archive SHA256 is the asset's identity, and the
  member list with each file's SHA256 is its definition: the client computed both while
  packing and the server does not recompute them. A CRC-64 detects corruption in transit
  or in storage; it is not a cryptographic hash, so it does not defend against a client
  that lies about its own bytes. A client that can upload can already choose any bytes.
- **Every consumer verifies before use.** The PAI worker checks every member's SHA256
  before it publishes a tree, and a worker of this version or later also checks each
  part's CRC as it arrives; `data download` checks each part's CRC, then the archive and
  every member, before it writes the output.

`complete` makes an asset `ARCHIVED`. It sends one `HEAD` per part, with no lock held,
and requires each object to exist with its exact size and recorded CRC. Only `ARCHIVED`
assets give out read tickets, and each read ticket carries the part's `crc64`. A part
that is missing or changed means `complete` answers 409 `DATASET_PART_REJECTED`,
removes that part and accepts nothing; repeating the upload sends it again. A part
recorded before CRCs were kept (by a server older than this one) has nothing binding
its stored bytes to its record, so `complete` treats it the same way: one repeat of
the upload sends it again. Assets already `ARCHIVED` stay valid.

`--via-server` sends the bytes through the server, which hashes them itself, stores
the part, and checks the stored object by `HEAD` and CRC rather than reading it back.

`complete` costs one round trip to the object store per 16 MiB part, eight at a time;
the client allows it 1230 seconds.

### Using an asset

Run inputs use the ordinary native `data` field:

```json
{"data":[{"name":"training","asset_id":"asset.ACTUAL_HASH"}]}
```

The worker supplies `DATASETS_JSON`, mapping each input name to its verified
shared-storage directory. Training code reads the named directory from this map.
See [paths in the job](#paths-in-the-job).

`ARCHIVED` means the uploaded archive passed verification. `READY` additionally
means the selected backend has a verified shared-storage tree. These states are
not interchangeable.

| Backend | Delivery before training |
| --- | --- |
| Slurm | Client → bounded API buffer → connected SSH gateway → shared storage. Offline compute nodes read the shared cache. |
| PAI | Client → signed PUT to personal OSS objects (`--via-server`: through a bounded API buffer) → verified personal CPFS cache. Import runs before training, optionally in a separate CPU job. |

A cache is scoped to its executor/storage identity. An asset's presence on one
backend does not prove readiness on another. Partial trees and hash mismatches
are not accepted as ready data. Dataset directories remain outside results.

A job killed during publication can leave a tree with no receipt. The next `Complete`
verifies it, and if that fails, proves the uploaded parts against the archive hash,
removes the tree and builds it again. The parts stay until the new tree is READY. A
tree that has a receipt is never removed or rebuilt: a failed check on one is a
failure, and the bytes stay as found. See [recovery](recovery.md#interrupted-dataset-publication).

An upload's file list is limited to what one Run can mount: about 248 KiB, roughly
2,000 files with 30-byte paths. `data upload` refuses a larger dataset after packing
and before it sends anything; the server's Begin answers 422
`DATASET_MANIFESTS_TOO_LARGE` for any other caller. `data import-oss` learns the list while
it reads the tar, and fails with that `error` as soon as the list is too long. Package
many small files into fewer. The same applies to an import recipe at Run creation,
because a recipe does not go through Begin.

## Paths in the job

Two variables point at data, with the same meaning on Slurm and PAI:

- `DATASETS_JSON` is the one entry for declared inputs. It is a JSON object from
  each name in the Run's `data` field to that asset's verified directory, the same
  path the worker checks before training. It is absent when the Run declares none.
- `DATA_DIR` is this Project's data directory on backend storage, for data the
  platform did not deliver. When the Run declares `data_preparation`, it is instead
  the verified tree that script wrote. The platform does not create the Project
  directory for you, so it may not exist until something has been stored there.

Read declared inputs from `DATASETS_JSON` rather than building paths below
`DATA_DIR`: the layout under it belongs to the platform. There is no `INPUT_DIR`, and
no `/inputs` or `/outputs` path. On Slurm each declared dataset is also bound read-only
at its own path.

A dataset's bytes are hashed in full once per store, when it is published. Before
training, every job checks only the file set, sizes and read-only modes. A change that
keeps a file's size is not noticed at job start, so nothing else should write there.

## PAI preparation using an existing image

For PAI, an archive-verified asset can be used directly in the Run's `data`
field even when the API has no READY receipt yet. The worker imports and
verifies it on CPFS before starting training, or reuses an exact verified cache.
This inline preparation consumes the allocated job's running time and resources.
A Run's dataset manifests must fit 256 KiB together, and the full worker package,
including checkpoint metadata, must fit 8 MiB. Each dataset passed the limit at upload,
so a set that fails here holds several: it is refused with 422
`DATASET_MANIFESTS_TOO_LARGE` when the Run is created or prepared, before any CPU
copy job. `ready:null` alone does not prove that a physical cache is absent.

A separate CPU publication avoids doing that work on allocated training GPUs.
It is optional for this inline path:

Save one request ID before the first call and reuse a READY Runtime:

```bash
ml-exp data publish --project study --executor pai-h200 --asset asset.ACTUAL_HASH \
  --runtime runtime.ACTUAL_HASH --request-id YOUR_32_HEX_REQUEST \
  --confirmation 'PUBLISH asset.ACTUAL_HASH'
ml-exp data show --project study --executor pai-h200 --asset asset.ACTUAL_HASH
```

This uses 0 GPUs, 2 CPUs and 4 GiB, with a 3600-second running limit. It creates
no training Run or image build. Worker17 images first run `data-import
--bundle-output` into the CPU container's temporary archive, then `data-copy`
from that local file into CPFS. The temporary archive/configuration is removed
on exit. During the second phase, copying parts does not fetch signed URLs.

The complete command, channels, Runtime and request are retained before any
provider effect. Repeating the same call observes the same CPU job, including
after an API restart or launcher/URL change. Uncertain jobs are never replaced. A failed
one is replaced by a new request, or by a preparation that waits for the dataset.
`data show` reads cached evidence without querying the
provider. Only a complete verified READY receipt allows later training to reuse
the cache without another download.

The launcher and worker keep the config in a private scratch file. On the provider
request it travels in arguments of at most 64 KiB, and a request above 1 MiB is
refused before any provider call. Whether a provider passes the joined command to a
shell as one argument, which Linux limits to 128 KiB, has not been verified.

## Replace a failed copy

Repeat the original request until `data show` reports `new_request_allowed: true`.
That means the last observation proved this exact job FAILED, was CANCELLED or was
PREEMPTED. Then publish with a new request ID. A fresh provider
read must prove the same thing again before the new job is prepared.

Anything else returns `DATA_COPY_IDENTITY_CONFLICT` and creates nothing: a job that
was never prepared or never started, a submission with no provider record (absence
cannot prove an uncertain create did not land), a failed read, a running job, or
SUCCEEDED without READY. The worker exits non-zero unless READY was acknowledged, so
that last case is contradictory evidence.

The new job has its own deterministic identity from the new request ID. On PAI,
`--runtime` may name another READY Runtime; without it the original Runtime is kept.
The old job stays retained for `data diagnose`. Publishing the old ID again returns
`DATA_COPY_REQUEST_SUPERSEDED` and creates nothing. READY still requires the worker's
verified receipt.

A preparation that waits for the dataset does the same by itself: its next step after a
proven failure starts a new copy with an ID of its own. After three copies it answers
`DATA_COPY_FAILED`, and the server gives up a submission that waits for it. Find the cause,
then submit again under a new Run name. That starts a new copy.

## Read-only diagnostics

For an existing terminal PAI copy, retain its asset and publication request:

```bash
ml-exp data diagnose --project study --executor pai-h200 \
  --asset asset.ACTUAL_HASH --request-id ORIGINAL_REQUEST
# Read the retained diagnostic without contacting the provider:
ml-exp data diagnose --project study --executor pai-h200 \
  --asset asset.ACTUAL_HASH --request-id ORIGINAL_REQUEST --status
```

The first command creates or observes one deterministic diagnostic under that
original publication. Its complete intent is saved before submission; repeated
calls and response loss do not create another job. The diagnostic uses the
original image, 0 GPUs, 2 CPUs and 4 GiB, and a 300-second running limit. CPFS is
mounted read-only. It does not run data-copy, unpack files, publish READY, remove
parts or retry the original copy.

The report contains current available bytes/inodes, marker/state identity and
metadata hashes, modes/ownership, recorded part counts, part sizes, and an
existing-lock nonblocking check on the asset's own lock. Part contents are not read. Up to 128 part
entries are included with an explicit truncation flag. A missing lock is never
created. `statvfs` does not prove user-quota availability. The job logs its report
in numbered, hashed parts, at most 19 lines, so a long report survives provider line
limits. Until every part is readable the report stays `AWAITING_OFFLINE_LOGS`; a
later explicit observation can retrieve the rest.

To read what the provider recorded for the copy and its diagnostic, add `--provider`
(with optional `--lines`, up to 2000). This returns each job's reason, pods, events
and a redacted log tail, creates nothing, and stores nothing. The worker logs
`ML_EXPD_DATA_IO_ERROR` with the failing check.

## Existing OSS dataset objects

When the executor enables native OSS import, register a complete plain tar in
an approved personal or public dataset prefix. Replace the example byte count
and `ARCHIVE_SHA256` with the exact size and SHA256 of your tar.

```bash
ml-exp data import-oss --project study --executor pai-h200 \
  --object-key users/USER/datasets/version-1.tar \
  --sha256 ARCHIVE_SHA256 --archive-bytes 5368709120
ml-exp data download --project study --executor pai-h200 \
  --asset asset.ACTUAL_HASH --output ./downloaded-data.tar
```

Import creates one durable CPU job (0 GPUs, 2 CPUs, 4 GiB, up to one hour, or up to
4 seconds for each 16 MiB of a larger tar),
returning an `oss-import.v2` progress response without waiting for the tar. A tar above
337 GiB is refused with 422 `OSS_IMPORT_TOO_LARGE`, because a job ends after 24 hours. Repeat
`import-oss` with the identical source to reconcile the same job; it never submits
another job after an uncertain provider response. `data show --project study
--executor pai-h200 --asset asset.ACTUAL_HASH` reads its retained progress without
contacting the provider. A failed import stays failed; repeating it does not spend
another job. Inspect `error` before deciding on recovery.

OSS copies byte ranges into the ordinary immutable 16 MiB dataset objects. The
source ETag is pinned and conditional copies refuse a changed source. A trusted
Python verifier reads the actual destination objects once over the region's
internal OSS endpoint, checks the complete archive SHA256, each file and each
part, and reports through an import-only capability. No payload bytes or cloud
credentials pass through the API host. This does not depend on CRC64 being
available for copied objects. Parts of an unverified import cannot be downloaded
or used for training. Successful verification publishes `ARCHIVED`; separate CPU
publication is still required for CPFS `READY`. The source object stays intact.

Operators configure `oss_import_image` on the selected backend: an immutable
`repository@sha256:...` image providing `python3` (3.9 or later). A CPU `collector`,
object storage and exchange must also be configured; the collector and OSS must
be in the same region. The job mounts CPFS read-only and runs only the frozen
server-authored verifier script. The API advertises
`native-oss-dataset-import.v2`. Upgrade the client to 0.11.0 or later; the new
client requires this protocol and has no fallback to synchronous import.
Verified archives imported before this upgrade remain reusable without a job.

Downloads obtain object-part tickets, verify the archive and every file, and publish
one tar file at `--output`, which must not already exist. They do not unpack it.
Dataset downloads send no result ACK and never delete the dataset or the original
object. Bucket, endpoint, prefix and credentials are
operator configuration; credentials are not sent to clients.

## Directories of the OSS bucket

`ml-exp data ls --oss` lists one level of a directory in the configured bucket, with
the size of each file. It reads no object. Two directories are open: `public/datasets/`,
which is the default, and `users/USER/datasets/` of the operator's own OSS prefix.

```bash
ml-exp data ls --oss
ml-exp data ls --oss public/datasets/fineweb-edu/
ml-exp data ls --oss oss://BUCKET/public/datasets/fineweb-edu/sample/
```

One reply holds at most 1000 names. A longer directory prints the command for the next
page. Every client of the server sees the same names, because all of them use one API
token.

A job on PAI can open a directory below `public/datasets/` without a copy, when the bucket
and the executor are in one region. `ml-exp data ls --shared` lists these directories
with the other shared datasets, at most a minute late. Name one like any shared dataset:

```bash
ml-exp exec --executor pai-h200 --shared-data fineweb-edu -- ls /mnt/oss/fineweb-edu
ml-exp submit --executor pai-h200 --gpus 1 --shared-data fineweb-edu -- python train.py
```

PAI mounts it read-only at `/mnt/oss/NAME` with the personal role that the job already
holds. `ML_EXP_SHARED_<NAME>` holds the path, `DATASETS_JSON` maps the name to it, and a
Run also finds it at `./data/NAME`, unless its code has that path. `attach-eval` mounts what its Run mounted, on any
executor that offers it. A `data_preparation` script finds only the path.

The server asks the bucket whether the directory holds something before it creates a Run,
also for a continuation or a periodic evaluation. The Run then keeps the address: a retry
mounts the same directory and asks nobody.

| Limit | What to do |
| --- | --- |
| Only a directory right below `public/datasets/` whose name has letters, digits, `.`, `_` and `-` | Open a deeper directory inside the mount. Rename one with other characters |
| No hash: files can change between two jobs, and a Run records only the name and address | Use `--data` when a Run must name its exact bytes |
| Each read crosses the network | Copy the files you read often to `$PROJECT_CACHE_DIR` |
| A registered shared dataset of the same name wins | Give the directory another name |
| `ml-exp data sync` does not copy it, and gives no other dataset its name on that executor | Use `--src-path` with a directory on CPFS and another name |

## Cross-cluster data sync

If the OSS transfer cuts off the JSON manifest mid-record, the destination
fetches the manifest again from the beginning, with up to six attempts in
total. A partial data chunk resumes from its saved offset and must pass
SHA-256 verification. These reads do not repeat the upload or submit another job.

## Diagnosing a failed data sync

The JSON status includes the server's `phase` and `detail` when available.
Automatic feedback groups `DATA_SYNC_FAILED` by known phases and causes.
For example, a download that fails SHA-256 verification reports
`DATA_SYNC_FAILED DOWNLOAD_FAILED CHECKSUM_MISMATCH`. Unknown fields add
no label. The sync ID and raw diagnostic stay out of the feedback message.

## Native HTTP endpoints

- `GET /api/oss-datasets`: one level of a bucket directory; optional `prefix` and `page`,
  the previous reply's `next`. Health lists `oss-listing.v1`.
- `GET/POST /api/projects/P/datasets/E`: list assets or begin a definition.
- `GET /api/projects/P/datasets/E/A`: retained state.
- `PUT /api/projects/P/datasets/E/A/parts/NUMBER/SHA256`: exact raw part bytes, through
  the server. Older clients use this, and it stays.
- `POST /api/projects/P/datasets/E/A/upload-ticket`: `part`, `sha256` and `crc64`; one
  part's signed PUT. 422 `DATASET_DIRECT_UPLOAD_UNSUPPORTED` means this executor has no
  object store, or the request has no `crc64`: send the parts through the server.
  Health lists `native-dataset-direct-upload.v2` when the server has tickets.
- `POST /api/projects/P/datasets/E/A/part-uploaded`: `part`, `sha256` and `crc64`
  (CRC-64/XZ of the part, an unsigned integer); record a part sent with a ticket, once
  a `HEAD` shows the object at its exact size with that CRC.
- `POST /api/projects/P/datasets/E/A/complete`: verify every part by `HEAD`; no byte is
  read.
- `POST /api/projects/P/datasets/E/A/publish`: explicit backend preparation.
- `GET/POST /api/projects/P/datasets/E/A/publications/REQUEST/diagnostic`:
  retained diagnostic or explicit create/observe.
- `POST /api/projects/P/datasets/E/import-oss`: object key, SHA256 and archive bytes.
- `POST /api/projects/P/datasets/E/A/download-ticket`: one part's private ticket, with
  the part's `crc64` when the server kept one.

Part numbers start at zero. Identical parts are idempotent; changed bytes cannot
replace an accepted part, and a part removed by `complete` was never accepted. The native policy uses 16 MiB parts and at most 65,536
parts, subject to file-inventory bounds and actual destination capacity. No
4 GiB total-size limit or desktop staging is required. Metadata, hashes and
backend-specific readiness remain separate from payload retention.
