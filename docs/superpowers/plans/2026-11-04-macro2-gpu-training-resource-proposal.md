# GPU Training Resource Proposal

Status: **proposal only, not approval**. No instance has been rented. Previous
Native accounts and the new halted GPU smoke account remain immutable, including
all charged attempts and their halts. Do not use this document as an approval file.

## Recommendation

Start with **one NVIDIA RTX 3060 12 GiB**, at an actually quoted rate no greater
than **$0.25/hour**. This is a price ceiling assumption, not a fetched live offer.
Require a supported NVIDIA driver, Python 3.12, at least 16 GiB host RAM and four
vCPUs. A 24/80 GiB GPU is not justified by the current memory measurements.

The actual GTX 1660 test ran 1024 complete stance environments with 2.880 GiB
total-device VRAM and 2.046 GiB process-tree RSS. Larger rollout storage and JIT
staging need headroom; this does not establish throughput on an RTX 3060. Start
with 256 worlds and horizon 128, then measure 1024 within the approved resource
cap. No batch above the actually tested count is assumed safe or faster.

## One Approval Envelope

| Work | Proposed ceiling | Gate |
| --- | --- | --- |
| New independent local monitor validation | 300 active seconds, 5 GiB total VRAM, >=1 GiB free, 4 GiB tree RSS, one worker plus one compiler descendant | Explicit fresh authorization; preserve all old/current halts and charges; diagnose the unexpected monitor helper with recorded identities |
| Paid pilot | Two active GPU hours | Only after local monitor proof, image/environment verification and explicit GPU/financial approval |
| Conditional larger LL campaign | 18 additional active GPU hours, one GPU at a time | Pilot must pass physical/operational gates; three scratch seeds and controlled curriculum, not premature full HRL |
| Native frozen-policy diagnostics | Six 2 ms episode starts, <=186,000 total intervals and <=7200 active seconds, one worker, 4 GiB tree RSS | Separate new authority included in the approval; implement/test the new policy-observation adapter first; never draw from expired Native accounts |

Maximum active paid compute: 20 GPU hours. Maximum provider-billed wall time:
22 hours, including at most two hours of setup/idle overhead. At $0.25/hour this
is **$5.50 compute plus $1.50 total storage/transfer/fee allowance: $7.00 maximum**.
If the real quote, taxes, storage or provider terms do not fit, do not rent. Do
not silently substitute another GPU, financial ceiling or extra instance.

The provider/operator must enforce the real billed-wall-time and financial cap
and destroy/stop the rental and storage on time. The training CLI bounds owned
active jobs; stopping Python does not stop provider billing. Keep the complete
persistent account, including ledger, failures and checkpoint receipts. No
automatic credential discovery, rental API, upload or instance provisioning is
authorized by this proposal. Unspent pilot/campaign time is not a refund of any
historical job or authority to clear a halt.

## Acceptance And Stop Rules

- Reproduce resource monitoring with no unexplained helper or descendant. Retain
  identity diagnostics and fail closed on unavailable accounting or unknown work.
- Verify the hash-locked environment and actual GPU/driver. Build/boot the image
  or the documented isolated-environment path; image build is not currently tested.
- Recheck Native/GPU contact and control fidelity, including source separation,
  touchdown versus load, target capture, low friction and fatigue. The current
  short parity tests do not qualify complete learned transfers.
- Measure full learner throughput, memory, reset/capture behavior and steady
  update cost on the rented GPU. Do not extrapolate the old 1024-world stance
  result into whole-route or randomized-profile throughput.
- Pilot scratch PPO at the conservative rate with transactional KL admission.
  Report actual accepted/rejected Adam calls and physical outcomes, not BC MSE
  or reward alone. Add BC/residual comparison only with a validated exporter or
  explicitly bound baseline; never fabricate demonstrations from sparse traces.
- Promote stance to transfer and route only on real support, separation, loading,
  readiness and independent Native evidence. Preserve the contact/skill command
  contract for later High-Level PPO. Do not begin full hierarchical training
  before low-level physical validation.
- A cap, unknown exposure, monitor failure, missing checkpoint provenance or
  physical-parity regression stops dispatch. No automatic new account, retry,
  budget reset, halt clearing or source changes within an approved grant.

One explicit user decision should approve or reject this whole conditional
envelope and GPU/financial ceiling. It is not a series of per-experiment requests.
