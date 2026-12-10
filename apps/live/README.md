# dspk-live

dsp-kitchen's live app: connect to dspk devices, direct a run, follow it live. It is made of the
same core as dspk-app (`packages/app/ui`) with the devices on, and its own entry; plan 70 in the
repository's notes.

| Folder | Crate | What |
|---|---|---|
| `app/` | `dspk-live` | the app (`dspk-live`): opens on the devices; a tap in Explore follows the run with its live bar (state, Preview, Record, Stop, Mark, Live) |
| `device/` | `dspk-live-device` | the headless programs: `dspk-device` (next to a sensor) and `dspk-coordinator` (the recording machine's sources); see `device/README.md` |
| `legacy/` | `dspk-live-legacy` | the first live GUI (its own views, live H.264 video), kept until `dspk-live` shows live video, then deleted |
| `deploy/` | | a mock rig in Podman (two devices and a coordinator), `run-rig-pod.sh` |

```sh
cargo vr dspk-live            # the app
cargo vr dspk-device -- --help
```
