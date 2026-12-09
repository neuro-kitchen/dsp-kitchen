# `dspk-device-template` — Pre-Built New Device Template

Connect any hardware sensor (Arduino, ESP32, Teensy, or a vendor SDK adapter) to **dsp-kitchen live** without compiling Rust.

## How It Works
1. Your sensor or driver emits the minimal **`DSKF` v1** binary packet (24-byte little-endian header + time-major samples + IEEE CRC-32; see `firmware/arduino_ppg/arduino_ppg.ino`).
2. `device.contract.json` declares the device's modality, channels, nominal rate, supported `dtype`s, chunk length, and optional closed-loop actuator ports.
3. `device.toml` configures the pre-built `dspk-device` container (`bin-then-zarr` recording, automatic `raw.bin` cleanup, QUIC + TLS + SPAKE2 pairing).
4. `smoke-test.sh` runs `dspk-device --self-test 5 --overwrite` to verify 0 drops and lossless `.bin -> .zarr` conversion before a real experiment.
