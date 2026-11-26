# The ESP32-S3 on the microcontroller tier

`micro/` runs models on an Espressif ESP32-S3 with Espressif's ESP-NN kernels (specs/0112). The board needs 16 MB of flash, and 8 MB of PSRAM for models whose arena does not fit in internal RAM. It runs trees, small dense nets, CNNs, LSTMs, binary nets and small encoders; it holds no language model.

## What runs where

| Step | Where | Command |
|---|---|---|
| Build the image and the firmware | Build machine, `--network none` | `micro/scripts/run-esp32s3-suite --firmware <device key>` |
| Run the test suite on a board | Build machine with the board on USB | `micro/scripts/run-esp32s3-suite --board <port>` |
| Write a tree model for the board | Build machine | `anet-micro-trees <model.trees> <file>` |
| Sign a model | Build machine | `anet-sign micro-model <model> --key <signing-key.json> --out <signature>` |
| Upload, run, roll back | The host the board is plugged into | `anet-micro-link --port <port> put / infer / rollback / info` |

The device key is the 32-byte public half of the site's signing key (`anet-sign micro-model ... --public-out <file>`). It is built into the firmware; the board serves only models whose signature verifies under it.

## Model slots and rollback

The firmware keeps two model slots. An upload goes to the slot not being served and is served only after its signature verifies and it loads; the slot served before stays as it was, and `rollback` serves it again after verifying it once more. An upload, even a refused one, replaces whatever the other slot held, so the board keeps one earlier model; every earlier version stays in `anet`'s model store. At start the board serves the active slot only if it verifies, and never switches slots by itself.

Each load and each answer comes back as a record naming the target, the kernel library, the model's SHA-256, the slot, the precision, the arena used and where it went, and the time taken.

## Security notes for integrators

- The firmware links no Wi-Fi, Bluetooth or network stack; the build refuses an image that does. The board's only way in is its USB serial link.
- A model that runs longer than 30 seconds restarts the board through the task watchdog, and `info` then names the watchdog as the reset reason.
- **Physical access is not covered by the firmware.** On a board whose eFuses are unburned, anyone who can put the chip into its download mode can write any firmware, with any device key. Secure boot V2 with flash encryption closes this, at the cost of a one-way eFuse change made by the site. No script or build in `micro/` burns eFuses or enables either; doing so is the site's decision, made with Espressif's tools.
- Antinet only advises: the firmware never drives a pin or an output.
