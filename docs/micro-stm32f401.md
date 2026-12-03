# A NUCLEO-F401RE board as a place a task's model runs

A NUCLEO-F401RE (STM32F401RE: Cortex-M4F at 84 MHz, 96 KiB of RAM, 512 KiB of flash) plugged into the machine that runs `anet` takes a task's decision model and answers the task's decisions, with the same answers, confidence, explanations, records and operator actions as on the machine's CPU (specs/0132, specs/0133).

## Setting it up

| Step | Who | Command |
|---|---|---|
| Write the site's device key, once | Anyone signed in | `anet board key device.key` |
| Build and flash the link firmware with it, once | Build machine with the board on USB | `micro/scripts/run-stm32f401-suite --firmware device.key` |
| Import a model for the board | A person allowed to import | `anet import model.tflite --for-board --ports ports.json --role <task> --name <name> --version <n>` |
| Run the task on the board | ConfigureAdmin | set `"device": "board"` in the task's settings (`PUT /v1/settings`) |

The service finds the board by its ST-LINK's USB IDs, or by the port `anet serve --board-port` names. The board takes only models whose device signature verifies under the key built into its firmware, and the import adds that signature with the site key. A board keeps two models; a refused upload leaves the one it serves serving.

`ports.json` names the model's inputs and outputs in the order the model holds them, each with its element (`f32`, `f64`, `i32` or `i64`) and shape. The inputs must be the task's: the sensor-pattern task takes one `window` of shape `[1, 513, 1]` and reads `forecast_error`, `time_error` and `frequency_error` of shape `[1]`.

## What it holds

| | |
|---|---|
| Model file | up to 128 KiB (`.tflite` or `.micro-trees`) |
| Model arena | 48 KiB |
| Operators | the list `micro/operators/stm32f401-decisions.txt`; a model needing another is refused at load, naming it |
| A run's bound | about 30 s, then the board's watchdog restarts it |

## The board's ST-LINK

On macOS, the board's ST-LINK firmware from 2019 stopped passing the host's bytes to the chip once the chip had answered, so the link stalled until the board was plugged in again; with V2J49M36 it did not. Update the ST-LINK with ST's updater (STSW-LINK007): `java -jar STLinkUpgrade.jar`, then Refresh device list, Open in update mode and Upgrade, and plug the board in again.
