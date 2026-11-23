# 0078 Home site example: hub sensors, a bulb and one reference per sensor

| Field | Value |
|---|---|
| Status | Approved |
| Implements | More of a site's shape in the home example of specs/0075: several sensors of different kinds on one site, each judged against its own normal; AGENTS.md section 2 (no outbound connections unless a spec defines them), section 3 (every decision explained and logged, the operator decides), section 6 (never act on a machine by itself) |
| Affects | `engine/crates/anet-pipeline` (the `Task` trait), `engine/crates/anet-sensors` (references per sensor), `engine/crates/anet-objects` (the trait change only); `examples/home-site/` (`agent/`, `web/`, `devices.env.example`); `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-20 ("approve and do it fast", with the `Task` trait change as written); revision 2 on 2026-11-20 ("Approve and build") |

## Problem and outcome

A real site has many sensors of different kinds on one machine. Some, like temperatures, power and pressures, are series a model can judge. Others are events, like a door that opened or motion in a hall. The home example of specs/0075 shows two devices, so it cannot show that. It also cannot show the case every site has, where many sensors run through one task and each has its own normal. Today the sensor-pattern task holds one reference series for the whole task, so a second sensor is judged against the first one's noise. A temperature judged against the plug's watts gives confidences that mean nothing.

The home now has a Tapo H100 hub with a T110 contact sensor, a T100 motion sensor and a T315 temperature and humidity sensor, plus a Tapo L530 bulb. This spec defines the outcome as follows. With one command, the screen shows the door's state, motion, the temperature and humidity, and the bulb, beside the camera and the plug. Temperature, humidity and power are each judged by the same sensor-pattern task against their own reference, and each decision carries its own confidence. The bulb changes only when a person taps. When a device at a configured address turns out to be a different device, the screen says which device answered.

## Intent

Let one decision task judge many sensors, each against its own reference, and show that in the home example with the new hub sensors and bulb.

## Context

Each fact says whether it was measured, read from source or cited.

- **The address change.** The router gave the plug's old address, 192.168.0.29, to the H100 hub, and the plug moved to 192.168.0.10. The agent then read the hub as if it were a P115. That failed as `missing field charging_status` on device info and `UNKNOWN_METHOD` (-1002) on energy usage, and the screen showed only that error (measured 2026-11-19). A full sweep of 192.168.0.x and the Tapo app's device info found the plug.
- **Devices** (measured 2026-11-19 over the local protocol with the account in `site/devices.env`):
  - H100 hub at 192.168.0.29, firmware 1.7.10. It reports three children: T110 "antiguard", T100 "antimotion" and T315 "antitemp".
  - L530 bulb at 192.168.0.30, firmware 1.1.9. It reads on, brightness 100.
  - All three hub reads took 0.71 s together. Every child reports `report_interval` 16 s.
  - T110: `open` true or false, plus trigger logs with Open, Close and KeepOpen events and their times.
  - T100: `detected` true or false, plus trigger logs of Motion events and their times.
  - T315: `current_temperature` 27.6 °C and `current_humidity` 57 %. It also keeps records for the last 24 hours at 15-minute intervals (4 held at the time).
- **Library.** `tapo` 0.13.0, the version already locked, has `h100`, `l530`, and hub child handlers `t110`, `t100` and `t31x` chosen by nickname or device id (read from the `.pyi` stubs).
- **Task trait.** `anet_pipeline::Task` has `build_input(&self, case)` and `interpret(&self, outputs)`, so `interpret` never sees the case (read from source, `anet-pipeline/src/lib.rs:64`). The sensor task's site settings hold one `floor.reference` series, and the noise floor built from it is part of the task's config (read from source, `anet-sensors/src/task.rs`). specs/0075 met the same limit in the detector, whose boxes stay in the detector's square because `interpret` cannot see the frame size.
- **Window length.** A sensor-pattern case is 513 samples. At one reading every 16 s, a window fills in 2 h 17 min.

## Scope

In:

- **Engine.** `Task::interpret` receives the case it is interpreting. The sensor-pattern task's settings hold a reference series per sensor name, and each case is judged against the floor of its own sensor. The detector gets the trait change and nothing else.
- **Agent.**
  - It reads the hub's three sensors and the bulb.
  - It samples temperature and humidity every 16 s and judges each as its own sensor through the sensor-pattern task, beside the plug.
  - It shows the door and motion state with their latest events.
  - It switches the bulb on or off when a person taps.
  - It checks the model at every configured address before it uses the device.
- **Screen.**
  - Overview: door, motion, and temperature with humidity, each with its time.
  - Energy, renamed Sensors: a panel per judged sensor with its own reference progress and decisions.
  - Devices: the bulb switch, and the hub and its children with their connection state and battery.
- **Settings.** `devices.env.example` gains `HUB_HOST`, `BULB_HOST`, `DOOR_SENSOR`, `MOTION_SENSOR` and `CLIMATE_SENSOR`. The last three are hub nicknames.

Out:

- **A model on door or motion events.** A contact or motion bit gives a model nothing to judge, so the screen shows them as events. Feeding them to the detector or the explanation as context needs a decision input that does not exist yet, and is recorded in TODO.md.
- **Finding devices by MAC address or by broadcast discovery.** The model check below makes a moved device visible. Broadcast discovery would add a new kind of traffic on the home network and is left for a later spec.
- **The T315's 24-hour history as the reference.** Its 15-minute spacing differs from the 16-second readings, and the noise floor comes from first differences, so a reference at another spacing would set a wrong floor.

## Requirements

- **MORE-1** The `Task` trait's `interpret` SHALL receive the case it interprets, beside the outputs.
- **MORE-2** The sensor-pattern task's settings SHALL hold one reference series and scale for each sensor name, and the task SHALL judge each case against the noise floor of the sensor that case names.
- **MORE-3** IF a case names a sensor that has no reference in the settings, THEN the task SHALL refuse the case with a typed error naming that sensor, and no decision SHALL be recorded. IF the settings carry no sensor, a repeated sensor name or an unsound reference, THEN the task SHALL refuse the settings and name the sensor. The single-series form of specs/0013 SHALL be refused with an error that names the new form.
- **MORE-4** The agent SHALL sample the T315's temperature and humidity once every 16 seconds. Each SHALL be its own sensor in the sensor-pattern task with its own first full window as its reference, exactly as specs/0075 HOME-4 and HOME-5 define for the plug.
- **MORE-5** The agent SHALL read the door's open state and the motion state at least every 16 seconds, show the newest Open, Close and Motion events with their times, and submit them to no task.
- **MORE-6** (withdrawn 2026-11-20: replaced by MORE-18, which allows the automation of MORE-17)
- **MORE-17** WHILE a person has switched the door automation on, WHEN the door sensor reports a new Open event, the agent SHALL turn the bulb off and put the run on the timeline. The automation SHALL be off when the agent starts, SHALL never act on events already in the sensor's log at start, and SHALL show a failure in one sentence.
- **MORE-18** The bulb SHALL change state only when a person sets it on the screen, or through the automation of MORE-17 while a person has it switched on. No decision or timer SHALL change it.
- **MORE-7** WHEN the agent connects to a configured address, it SHALL read that device's model. IF the model is not the one that setting expects, THEN the agent SHALL not use the device, and the screen SHALL show one sentence naming the address, the model that answered and the model expected.
- **MORE-8** The agent SHALL make no network connection other than to the camera, the plug, the hub, the bulb and the anet socket. This extends specs/0075 HOME-2 by the hub and the bulb.
- **MORE-10** WHEN a person sets the bulb's brightness, colour (hue and saturation) or white temperature on the screen, the agent SHALL send that one setting to the bulb, and the screen SHALL show the bulb's own reported state after it. The screen SHALL refuse a brightness outside 1 to 100, a hue outside 0 to 360, a saturation outside 1 to 100 and a white temperature outside the bulb's 2500 to 6500 K. Only a person's action SHALL change the bulb.
- **MORE-11** WHEN a person starts the hub's siren on the screen, the agent SHALL play the ringtone, volume and length the person chose, for at most 300 seconds; WHEN a person stops it, the agent SHALL stop it. No decision, event or timer SHALL start it.
- **MORE-12** WHEN a person sets a timer on the plug ("off in 30 minutes"), the agent SHALL set the plug's own countdown and show it, and the person SHALL be able to clear it. The plug carries the timer out; the agent sets no timer of its own.
- **MORE-13** The screen SHALL show the plug's energy today and this month and its time on today, as the plug reports them, and the T315's own 24-hour record at 15-minute steps.
- **MORE-14** The screen SHALL show one timeline of what happened in the home, newest first: door events, motion events, camera decisions of tracked kinds and sensor decisions sent to a person, each with its time and source.
- **MORE-15** WHEN a decision is shown to a person, the screen SHALL offer the device actions that fit its source (sound the siren, turn the bulb on, switch the plug off) beside Confirm and Dismiss. Taking one SHALL be the person's tap, SHALL be recorded in the agent's timeline with the decision it answered, and SHALL never be taken by the agent.
- **MORE-16** Every control SHALL show its device's state as the device reported it, never the state the screen asked for, and SHALL show the device's refusal in one sentence when a change fails.
- **MORE-9** IF the hub, a child sensor or the bulb fails or a child's battery is low, THEN the screen SHALL show one plain sentence for that source with its last good value and time, as specs/0075 HOME-9 defines.

## Verification

| ID | How | Evidence |
|---|---|---|
| MORE-1 | `cargo test -p anet-pipeline -p anet-sensors -p anet-objects`; `cargo test --workspace` with every test setting, since a public trait changes | Owed |
| MORE-2, 3 | `cargo test -p anet-sensors`: two sensors with different references give different floors and verdicts for the same window; an unknown sensor, an empty map, a repeated name, an unsound reference and the old form are each refused with the sensor named | Run 2026-11-20: `cargo test -p anet-sensors --lib` 11 passed, with three new tests: one window judged against two sensors' floors gives `real` at 0.2 and `not-real` above 0.95; an unknown sensor is refused naming it in `build_input` and `interpret`; empty, unnamed, repeated and unsound floors and the old `floor` form are each refused naming the sensor |
| MORE-4 | Agent unit test of the per-sensor buffers; real run until the first temperature decision, about 2 h 17 min, with its record read back from `/v1/records` | Unit tests run 2026-11-20: two sensors take their own references and send their own windows; a flat reference starts again. Real run started 2026-11-20 with all three series taking their references; the first decision is owed |
| MORE-5 | Real run: open and close the door and walk past the motion sensor; read the screen and the agent's state | Run 2026-11-20: the door read open with its last five Open, Close and KeepOpen events, and the motion sensor its last five Motion events, on the screen and in `/api/state`; no case was sent for either. A live open and close is owed |
| MORE-6 | Withdrawn | — |
| MORE-17 | Agent unit test: no action on the starting log, none while off, one per new opening, none for a close; real run: switch it on, open the door, read the bulb and the timeline | Unit test run 2026-11-20 passed (12 agent tests). Real run 2026-11-20: switched on from the screen ("turned on by you" on the timeline); the door opened at 22:23:15 UTC, the bulb then reported off, and "Light turned off because antiguard opened · automation" sat beside "Door opened" on the timeline. The same run showed camera entries flooding the timeline as the detector flipped between person and nothing; they are now one per kind per minute |
| MORE-18 | Code review: the bulb's change calls are reached only from the API routes a person's action reaches and from MORE-17 | Owed |
| MORE-7 | Agent unit test with a stub reply of the wrong model; real run with `PLUG_HOST` set to the hub's address | Run 2026-11-20: agent unit test passed; on the real network the plug handler pointed at 192.168.0.29 refused with "The device at 192.168.0.29 is model H100, not the P115 this setting expects." |
| MORE-8 | Real run: list the agent's sockets (`lsof -i -P -p`) | Owed |
| MORE-10 | Agent unit tests of the range checks; real run: set a brightness, a colour and a white temperature, read the bulb back | Run 2026-11-20: unit test of every range bound passed (11 agent tests). Real run from the sheet: blue preset, then the bulb reported hue 200 and saturation 100; the 2700 K preset and a drag to 39 %, then the bulb reported 2700 K at 39 % |
| MORE-11 | Code review (one call site for play and stop); real run: a short siren started and stopped from the screen | Owed |
| MORE-12 | Real run: set a one-minute timer, read it back, clear it | Run 2026-11-20: "15 min" on the sheet showed "Turns off in 15 min" read back from the plug; Cancel timer, and the plug reported no timer |
| MORE-13 | Real run: read the screen against the Tapo app | Owed |
| MORE-14 | Real run: open the door and walk past the sensors; read the timeline | Run 2026-11-20: the timeline showed camera, motion and door entries newest first, each once; unit test of the order, the deduplication and the bound passed |
| MORE-15 | Code review (no device call outside the API routes a person's tap reaches); real run: one action from a decision card | Owed |
| MORE-16 | Real run with the bulb powered off: the control shows the refusal and the last reported state | Owed |
| MORE-9 | Real run: take the battery out of one sensor and power off the bulb; read the screen | Owed |

## Design

- **The case reaches `interpret`, rather than a second task name per sensor.** A task name per sensor needs an engine registration for each sensor, which does not scale to a site with hundreds. Keeping the reference in the case moves the site's normal out of the signed settings and into whatever program sends the case. Passing the case to `interpret` changes the three implementers and the pipeline's tests once. It also lets the detector give boxes in frame pixels later, which specs/0075 could not do.
- **References keyed by sensor name in the site settings.** They stay where an engineer sets them and where the settings log records each change. Rejected: a fallback to one shared reference for unknown sensors, which would judge them against the wrong noise without saying so.
- **Events shown, not judged.** See Scope.
- **A model check, not fixed addresses.** It turns a moved device into a plain sentence and keeps the agent's traffic to the addresses a person typed in. Reserving addresses in the router fixes the cause, and the example's notes will say so.
- **Device controls, all at a person's tap.** Each device's full local interface was read from the library (2026-11-20): the L530 sets brightness, hue and saturation and a white temperature; the H100 plays any of its ringtones at a chosen volume and length and stops; the P115 reports energy today and this month and runs its own countdown timer; the T315 keeps a 24-hour record; the T100 and T110 keep trigger logs. The screen offers each of these. Rules and schedules on the devices are left out: they would make a device act with no person in the loop, which AGENTS.md section 6 forbids Antinet to arrange.
- **Decisions lead to a person's action.** A decision card offers the actions that fit what it is about. Antinet advises and the person acts in one tap, which is the operator model of AGENTS.md section 3 shown with real devices.
- **The screen's design.** Modelled on how a home app on a phone is laid out, kept to ISA-101's calm rule: a glanceable grid of tiles, one per device, each showing its state in one large word or number; tapping a tile opens a sheet with that device's controls (a brightness slider, a colour wheel with white presets, the siren's tone and length, the plug's timer). Surfaces stay neutral. The bulb's tile shows the bulb's actual colour, which is its state, not decoration; red appears only for a failure, and confidence is drawn the same bar everywhere. One timeline replaces scattered "latest event" lines. The type and spacing follow the existing components; no new dependency is needed except a colour wheel drawn in SVG.
- **Reversible.** The example sits outside the engine. The trait change can be reverted with its three implementers.

## Risks and open questions

- The reviewer must decide on the trait change. It touches every task. The alternative is to keep one reference per task and register a task per kind of sensor in `anet-cli`.
- The first temperature and humidity decisions come about 2 h 17 min after start. A room's temperature may barely change in that window. MORE-3 refuses a reference with zero variance, so the screen will say so and start again, as it does for the plug.
- Battery sensors may report less often than every 16 s while idle. The readings repeat between reports, and the window then holds steps.
- Found during the 2026-11-19 run and recorded in TODO.md, outside this spec:
  - Loading the detector took about 2 minutes, with OpenVINO's threads waiting on a lock. `run.sh` starts the screen after 30 s, so until the load finished the screen said "The home agent is not answering".
  - When creating the socket was refused (`EPERM`, from the sandbox), the error blamed a socket path over about 100 bytes.

## Status log

- 2026-11-20: Draft.
- 2026-11-20: Approved by Ibrahim Rayamah with the `Task` trait change.
- 2026-11-20: Revision 2 on Ibrahim Rayamah's direction ("how would Apple design it", "we should be able to change colors of the bulb", "what are the functions of each of the sensors, we should be able to do something with it"): MORE-10 to MORE-16 and the design. The bulb's colour and brightness move from Out to In.
- 2026-11-20: Revision 2 approved by Ibrahim Rayamah.
- 2026-11-20: MORE-17 and MORE-18 added and MORE-6 withdrawn on Ibrahim Rayamah's direction ("when door opens, from the antiguard, lights should turn off, we can turn the automation on or off ... no need for spec for this"). This is the first device action Antinet's example takes without a tap at the moment it happens. It stays inside AGENTS.md section 6 only because a person arms it, it is off by default, and it acts on a home light, not a machine; a site's version would need its own spec.
- 2026-11-23: `examples/home-site` removed from this repository. The example lives on as roomnet (`github.com/iBz-04/roomnet`, folder `app/`), which installs anet, `anet-sign` and the signed models from the public release page (specs/0079, specs/0086) and needs no checkout of this repository. Owed checks of this spec move with it.
