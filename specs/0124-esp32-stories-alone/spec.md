# 0124 Microcontroller tier: the ESP32 board writes stories on its own

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Ibrahim Rayamah's request of 2026-12-02 ("i want it to generate on its own"); extends specs/0123 |
| Affects | `micro/targets/esp32s3/chat/link/` (a story written with no host), `micro/targets/esp32s3/chat/firmware/board/` (the serve loop tells the firmware what it read), `micro/targets/esp32s3/chat/firmware/chat_firmware.c` (the new serve-loop call), `micro/targets/esp32/chat/firmware/` (the stories written alone), `micro/targets/esp32s3/chat/tests/` and `CMakeLists.txt` (tests with the story model), `docs/micro-esp32s3.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-12-02 ("yes do that and finish it, i want it to generate on its own") |
| Model change | No |

## Problem and outcome

With specs/0123 the board shows a story only when the host sends an opening; when the story ends, the screen holds its last lines until the next message. A board on its own, powered from any USB supply, shows nothing new.

Outcome: once powered, the board writes story after story on its own screen, live as each token comes, with no host. A host that talks to it still gets every answer.

## Intent

Let the ESP32 story board write stories by itself whenever no host is talking to it.

## Context

- **Read from source**, `chat_link_chat.cc`: a story runs through `anet_dialogue_turn` with a text callback and a step callback; in completion mode each message starts a new story (specs/0122 E32-7), so stories written alone and the host's never share a context.
- **Read from source**, `chat_board.c`: `platform.stop_requested` reads and drops every byte the host has sent, so it cannot be used to notice a host without losing its request.
- **Measured**, specs/0122 and 0123: a story of about 250 tokens takes about 22 s at 11.6 tokens/s; greedy decoding gives the same story for the same opening, on the board and the host.
- **Read from source**, `tests/story-openings.txt`: the 10 openings whose board stories already match the host's.

## Scope

In scope: stories written alone on the original ESP32 chat firmware when a story model is served; the host interrupting them.

Out of scope: the ESP32-S3 (its chat model is a chat model, not a story model); sampling for varied stories (the stories stay greedy, so they stay reproducible); keeping reply records on the board.

## Requirements

| ID | Requirement |
|---|---|
| ALN-1 | WHEN the board's screen is built in AND the served model is in completion mode AND the host has sent nothing for 8 s since the last request or story, the ESP32 chat firmware SHALL write a story from the next of the 10 openings in `story-openings.txt`, in turn, showing it on the screen as it is written. |
| ALN-2 | A story written alone SHALL send nothing to the host and SHALL be token for token the story the host gets for the same opening, with an equal history FNV. |
| ALN-3 | WHEN the host sends a byte during a story written alone, the story SHALL stop after the step in progress, the byte SHALL be kept, and the host's request SHALL be answered as without this mode. |
| ALN-4 | IF no model is served, or the served model chats rather than completes, THEN nothing SHALL be written alone, and the service SHALL say which. |
| ALN-5 | IF a story written alone fails in the model, THEN the firmware SHALL write no more stories alone until it restarts, the screen SHALL say so in the abnormal colour, and the host SHALL still be served. |
| ALN-6 | Each step of a story written alone SHALL be bounded by the task watchdog, as a host's reply is. |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| ALN-2, ALN-3, ALN-4 | `anet_chat_tests` with the story model: the stories written alone for the 10 openings equal the host's, text and FNV, with nothing sent; an interruption stops a story after one step; a chat model and no model are refused. | 2026-12-02, macOS arm64: `anet_chat_story_tests` passes (10 openings, text and FNV equal, nothing sent; interrupted story ends with a stop request after at most 1 token; empty opening, chat model and no model refused); `anet_chat_tests` and `anet_chat_kernel_tests` pass. |
| ALN-1, ALN-6 | The board with no host: `info` 15 s after a restart, before the host sent anything. | 2026-12-02: `info` reports 206 of 336 context tokens in use with no message ever sent, so a story was being written alone; the ESP32 image with the screen builds with 1,756 symbols, none from a radio. The owner watched the stories follow one another on the screen ("Yes, it writes alone"). |
| ALN-3 | `anet-micro-link --port … info` and `chat` while a story is being written alone. | 2026-12-02: `info` answered in 0.11 s mid-story; "Tom and his mom baked a cake" then gave 256 tokens at 11.547 tokens/s with history FNV d72c96f8, the host build's (specs/0122). |
| ALN-5 | Code read: a failed or refused story sets `stories_stopped` and shows "stories stopped" in the abnormal colour; the host is still served. | 2026-12-02. |

## Design

`anet_chat_link_write_alone(link, text, size, interrupted, context, &story)` runs one completion through the same turn code as a host's CHAT request, but its text callback only tells the observer (the screen) and its step callback asks `interrupted` instead of `stop_requested`. The firmware's `interrupted` looks at how many bytes the UART holds without reading them, so a host's request stays whole for the serve loop.

`anet_chat_board_serve`'s `after_read` callback now gets the number of bytes read. The ESP32 firmware's callback redraws the screen when due, notes the time of the host's last bytes, and once 8 s pass with nothing from the host or a story, writes the next story. The serve loop's wait is the shorter of the screen's next redraw and the time left until the next story.

Alternatives considered: a second task writing the stories (two tasks would share the runtime's state and the screen, and need locking); finishing a story before answering the host (a host's upload or info would wait up to 22 s).

Trade-offs: the stories repeat every 10 openings, since decoding is greedy. Reversible: the mode is one function in the link and one callback in the firmware.

## Risks and open questions

- The stories repeat after ten; varied stories would need sampling with a seed, a later spec.
- A story written alone leaves no record anywhere: the board keeps no log and no host is there.
- Once after flashing (2026-12-02) the board booted reading blank flash (`invalid header: 0xffffffff`, boot strap 0x33 instead of 0x13) until a reset through esptool; a strapping pin shared with the screen or its touch lines is the likely cause, not yet found (TODO.md).

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-02 | Approved | Ibrahim Rayamah | "yes do that and finish it" |
| 2026-12-02 | Implemented | Claude, for Ibrahim Rayamah | Evidence above, with the owner's view of the screen |
