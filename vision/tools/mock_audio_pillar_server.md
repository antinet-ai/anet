# Network Speaker Mock Service

This tool mocks the network speaker HTTP protocol that AnetVision currently integrates with, so the software path can be verified without a real speaker:

- the platform's online check of the speaker;
- audio file playback commands and the reachability of the audio URL;
- text-to-speech commands with volume, speed, voice and loop parameters;
- whether a linkage strategy, once triggered, really sends a command to the speaker;
- the platform's error handling when the speaker returns a failure.

It verifies up to the point where "the speaker received and accepted the correct command". It does not mock the amplifier, and it cannot replace acceptance of sound output, volume and audio quality on a real device.

## Starting

The mock service must run on a test machine that the platform device can reach. The platform currently accepts only an IPv4 address and sends requests to port 80 by default, so the listening port must be 80:

```bash
cd /path/to/anet-vision
python3 tools/mock_audio_pillar_server.py \
  --host 0.0.0.0 \
  --port 80 \
  --verify-audio-url \
  --log-file /tmp/mock-audio-pillar.jsonl
```

If an ordinary Linux user has no permission to listen on port 80, the test machine administrator should grant permission for that port or use an existing port forward; the tool itself needs no third-party Python packages. Never expose this unauthenticated service to the public internet.

First verify reachability from the platform device's network, replacing `TEST_HOST_IP` below with the IPv4 address of the machine running the mock:

```bash
curl -sS http://TEST_HOST_IP/v1/check_alive
curl -sS http://TEST_HOST_IP/__mock__/status
```

The first should return `{"code": 200, ...}`, and `aliveChecks` in the second should be greater than 0.

## Platform end-to-end acceptance

1. In "Peripheral Management → Network Speaker", add a device: set the IP to the IPv4 address of the test machine running the mock, and pick the network interface that reaches that machine.
2. Refresh the speaker list and confirm the device is online. Open `http://TEST_HOST_IP/__mock__/status` and confirm `aliveChecks` has increased.
3. Open the speaker test and test text playback first. Confirm the platform reports success, `speechCommands` in the status has increased, `lastSpeech.kind` is `text`, and the parameters match the values entered on the page.
4. Test audio file playback. When started with `--verify-audio-url`, the mock fetches one byte from the URL the platform sends, as a real speaker would, and returns a failure if the URL is unreachable. Confirm `lastSpeech.kind` is `audio_url` and `lastSpeech.audioFetch.ok` is `true`.
5. In a linkage strategy, select this mock speaker, configure the algorithm alarm data and the network speaker linkage, save, and trigger one matching algorithm alarm. Confirm `speechCommands` has increased again and `lastSpeech.payload` is the content configured in the linkage.

List all playback commands:

```bash
curl -sS http://TEST_HOST_IP/__mock__/events
```

Clear this round's records and test again:

```bash
curl -sS -X DELETE http://TEST_HOST_IP/__mock__/events
```

Make the next playback command simulate an internal device failure (HTTP succeeds but the device business code reports failure):

```bash
curl -sS -X POST http://TEST_HOST_IP/__mock__/fail-next
```

## Automated contract tests

From the repository root, run:

```bash
python3 test/test_mock_audio_pillar_server.py -v
```

The tests use a random local port, need no administrator rights, and never contact a real device.
