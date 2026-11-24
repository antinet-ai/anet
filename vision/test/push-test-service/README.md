# AI Box Push Test Service

This small service is for integration testing of the platform's outbound push features:

- HTTP: receives event pushes, prints the key fields, and returns the JSON the platform expects.
- MQTT: runs a built-in local MQTT broker, receives device registration, heartbeat and business messages, and replies automatically per the protocol.
- Image analysis: logs in to an AnetVision device, picks an image analysis algorithm, uploads an image and shows the detection boxes, confidence and raw response.

The image analysis proxy uses the built-in Node.js `fetch`, `FormData` and `Blob`; use Node.js 18 or later.

## Starting

```bash
cd test/push-test-service
npm install
npm start
```

Default listeners:

- HTTP: `http://127.0.0.1:18080/events`
- MQTT: `127.0.0.1:1883`

Open `http://127.0.0.1:18080` in a browser to use the four test pages at the top:

- **HTTP Alarm View**: view events pushed by the device.
- **Image Analysis Test**: connect to an AnetVision device and run synchronous image inference.
- **MQTT Interface Test**: connect to the broker and send MQTT commands.
- **MQTT Automated Tests**: run the MQTT protocol cases.

## Image analysis test

1. Open **Image Analysis Test**.
2. Enter the AnetVision device address, account and password, then click **Connect and load algorithms**.
3. Pick an algorithm whose data source type is image analysis, and pick a JPEG, PNG or BMP image.
4. Click **Start analysis**. The test service calls login, `PTaskCreate`, the chunked image upload and `PTaskDetectPic` in turn.
5. The page shows the target count, face count, detection boxes, confidence, the device's annotated image and the raw response.
6. When the test is done, click **Release task** to call `PTaskCancle` and free the model resources.

The test service reaches the device as a same-origin proxy, so the device does not need to allow CORS for the browser. The account and password are used only for that login request and are never written to browser storage, server state or test reports; `mtk` is kept only in the current page's memory. Use it only on a trusted test network; across an untrusted network, configure HTTPS for the test service and the device.

Environment variables adjust the ports:

```bash
HTTP_PORT=18080 MQTT_PORT=1883 npm start
```

Windows PowerShell:

```powershell
$env:HTTP_PORT="18080"; $env:MQTT_PORT="1883"; npm start
```

## Suggested platform configuration

Set the HTTP push address to:

```text
http://TEST_HOST_IP:18080/events
```

Set the MQTT address to:

```text
TEST_HOST_IP:1883
```

The test service watches these MQTT topics:

- `/d2p/visionbox`
- `/d2p/visionbox/heartbeat`
- `/p2d/visionbox/{sn}`
- `/p2d/visionbox/heartbeat/{sn}`

## Common checks

Send one HTTP event by hand:

```bash
curl -X POST http://127.0.0.1:18080/events \
  -H "Content-Type: application/json" \
  -d "{\"messageId\":\"msg-1\",\"recordId\":\"rec-1\",\"devId\":\"box-1\",\"algorithmCode\":\"face\",\"property\":{\"face\":{\"confidence\":0.98}}}"
```

With detection targets (`targets`, used by detection alarms such as intrusion and line crossing, commit `3fcabdc8`):

```bash
curl -X POST http://127.0.0.1:18080/events \
  -H "Content-Type: application/json" \
  -d "{\"messageId\":\"msg-2\",\"recordId\":\"rec-2\",\"devId\":\"box-1\",\"algorithmName\":\"Intrusion Detection\",\"category\":\"alarm\",\"targets\":[{\"label\":\"person\",\"confidence\":0.93,\"trackId\":\"T12\",\"box\":{\"x\":120,\"y\":80,\"width\":240,\"height\":360}}],\"property\":{}}"
```

Each alarm card on the page shows:

- the `🎯 N` badge next to the algorithm name in the header = the number of detection targets in this event;
- the "Detection targets" row: one badge per target with class, confidence and track ID; hover to see the pixel box `(x, y, w, h)`.

For statistics events without individual targets (such as people counting) the device sends no `targets`, and the card does not show that section.

When the service is working it returns:

```json
{"resCode":1,"resMsg":[]}
```
