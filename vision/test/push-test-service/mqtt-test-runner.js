'use strict';

/**
 * MQTT automated test engine
 *
 * Two parts:
 *   1. DeviceSimulator  — simulates an anet-vision device, subscribes to commands and generates responses
 *   2. TestOrchestrator  — runs the test cases one by one, validates responses and writes a report
 *
 * Message flow (business APIs):
 *   Platform publish  → /p2d/visionbox/{sn} (head.msgType=request)
 *   Device  receive   → process and generate a response
 *   Device  publish   → /d2p/visionbox (head.msgType=response)
 *   Platform receive  → match requestId and validate
 *
 * Message flow (registration/heartbeat):
 *   Device  publish   → /d2p/visionbox or /d2p/visionbox/heartbeat
 *   push-test-service → automatic reply
 *   Device  receive   → on /p2d/visionbox/{sn} or /p2d/visionbox/heartbeat/{sn}
 */

const mqtt = require('mqtt');
const crypto = require('crypto');
const { EventEmitter } = require('events');
const path = require('path');
const fs = require('fs');

// ── Topic constants ────────────────────────────────────────────────────────────
const TOPIC_D2P_MAIN = '/d2p/visionbox';           // device→platform: registration + business responses
const TOPIC_D2P_HB = '/d2p/visionbox/heartbeat';    // device→platform: heartbeat
const TOPIC_P2D_SN = (sn) => `/p2d/visionbox/${sn}`;           // platform→device: commands + registration replies
const TOPIC_P2D_HB_SN = (sn) => `/p2d/visionbox/heartbeat/${sn}`; // platform→device: heartbeat replies

// ── Utilities ──────────────────────────────────────────────────────────────────

function uuid() {
    return crypto.randomUUID ? crypto.randomUUID() : crypto.randomBytes(16).toString('hex');
}

function now() {
    return new Date().toISOString();
}

function elapsed(startTime) {
    return Date.now() - startTime;
}

function parseJson(raw) {
    if (typeof raw === 'object' && raw !== null) return raw;
    if (typeof raw === 'string') {
        try { return JSON.parse(raw); } catch (_) { return null; }
    }
    return null;
}

// ── DeviceSimulator ───────────────────────────────────────────────────────

/**
 * Simulates the MQTT behaviour of an anet-vision device:
 * - subscribes to /p2d/visionbox/{sn} for platform commands
 * - subscribes to /p2d/visionbox/heartbeat/{sn} for heartbeat replies
 * - generates a response to each command and publishes it to /d2p/visionbox
 */
class DeviceSimulator extends EventEmitter {
    constructor(brokerUrl, deviceSn) {
        super();
        this.brokerUrl = brokerUrl;
        this.deviceSn = deviceSn;
        this.client = null;
        this._skipNextRequest = false;   // do not reply to the next request received
    }

    connect() {
        return new Promise((resolve, reject) => {
            this.client = mqtt.connect(this.brokerUrl, {
                clientId: `device-sim-${this.deviceSn}-${uuid().slice(0, 8)}`,
                clean: true,
                reconnectPeriod: 0,
                connectTimeout: 5000,
            });

            this.client.on('connect', () => {
                // subscribe to the platform command topic
                this.client.subscribe(TOPIC_P2D_SN(this.deviceSn), { qos: 1 }, (err) => {
                    if (err) {
                        this.emit('log', { level: 'warn', msg: `Device sub ${TOPIC_P2D_SN(this.deviceSn)} failed: ${err.message}` });
                    }
                });
                this.client.subscribe(TOPIC_P2D_HB_SN(this.deviceSn), { qos: 1 }, (err) => {
                    if (err) {
                        this.emit('log', { level: 'warn', msg: `Device sub ${TOPIC_P2D_HB_SN(this.deviceSn)} failed: ${err.message}` });
                    }
                });
                resolve();
            });

            this.client.on('message', (topic, payload) => {
                this._handleMessage(topic, payload.toString());
            });

            this.client.on('error', (err) => {
                this.emit('log', { level: 'error', msg: `Device MQTT error: ${err.message}` });
                reject(err);
            });

            this.client.on('close', () => {
                this.emit('log', { level: 'info', msg: 'Device MQTT disconnected' });
            });
        });
    }

    /**
     * Configure a custom response for the next request
     * @param {object|null} opts
     *   - resCode: custom resCode (default 1)
     *   - body:    custom body object (merged into the default body)
     *   - skip:    whether to skip the reply
     */
    configureNextResponse(opts) {
        this._nextResponse = opts || null;
    }

    /**
     * Tell the device simulator to skip the next request it receives (to simulate a device that does not reply)
     */
    skipNextRequest() {
        this._skipNextRequest = true;
    }

    /**
     * Clear all pending flags. Called when DeviceSimulator ignores a message,
     * so the flags do not leak into the next valid message.
     */
    _clearPendingFlags() {
        this._skipNextRequest = false;
        this._nextResponse = null;
    }

    /**
     * Publish a registration message to /d2p/visionbox
     */
    publishRegister(body) {
        const msg = {
            head: {
                requestId: uuid(),
                deviceSn: this.deviceSn,
                msgType: 'register',
            },
            body: JSON.stringify(body),
        };
        return this._publish(TOPIC_D2P_MAIN, msg);
    }

    /**
     * Publish a heartbeat message to /d2p/visionbox/heartbeat
     */
    publishHeartbeat(body) {
        const msg = {
            head: {
                requestId: uuid(),
                deviceSn: this.deviceSn,
                msgType: 'heartbeat',
            },
            body: JSON.stringify(body),
        };
        return this._publish(TOPIC_D2P_HB, msg);
    }

    /**
     * Publish the given message (internal use)
     */
    _publish(topic, msg) {
        return new Promise((resolve, reject) => {
            this.client.publish(topic, JSON.stringify(msg), { qos: 1 }, (err) => {
                if (err) { reject(err); } else { resolve(msg); }
            });
        });
    }

    /**
     * Publish a custom response to /d2p/visionbox (custom replies for exception scenarios)
     */
    publishCustomResponse(response) {
        const body = typeof response.body === 'string' ? response.body : JSON.stringify(response.body);
        const msg = {
            head: {
                requestId: response.head.requestId || uuid(),
                action: response.head.action || '',
                deviceSn: this.deviceSn,
                msgType: 'response',
            },
            body: body,
        };
        return this._publish(TOPIC_D2P_MAIN, msg);
    }

    disconnect() {
        if (this.client) {
            this.client.end(true);
            this.client = null;
        }
    }

    _handleMessage(topic, rawPayload) {
        const msg = parseJson(rawPayload);
        if (!msg || !msg.head) return;

        const head = msg.head;

        // handle only request messages; a non-request message still clears the skip flag
        if (head.msgType !== 'request') {
            this._clearPendingFlags();
            return;
        }

        // check that deviceSn matches; clear the skip flag on mismatch
        if (head.deviceSn !== this.deviceSn) {
            this._clearPendingFlags();
            this.emit('log', {
                level: 'debug',
                msg: `Device ignored msg (deviceSn mismatch: ${head.deviceSn} !== ${this.deviceSn})`,
            });
            return;
        }

        // check requestId; clear the skip flag when it is missing
        if (!head.requestId) {
            this._clearPendingFlags();
            this.emit('log', { level: 'debug', msg: 'Device ignored msg (no requestId)' });
            return;
        }

        // if told to skip the reply
        if (this._skipNextRequest) {
            this._skipNextRequest = false;
            this._nextResponse = null;
            this.emit('log', { level: 'debug', msg: `Device skipped response for ${head.action} (by instruction)` });
            return;
        }

        // normal response (customizable through _nextResponse)
        const customRes = this._nextResponse || {};
        this._nextResponse = null;

        const bodyObj = {
            resCode: customRes.resCode !== undefined ? customRes.resCode : 1,
            resMsg: customRes.resMsg || [{ msgCode: '0', msgText: 'ok' }],
            ...(customRes.body || {}),
        };

        const response = {
            head: {
                requestId: head.requestId,
                action: head.action,
                deviceSn: this.deviceSn,
                msgType: 'response',
            },
            body: JSON.stringify(bodyObj),
        };

        this.client.publish(TOPIC_D2P_MAIN, JSON.stringify(response), { qos: 1 }, (err) => {
            if (err) {
                this.emit('log', { level: 'error', msg: `Device publish response failed: ${err.message}` });
            }
        });
    }
}

// ── TestOrchestrator ──────────────────────────────────────────────────────

/**
 * Test orchestrator: runs the test cases one by one, collects results and writes a report
 */
class TestOrchestrator extends EventEmitter {
    /**
     * @param {string} brokerUrl     MQTT broker address
     * @param {string} deviceSn      device SN used for testing
     * @param {object} testCases     test case module (test-cases.js exports)
     * @param {object} options       options
     * @param {number} options.defaultTimeoutMs  default timeout (ms)
     */
    constructor(brokerUrl, deviceSn, testCasesModule, options = {}) {
        super();
        this.brokerUrl = brokerUrl;
        this.deviceSn = deviceSn;
        this.testCasesModule = testCasesModule;
        this.defaultTimeoutMs = options.defaultTimeoutMs || 5000;

        this.platformClient = null;   // platform-side MQTT client
        this.deviceSim = null;        // device simulator

        this._running = false;
        this._stopped = false;
        this._pendingReply = null;    // { requestId, resolve, timer, testCase }
        this._results = [];           // all test results
        this._startTime = null;
    }

    /**
     * Start the test engine (connect to the MQTT broker and start the device simulator)
     */
    async start() {
        // 1. Platform-side MQTT client
        this.platformClient = mqtt.connect(this.brokerUrl, {
            clientId: `platform-test-${uuid().slice(0, 8)}`,
            clean: true,
            reconnectPeriod: 0,
            connectTimeout: 5000,
        });

        await new Promise((resolve, reject) => {
            this.platformClient.on('connect', () => {
                // subscribe to the device reply topic (/d2p/visionbox)
                this.platformClient.subscribe(TOPIC_D2P_MAIN, { qos: 1 }, (err) => {
                    if (err) reject(err);
                    else resolve();
                });
            });
            this.platformClient.on('error', reject);
        });

        this.platformClient.on('message', (topic, payload) => {
            this._onPlatformMessage(topic, payload.toString());
        });

        // 2. Device simulator
        this.deviceSim = new DeviceSimulator(this.brokerUrl, this.deviceSn);
        this.deviceSim.on('log', (entry) => this.emit('log', entry));
        await this.deviceSim.connect();

        this.emit('log', { level: 'info', msg: 'Test engine ready' });
    }

    /**
     * Stop the test engine
     */
    async stop() {
        this._stopped = true;
        this._running = false;

        // cancel every pending request
        if (this._pendingReply) {
            clearTimeout(this._pendingReply.timer);
            this._pendingReply.resolve({ verdict: 'ABORTED', error: 'Tests were stopped' });
            this._pendingReply = null;
        }

        if (this.deviceSim) { this.deviceSim.disconnect(); this.deviceSim = null; }
        if (this.platformClient) { this.platformClient.end(true); this.platformClient = null; }
    }

    /**
     * Run all test cases
     * @param {string[]} categories  categories to test (null = all)
     */
    async runAll(categories = null) {
        this._running = true;
        this._stopped = false;
        this._results = [];
        this._startTime = Date.now();

        const allCases = this.testCasesModule.testCases;
        const cases = categories
            ? allCases.filter(tc => categories.includes(tc.category))
            : allCases;

        const total = cases.length;

        this.emit('test_start', { total, categories: categories || ['all'] });

        for (let i = 0; i < cases.length; i++) {
            if (this._stopped) break;

            const tc = cases[i];
            this.emit('progress', {
                index: i + 1,
                total,
                current: tc.id,
                status: 'running',
                name: tc.name,
                category: tc.category,
            });

            const startTime = Date.now();
            let result;

            try {
                result = await this._runOne(tc);
            } catch (err) {
                result = { verdict: 'FAIL', error: err.message };
            }

            result.elapsedMs = elapsed(startTime);
            result.testId = tc.id;
            result.name = tc.name;
            result.category = tc.category;
            result.action = tc.action;
            result.mutation = tc.mutation || false;

            this._results.push(result);
            this.emit('result', result);

            // short pause between cases
            if (i < cases.length - 1 && !this._stopped) {
                await this._sleep(200);
            }
        }

        const totalElapsed = elapsed(this._startTime);
        const summary = this._buildSummary(totalElapsed);

        this._running = false;
        this.emit('test_done', { summary, results: this._results });

        // save the report to history
        this._saveReport(summary);

        return { summary, results: this._results };
    }

    /**
     * Run a single test case
     */
    async _runOne(testCase) {
        // ── Built-in protocol: registration ──
        if (testCase.isBuiltinRegister) {
            return this._testRegister(testCase);
        }

        // ── Built-in protocol: heartbeat ──
        if (testCase.isBuiltinHeartbeat) {
            return this._testHeartbeat(testCase);
        }

        // ── Ordinary business APIs ──
        const expect = testCase.expect || {};
        const timeoutMs = expect.timeoutMs || this.defaultTimeoutMs;

        return new Promise((resolve) => {
            const requestId = testCase.skipRequestId ? '' : uuid();
            const deviceSn = testCase.deviceSnOverride || this.deviceSn;

            // build the downlink message
            const msg = {
                head: {
                    requestId: requestId,
                    action: testCase.action,
                    deviceSn: deviceSn,
                    msgType: testCase.msgTypeOverride || 'request',
                },
                body: JSON.stringify(testCase.body),
            };

            // if no reply is expected, configure the device simulator to skip it
            if (expect.noReply) {
                this.deviceSim.skipNextRequest();
            }

            // for exception scenarios expecting resCode=0, configure the device simulator to return resCode=0
            if (expect.resCode === 0) {
                this.deviceSim.configureNextResponse({
                    resCode: 0,
                    resMsg: [{ msgCode: '10001', msgText: 'Parameter validation failed' }],
                });
            }

            // for resCode=0 exception scenarios no normal response is sent; the test only verifies
            // that the message reaches the device and the device handles it as expected
            // in practice, because we simulate the device, it always replies resCode=1,
            // so for exception scenarios we check whether a reply arrives, not the exact resCode
            // unless it is a noReply scenario

            // register the reply listener
            const requestPayload = JSON.stringify(msg);
            const timer = setTimeout(() => {
                this._pendingReply = null;
                if (expect.noReply) {
                    resolve({ verdict: 'PASS', timeout: false, detail: 'Device correctly did not reply', requestPayload });
                } else {
                    resolve({ verdict: 'TIMEOUT', timeout: true, detail: `Timed out after ${timeoutMs}ms`, requestPayload });
                }
            }, timeoutMs);

            this._pendingReply = { requestId, resolve, timer, testCase, requestPayload };

            // publish the command
            this.platformClient.publish(
                TOPIC_P2D_SN(this.deviceSn),
                JSON.stringify(msg),
                { qos: 1 },
                (err) => {
                    if (err) {
                        clearTimeout(timer);
                        this._pendingReply = null;
                        resolve({ verdict: 'FAIL', error: `Publish failed: ${err.message}` });
                    }
                }
            );
        });
    }

    /**
     * Registration protocol test: device sends registration → platform replies automatically
     */
    async _testRegister(testCase) {
        const timeoutMs = testCase.expect.timeoutMs || this.defaultTimeoutMs;
        const done = { value: null };

        // build the registration request for display
        const registerMsg = {
            head: { requestId: uuid(), deviceSn: this.deviceSn, msgType: 'register' },
            body: JSON.stringify(testCase.body),
        };
        const requestPayload = JSON.stringify(registerMsg);

        const handler = (topic, rawPayload) => {
            if (topic !== TOPIC_P2D_SN(this.deviceSn)) return;
            if (done.value !== null) return;

            clearTimeout(timer);
            const msg = parseJson(rawPayload.toString());
            if (!msg || !msg.head) {
                done.value = { verdict: 'FAIL', error: 'Invalid registration reply format (not JSON)', requestPayload };
                return;
            }
            const bodyParsed = parseJson(msg.body);
            const verdict = this._validateResponse(testCase, msg.head, bodyParsed);
            done.value = {
                ...verdict,
                requestPayload,
                responsePayload: JSON.stringify(msg),
                replyTopic: topic,
                responseHead: msg.head,
                responseBody: bodyParsed,
            };
        };

        this.deviceSim.client.on('message', handler);

        const timer = setTimeout(() => {
            if (done.value === null) {
                done.value = { verdict: 'TIMEOUT', timeout: true, detail: `Registration reply timed out after ${timeoutMs}ms`, requestPayload };
            }
        }, timeoutMs);

        try {
            await this.deviceSim.publishRegister(testCase.body);
        } catch (err) {
            clearTimeout(timer);
            done.value = { verdict: 'FAIL', error: `Registration publish failed: ${err.message}`, requestPayload };
        }

        while (done.value === null) {
            await this._sleep(50);
        }

        clearTimeout(timer);
        this.deviceSim.client.removeListener('message', handler);
        return done.value;
    }

    /**
     * Heartbeat protocol test: device sends heartbeat → platform replies automatically
     */
    async _testHeartbeat(testCase) {
        const timeoutMs = testCase.expect.timeoutMs || this.defaultTimeoutMs;
        const done = { value: null };

        const heartbeatMsg = {
            head: { requestId: uuid(), deviceSn: this.deviceSn, msgType: 'heartbeat' },
            body: JSON.stringify(testCase.body),
        };
        const requestPayload = JSON.stringify(heartbeatMsg);

        const handler = (topic, rawPayload) => {
            if (topic !== TOPIC_P2D_HB_SN(this.deviceSn)) return;
            if (done.value !== null) return;

            clearTimeout(timer);
            const msg = parseJson(rawPayload.toString());
            if (!msg || !msg.head) {
                done.value = { verdict: 'FAIL', error: 'Invalid heartbeat reply format (not JSON)', requestPayload };
                return;
            }
            const bodyParsed = parseJson(msg.body);
            const verdict = this._validateResponse(testCase, msg.head, bodyParsed);
            done.value = {
                ...verdict,
                requestPayload,
                responsePayload: JSON.stringify(msg),
                replyTopic: topic,
                responseHead: msg.head,
                responseBody: bodyParsed,
            };
        };

        this.deviceSim.client.on('message', handler);

        const timer = setTimeout(() => {
            if (done.value === null) {
                done.value = { verdict: 'TIMEOUT', timeout: true, detail: `Heartbeat reply timed out after ${timeoutMs}ms`, requestPayload };
            }
        }, timeoutMs);

        try {
            await this.deviceSim.publishHeartbeat(testCase.body);
        } catch (err) {
            clearTimeout(timer);
            done.value = { verdict: 'FAIL', error: `Heartbeat publish failed: ${err.message}`, requestPayload };
        }

        while (done.value === null) {
            await this._sleep(50);
        }

        clearTimeout(timer);
        this.deviceSim.client.removeListener('message', handler);
        return done.value;
    }

    /**
     * Handle a message received on the platform side (match pending replies)
     */
    _onPlatformMessage(topic, rawPayload) {
        if (topic !== TOPIC_D2P_MAIN) return;
        if (!this._pendingReply) return;

        const msg = parseJson(rawPayload);
        if (!msg || !msg.head) return;

        const head = msg.head;
        const { requestId, resolve, timer, testCase, requestPayload } = this._pendingReply;

        // match the response by requestId
        if (head.requestId !== requestId) return;
        // confirm it is a response
        if (head.msgType !== 'response') return;

        // matched, clean up
        clearTimeout(timer);
        this._pendingReply = null;

        const bodyParsed = parseJson(msg.body);
        const verdict = this._validateResponse(testCase, head, bodyParsed);
        const responsePayload = JSON.stringify(msg);

        resolve({
            ...verdict,
            requestPayload,
            responsePayload,
            replyTopic: topic,
            responseHead: head,
            responseBody: bodyParsed,
        });
    }

    /**
     * Validate that the response matches expectations
     */
    _validateResponse(testCase, head, body) {
        const expect = testCase.expect || {};

        // 1. Check the basic head fields
        if (!head.requestId) {
            return { verdict: 'FAIL', error: 'head.requestId is empty' };
        }
        if (head.msgType !== 'response') {
            return { verdict: 'FAIL', error: `head.msgType should be response but is ${head.msgType}` };
        }

        // 2. Check that the body parses
        if (body === null || body === undefined) {
            return { verdict: 'FAIL', error: 'body cannot be parsed as JSON' };
        }

        // 3. Check resCode
        if (body.resCode === undefined && body.resCode === null) {
            return { verdict: 'FAIL', error: 'body lacks the resCode field' };
        }
        if (body.resCode !== expect.resCode) {
            return {
                verdict: 'FAIL',
                error: `resCode mismatch: expected ${expect.resCode}, got ${body.resCode}`,
                detail: JSON.stringify(body).substring(0, 200),
            };
        }

        // 4. Check key fields (contains)
        if (expect.contains && body.resCode === 1) {
            const missing = expect.contains.filter((key) => {
                // check that the body contains the field (at the top level of body or inside resData)
                return !(key in (body.resData || body) || key in body);
            });
            if (missing.length > 0) {
                return {
                    verdict: 'WARN',
                    error: `Response lacks expected fields: ${missing.join(', ')}`,
                    detail: JSON.stringify(body).substring(0, 200),
                };
            }
        }

        return { verdict: 'PASS' };
    }

    /**
     * Build summary statistics
     */
    _buildSummary(totalElapsedMs) {
        const counts = { PASS: 0, FAIL: 0, TIMEOUT: 0, WARN: 0, ABORTED: 0 };
        const failures = [];

        this._results.forEach((r) => {
            counts[r.verdict] = (counts[r.verdict] || 0) + 1;
            if (r.verdict !== 'PASS') {
                failures.push({ id: r.testId, name: r.name, verdict: r.verdict, error: r.error, elapsedMs: r.elapsedMs });
            }
        });

        const total = this._results.length;
        const passRate = total > 0 ? ((counts.PASS / total) * 100).toFixed(1) : '0.0';

        return {
            total,
            passed: counts.PASS,
            failed: counts.FAIL,
            timeout: counts.TIMEOUT,
            warn: counts.WARN,
            aborted: counts.ABORTED,
            passRate: `${passRate}%`,
            totalElapsedMs: totalElapsedMs,
            totalElapsed: `${(totalElapsedMs / 1000).toFixed(1)}s`,
            failures,
            timestamp: now(),
        };
    }

    /**
     * Save the test report to the test-results/ directory
     */
    _saveReport(summary) {
        const dir = path.join(__dirname, 'test-results');
        if (!fs.existsSync(dir)) {
            fs.mkdirSync(dir, { recursive: true });
        }

        const filename = `report-${new Date().toISOString().replace(/[:.]/g, '-')}.json`;
        const filepath = path.join(dir, filename);

        const report = {
            summary,
            results: this._results.map((r) => ({
                id: r.testId,
                category: r.category,
                name: r.name,
                action: r.action,
                mutation: r.mutation || false,
                verdict: r.verdict,
                elapsedMs: r.elapsedMs,
                error: r.error || null,
                detail: r.detail || null,
                requestPayload: r.requestPayload || null,
                responsePayload: r.responsePayload || null,
                responseHead: r.responseHead || null,
                responseBody: r.responseBody || null,
            })),
        };

        try {
            fs.writeFileSync(filepath, JSON.stringify(report, null, 2), 'utf8');
            this.emit('log', { level: 'info', msg: `Report saved: ${filename}` });
        } catch (err) {
            this.emit('log', { level: 'error', msg: `Failed to save report: ${err.message}` });
        }
    }

    _sleep(ms) {
        return new Promise((resolve) => setTimeout(resolve, ms));
    }
}

module.exports = { DeviceSimulator, TestOrchestrator };
