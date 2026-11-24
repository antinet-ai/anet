'use strict';

/**
 * MQTT automated test case definitions
 *
 * Each case contains:
 *   - id:       unique identifier
 *   - category: category (builtin / core-task / system / camera / task / algorithm / exception)
 *   - action:   MQTT head.action value
 *   - name:     display name
 *   - body:     business body object (serialized to a JSON string as the MQTT body field)
 *   - mutation: whether the operation modifies state (true = changes device configuration/data, false/undefined = read-only query)
 *   - expect:   expected result
 *       .resCode:    expected body.resCode (1 = success, 0 = failure)
 *       .timeoutMs:  timeout in milliseconds (default 5000)
 *       .contains:   key fields the response body must contain (optional)
 *       .noReply:    true means the device should not reply (for exception scenarios)
 */

const TEST_DEVICE_SN = 'test-device-auto-001';

// ── All case definitions ──────────────────────────────────────────────────────────

const testCases = [
    // ════════════════════════════════════════════════════════════════════
    // Built-in protocol (2)
    // ════════════════════════════════════════════════════════════════════
    {
        id: 'builtin-01',
        category: 'builtin',
        action: '/d2p/visionbox',
        name: 'Device registration (Register)',
        body: {
            devId: TEST_DEVICE_SN,
            supplier: 'VISION',
            visionHostVersion: 'V1.5.0.0',
            engineType: 'sophon',
            deviceModel: 'BM1688',
            devType: 2,
        },
        isBuiltinRegister: true,  // marks the registration protocol, which uses special validation
        expect: {
            resCode: 1,
            timeoutMs: 5000,
        },
    },
    {
        id: 'builtin-02',
        category: 'builtin',
        action: '/d2p/visionbox/heartbeat',
        name: 'Device heartbeat (Heartbeat)',
        body: {
            devId: TEST_DEVICE_SN,
            hostStatus: 0,
            customScore: 0.95,
            cpuUsage: 0.35,
            memTotal: 8192000,
            memAvailable: 4096000,
            gpuUsage: 0.20,
            gpuMemTotal: 4096000,
            gpuMemAvailable: 2048000,
            diskTotal: 64000000,
            diskAvailable: 32000000,
        },
        isBuiltinHeartbeat: true,  // marks the heartbeat protocol
        expect: {
            resCode: 1,
            timeoutMs: 5000,
        },
    },

    // ════════════════════════════════════════════════════════════════════
    // Core tasks (3)
    // ════════════════════════════════════════════════════════════════════
    {
        id: 'core-01',
        category: 'core-task',
        action: '/v1/vision/visionhost/TaskCreate',
        mutation: true,
        name: 'Create core video task',
        body: {
            taskId: 'task-RT0000000002-ALG0000000001',
            videoChannelId: 'RT0000000002',
            videoChannelName: 'Test live channel',
            streamUrl: 'rtsp://<username>:<password>@<camera-ip>:554/h264/ch1/main/av_stream',
            algorithmCode: 'helmet_detect',
            algorithmUpdateTime: '1716172800000',
            algorithmId: 'ALG0000000001',
            algorithmName: 'Safety Helmet Detection',
            taskConfig: { params: [], areas: [], shieldedAreas: [], facesetConfig: [] },
        },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'core-02',
        category: 'core-task',
        action: '/v1/vision/visionhost/TaskCancle',
        mutation: true,
        name: 'Cancel core video task',
        body: { taskId: 'task-RT0000000002-ALG0000000001' },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'core-03',
        category: 'core-task',
        action: '/v1/vision/visionhost/Info',
        name: 'Query core info',
        body: { devId: TEST_DEVICE_SN },
        expect: { resCode: 1, timeoutMs: 5000 },
    },

    // ════════════════════════════════════════════════════════════════════
    // System management (8)
    // ════════════════════════════════════════════════════════════════════
    {
        id: 'system-01',
        category: 'system',
        action: '/gtw/vision/System/QueryDeviceInfo',
        name: 'Query device info',
        body: {},
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'system-02',
        category: 'system',
        action: '/gtw/vision/System/QueryHardwareResource',
        name: 'Query hardware resources',
        body: {},
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'system-03',
        category: 'system',
        action: '/gtw/vision/System/QueryMqttAdapterParam',
        name: 'Query MQTT parameters',
        body: {},
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'system-04',
        category: 'system',
        action: '/gtw/vision/System/SetMqttAdapterParam',
        mutation: true,
        name: 'Set MQTT parameters',
        body: {
            switch: true,
            url: '192.168.0.10',
            port: 1883,
            authMode: 0,
            clientId: TEST_DEVICE_SN,
            userName: 'visionbox::' + TEST_DEVICE_SN,
            passwd: '******',
        },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'system-05',
        category: 'system',
        action: '/gtw/vision/System/QueryRunModeParam',
        name: 'Query run mode',
        body: {},
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'system-06',
        category: 'system',
        action: '/gtw/vision/System/ModifyRunModeParam',
        mutation: true,
        name: 'Modify run mode',
        body: { runMode: 1 },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'system-07',
        category: 'system',
        action: '/gtw/vision/System/QueryIotNetworkParam',
        name: 'Query IoT network parameters',
        body: {},
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'system-08',
        category: 'system',
        action: '/gtw/vision/System/ModifyIotNetworkParam',
        mutation: true,
        name: 'Modify IoT network parameters',
        body: {
            mqttIp: '192.168.0.10',
            mqttPort: 1883,
            httpUrl: 'http://192.168.0.10:18080',
            status: true,
        },
        expect: { resCode: 1, timeoutMs: 5000 },
    },

    // ════════════════════════════════════════════════════════════════════
    // Camera (7)
    // ════════════════════════════════════════════════════════════════════
    {
        id: 'camera-01',
        category: 'camera',
        action: '/gtw/vision/Camera/Add',
        mutation: true,
        name: 'Add channel (live stream)',
        body: {
            channelType: 0,
            channelName: 'Test live channel',
            url: 'rtsp://<username>:<password>@<camera-ip>:554/h264/ch1/main/av_stream',
            channelCode: '',
            channelPic: '',
        },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'camera-02',
        category: 'camera',
        action: '/gtw/vision/Camera/Delete',
        mutation: true,
        name: 'Delete channel',
        body: { videoChannelId: 'RT0000000002' },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'camera-03',
        category: 'camera',
        action: '/gtw/vision/Camera/Update',
        mutation: true,
        name: 'Update channel',
        body: {
            videoChannelId: 'RT0000000002',
            channelType: 0,
            channelName: 'Test live channel - modified',
            url: 'rtsp://<username>:<password>@<camera-ip>:554/h264/ch1/main/av_stream',
            channelCode: 'CAM-001',
        },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'camera-04',
        category: 'camera',
        action: '/gtw/vision/Camera/Page',
        name: 'Query channels (paged)',
        body: { pageNum: 1, pageSize: 10, channelName: '', channelStatus: 1 },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'camera-05',
        category: 'camera',
        action: '/gtw/vision/Camera/BatchDelete',
        mutation: true,
        name: 'Delete channels in batch',
        body: { videoChannelIds: ['RT0000000002', 'RT0000000003'] },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'camera-06',
        category: 'camera',
        action: '/gtw/vision/Camera/GetPicture',
        mutation: true,
        name: 'Capture channel snapshot',
        body: { videoChannelId: 'RT0000000002' },
        expect: { resCode: 1, timeoutMs: 10000 },  // snapshots can be slow
    },
    {
        id: 'camera-07',
        category: 'camera',
        action: '/gtw/vision/Camera/AddVideo',
        mutation: true,
        name: 'Add local video channel',
        body: {
            contentLength: '10485760',
            fileName: 'sample.mp4',
            filePath: '/data/video/sample.mp4',
            channelName: 'Offline video',
        },
        expect: { resCode: 1, timeoutMs: 5000 },
    },

    // ════════════════════════════════════════════════════════════════════
    // Task configuration (7)
    // ════════════════════════════════════════════════════════════════════
    {
        id: 'task-01',
        category: 'task',
        action: '/gtw/vision/Task/SaveOrUpdate',
        mutation: true,
        name: 'Save task configuration and enable',
        body: {
            channelId: 'RT0000000002',
            algorithmId: 'ALG0000000001',
            scheduleId: '',
            taskConfig: {
                params: [{ key: 'alarmInterval', value: '60' }],
                areas: [],
                shieldedAreas: [],
                facesetConfig: [],
            },
        },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'task-02',
        category: 'task',
        action: '/gtw/vision/Task/ModifyParam',
        mutation: true,
        name: 'Modify task parameters',
        body: {
            channelId: 'RT0000000002',
            algorithmId: 'ALG0000000001',
            taskConfig: {
                params: [{ key: 'alarmInterval', value: '30' }],
                areas: [],
                shieldedAreas: [],
                facesetConfig: [],
            },
        },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'task-03',
        category: 'task',
        action: '/gtw/vision/Task/QueryParam',
        name: 'Query task parameters',
        body: { channelId: 'RT0000000002', algorithmId: 'ALG0000000001' },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'task-04',
        category: 'task',
        action: '/gtw/vision/Task/SwitchTask',
        mutation: true,
        name: 'Start or stop task',
        body: { channelId: 'RT0000000002', algorithmId: 'ALG0000000001', switch: 1 },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'task-05',
        category: 'task',
        action: '/gtw/vision/Task/Delete',
        mutation: true,
        name: 'Delete task configuration',
        body: { channelId: 'RT0000000002', algorithmId: 'ALG0000000001' },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'task-06',
        category: 'task',
        action: '/gtw/vision/Task/SelectAllAlgorithmInfo',
        name: 'Query algorithms available to a channel',
        body: { channelId: 'RT0000000002' },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'task-07',
        category: 'task',
        action: '/gtw/vision/Task/SelectConfigByAlgorithmId',
        name: 'Query configuration of an algorithm',
        body: { channelId: 'RT0000000002', algorithmId: 'ALG0000000001' },
        expect: { resCode: 1, timeoutMs: 5000 },
    },

    // ════════════════════════════════════════════════════════════════════
    // Algorithm (8)
    // ════════════════════════════════════════════════════════════════════
    {
        id: 'algo-01',
        category: 'algorithm',
        action: '/gtw/vision/Algorithm/Page',
        name: 'Query algorithms (paged)',
        body: { pageNum: 1, pageSize: 10, algorithmName: '', algorithmId: '' },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'algo-02',
        category: 'algorithm',
        action: '/gtw/vision/Algorithm/Add',
        mutation: true,
        name: 'Add algorithm configuration',
        body: {
            algorithmCode: 'helmet_detect',
            algorithmName: 'Safety Helmet Detection',
            algorithmCategory: 1,
            algorithmUsage: 0,
            checkType: 0,
            remark: 'Construction site safety detection',
            eventType: 'helmet_alarm',
            filePath: '/data/algorithm/helmet.zip',
        },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'algo-03',
        category: 'algorithm',
        action: '/gtw/vision/Algorithm/Update',
        mutation: true,
        name: 'Edit algorithm configuration',
        body: {
            algorithmId: 'ALG0000000001',
            algorithmName: 'Safety Helmet Detection - new version',
            algorithmCategory: 1,
            remark: 'Updated parameters',
        },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'algo-04',
        category: 'algorithm',
        action: '/gtw/vision/Algorithm/Delete',
        mutation: true,
        name: 'Delete algorithm configuration',
        body: { algorithmId: 'ALG0000000001' },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'algo-05',
        category: 'algorithm',
        action: '/gtw/vision/algorithm/layout/save',
        mutation: true,
        name: 'Save algorithm layout',
        body: {
            confVersionId: 'CONF0000000001',
            configVersionName: 'Helmet layout v1',
            algorithmId: 'ALG0000000001',
            algorithmCategory: '1',
            algorithmUsage: '0',
            remark: 'Layout test',
            atomicList: '[]',
            algorithmProcessdata: '{}',
            algorithmMetadata: '{}',
            filePath: '/data/algorithm/layout/helmet.json',
        },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'algo-06',
        category: 'algorithm',
        action: '/gtw/vision/algorithm/layout/list',
        name: 'Query layout algorithm list',
        body: { supplier: 'VISION', algorithmUsage: -1, filePath: '' },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'algo-07',
        category: 'algorithm',
        action: '/gtw/vision/algorithm/layout/detail',
        name: 'Query layout algorithm details',
        body: { id: 'ALG0000000001', filePath: '/data/algorithm/layout/helmet.json' },
        expect: { resCode: 1, timeoutMs: 5000 },
    },
    {
        id: 'algo-08',
        category: 'algorithm',
        action: '/gtw/vision/atomic/action/list',
        name: 'Query atomic action list',
        body: { actionUsage: 0, filePath: '' },
        expect: { resCode: 1, timeoutMs: 5000 },
    },

    // ════════════════════════════════════════════════════════════════════
    // Exception scenarios (9)
    // ════════════════════════════════════════════════════════════════════
    {
        id: 'err-01',
        category: 'exception',
        action: '/gtw/vision/Camera/Add',
        mutation: true,
        name: '[Exception] Required field missing - add channel without channelName',
        body: {
            channelType: 0,
            url: 'rtsp://<username>:<password>@<camera-ip>:554/h264/ch1/main/av_stream',
        },
        expect: { resCode: 0, timeoutMs: 5000 },
    },
    {
        id: 'err-02',
        category: 'exception',
        action: '/gtw/vision/Camera/Page',
        name: '[Exception] Invalid paging parameter - pageNum=0',
        body: { pageNum: 0, pageSize: 10 },
        expect: { resCode: 0, timeoutMs: 5000 },
    },
    {
        id: 'err-03',
        category: 'exception',
        action: '/gtw/vision/Camera/Delete',
        mutation: true,
        name: '[Exception] Delete a resource that does not exist',
        body: { videoChannelId: 'NONEXISTENT_999' },
        expect: { resCode: 0, timeoutMs: 5000 },
    },
    {
        id: 'err-04',
        category: 'exception',
        action: '/gtw/vision/Camera/Add',
        mutation: true,
        name: '[Exception] Empty body object',
        body: {},
        expect: { resCode: 0, timeoutMs: 5000 },
    },
    {
        id: 'err-05',
        category: 'exception',
        action: '/gtw/vision/Fake/NonExistent',
        name: '[Exception] Action that does not exist',
        body: { dummy: 1 },
        expect: { resCode: 0, timeoutMs: 5000 },
    },
    {
        id: 'err-06',
        category: 'exception',
        action: '/gtw/vision/Camera/Page',
        name: '[Exception] head.msgType is not request',
        body: { pageNum: 1, pageSize: 10 },
        msgTypeOverride: 'unknown',
        expect: { noReply: true, timeoutMs: 5000 },
    },
    {
        id: 'err-07',
        category: 'exception',
        action: '/gtw/vision/Camera/Page',
        name: '[Exception] deviceSn mismatch',
        body: { pageNum: 1, pageSize: 10 },
        deviceSnOverride: 'wrong-sn-999',
        expect: { noReply: true, timeoutMs: 5000 },
    },
    {
        id: 'err-08',
        category: 'exception',
        action: '/gtw/vision/Camera/Page',
        name: '[Exception] head lacks requestId',
        body: { pageNum: 1, pageSize: 10 },
        skipRequestId: true,
        expect: { noReply: true, timeoutMs: 5000 },
    },
    {
        id: 'err-09',
        category: 'exception',
        action: '/gtw/vision/Camera/Update',
        mutation: true,
        name: '[Exception] Update a channel that does not exist',
        body: {
            videoChannelId: 'NONEXISTENT_999',
            channelType: 0,
            channelName: 'Nonexistent channel',
        },
        expect: { resCode: 0, timeoutMs: 5000 },
    },
];

// ── Helpers ──────────────────────────────────────────────────────────────

/**
 * Get the total number of cases
 */
function getTotalCount() {
    return testCases.length;
}

/**
 * Get cases by category
 * @param {string|string[]} categories - category name or array of category names
 * @returns {Array}
 */
function getByCategory(categories) {
    const cats = Array.isArray(categories) ? categories : [categories];
    return testCases.filter(tc => cats.includes(tc.category));
}

/**
 * Get the category list of all cases
 * @returns {Array<{key: string, label: string, count: number}>}
 */
function getCategories() {
    const catMap = {
        builtin:   { key: 'builtin',   label: 'Built-in protocol', icon: '🔗' },
        'core-task': { key: 'core-task', label: 'Core tasks', icon: '📡' },
        system:    { key: 'system',    label: 'System management', icon: '⚙️' },
        camera:    { key: 'camera',    label: 'Camera', icon: '📷' },
        task:      { key: 'task',      label: 'Task configuration', icon: '📋' },
        algorithm: { key: 'algorithm', label: 'Algorithm management', icon: '🧠' },
        exception: { key: 'exception', label: 'Exception scenarios', icon: '⚠️' },
    };
    const counts = {};
    const mutationCounts = {};
    testCases.forEach(tc => {
        counts[tc.category] = (counts[tc.category] || 0) + 1;
        if (tc.mutation) {
            mutationCounts[tc.category] = (mutationCounts[tc.category] || 0) + 1;
        }
    });
    return Object.entries(catMap).map(([key, info]) => ({
        ...info,
        count: counts[key] || 0,
        mutationCount: mutationCounts[key] || 0,
    }));
}

module.exports = {
    TEST_DEVICE_SN,
    testCases,
    getTotalCount,
    getByCategory,
    getCategories,
};
