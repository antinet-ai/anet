const socket = io();

// State
let devices = [];
let alerts = [];
let selectedDeviceSn = '';

// MQTT command examples and field help. The textarea only sends `body`; help text is rendered separately.
const commandDocs = {
    '/gtw/vision/Camera/Add': {
        title: 'B01 - Create channel',
        description: 'Create a live stream, on-demand, ONVIF, local video or USB channel. For live RTSP input use channelName, url and channelType.',
        body: {
            channelType: 0,
            channelName: 'Test live channel',
            url: 'rtsp://<username>:<password>@<camera-ip>:554/h264/ch1/main/av_stream',
            channelCode: '',
            channelPic: ''
        },
        fields: [
            ['channelType', 'number', 'Required', '0: live channel; 1: on-demand channel; 2: ONVIF; 3: local video; 6: USB'],
            ['channelName', 'string', 'Recommended', 'Channel name, shown on the page'],
            ['url', 'string', 'Required for live streams', 'Video stream address. Do not use the old field rtspUrl'],
            ['channelCode', 'string', 'Optional', 'External channel number, may be empty'],
            ['channelPic', 'string', 'Optional', 'Channel cover or snapshot path, may be empty']
        ],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}],"resData":{"id":"RT0000000002"}}',
        tips: ['resData.id in a successful add response is the channel ID used later for delete, update, snapshot and task configuration.']
    },
    '/gtw/vision/Camera/Delete': {
        title: 'B02 - Delete channel',
        description: 'Delete one video channel. The field name must be videoChannelId, not cameraId.',
        body: { videoChannelId: 'RT0000000002' },
        fields: [['videoChannelId', 'string', 'Required', 'Channel ID, from resData.id of the Camera/Add response or the Camera/Page list']],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/gtw/vision/Camera/Update': {
        title: 'B03 - Update channel',
        description: 'Update the name, stream address and type of an existing channel.',
        body: {
            videoChannelId: 'RT0000000002',
            channelType: 0,
            channelName: 'Test live channel - modified',
            url: 'rtsp://<username>:<password>@<camera-ip>:554/h264/ch1/main/av_stream',
            channelCode: 'CAM-001'
        },
        fields: [
            ['videoChannelId', 'string', 'Required', 'ID of the channel to update'],
            ['channelType', 'number', 'Required', 'Channel type, same enum as channel creation'],
            ['channelName', 'string', 'Optional', 'Channel name'],
            ['url', 'string', 'Optional', 'Video stream address'],
            ['channelCode', 'string', 'Optional', 'External channel number']
        ],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/gtw/vision/Camera/Page': {
        title: 'B04 - Query channels (paged)',
        description: 'Query the video channel list page by page.',
        body: { pageNum: 1, pageSize: 10, channelName: 'Test', channelStatus: 1 },
        fields: [
            ['pageNum', 'number', 'Required', 'Page number, starting at 1'],
            ['pageSize', 'number', 'Required', 'Items per page'],
            ['channelName', 'string', 'Optional', 'Fuzzy match on channel name'],
            ['channelStatus', 'number', 'Optional', 'Channel status filter, using the enum the device returns']
        ],
        response: '{"resCode":1,"resData":{"total":1,"list":[{"videoChannelId":"RT0000000002","channelName":"Test live channel"}]}}'
    },
    '/gtw/vision/Camera/BatchDelete': {
        title: 'B05 - Delete channels in batch',
        description: 'Delete several video channels at once.',
        body: { videoChannelIds: ['RT0000000002', 'RT0000000003'] },
        fields: [['videoChannelIds', 'string[]', 'Required', 'Array of channel IDs to delete']],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/gtw/vision/Camera/GetPicture': {
        title: 'B06 - Capture channel snapshot',
        description: 'Capture a snapshot of the given channel.',
        body: { videoChannelId: 'RT0000000002' },
        fields: [['videoChannelId', 'string', 'Required', 'ID of the channel to capture']],
        response: '{"resCode":1,"resData":{"picUrl":"/data/picture/RT0000000002.jpg"}}'
    },
    '/gtw/vision/Camera/AddVideo': {
        title: 'B07 - Create local video channel',
        description: 'Create a channel from a local video file already uploaded to the device.',
        body: {
            contentLength: '10485760',
            fileName: 'sample.mp4',
            filePath: '/data/video/sample.mp4',
            channelName: 'Offline video'
        },
        fields: [
            ['contentLength', 'string', 'Required', 'Video file size in bytes'],
            ['fileName', 'string', 'Required', 'Video file name'],
            ['filePath', 'string', 'Required', 'Video file path on the device'],
            ['channelName', 'string', 'Required', 'Channel name']
        ],
        response: '{"resCode":1,"resData":{"id":"VD0000000001"}}'
    },
    '/gtw/vision/Task/SaveOrUpdate': {
        title: 'C01 - Save task configuration and enable',
        description: 'Save the algorithm task configuration for a channel, and enable or update the task.',
        body: {
            channelId: 'RT0000000002',
            algorithmId: 'ALG0000000001',
            scheduleId: '',
            taskConfig: {
                params: [{ key: 'alarmInterval', value: '60' }],
                areas: [],
                shieldedAreas: [],
                facesetConfig: []
            }
        },
        fields: [
            ['channelId', 'string', 'Required', 'Channel ID, from channel creation or the list query'],
            ['algorithmId', 'string', 'Required', 'Algorithm ID, from the algorithm list or the channel-available algorithms API'],
            ['scheduleId', 'string', 'Optional', 'Time template ID; send an empty string or omit it when no template is used'],
            ['taskConfig', 'object', 'Required', 'Algorithm run configuration; its structure is set by the algorithm metadata'],
            ['taskConfig.params', 'object[]', 'Optional', 'Algorithm parameter list'],
            ['taskConfig.areas', 'object[]', 'Optional', 'Detection region list'],
            ['taskConfig.shieldedAreas', 'object[]', 'Optional', 'Masked region list'],
            ['taskConfig.facesetConfig', 'object[]', 'Optional', 'Face library configuration']
        ],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/gtw/vision/Task/ModifyParam': {
        title: 'C02 - Modify task parameters',
        description: 'Modify the algorithm parameters of a configured task.',
        body: {
            channelId: 'RT0000000002',
            algorithmId: 'ALG0000000001',
            taskConfig: {
                params: [{ key: 'alarmInterval', value: '30' }],
                areas: [],
                shieldedAreas: [],
                facesetConfig: []
            }
        },
        fields: [
            ['channelId', 'string', 'Required', 'Channel ID'],
            ['algorithmId', 'string', 'Required', 'Algorithm ID'],
            ['taskConfig', 'object', 'Required', 'New task configuration']
        ],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/gtw/vision/Task/QueryParam': {
        title: 'C03 - Query task parameters',
        description: 'Query the current task configuration of an algorithm on a channel.',
        body: { channelId: 'RT0000000002', algorithmId: 'ALG0000000001' },
        fields: [
            ['channelId', 'string', 'Required', 'Channel ID'],
            ['algorithmId', 'string', 'Required', 'Algorithm ID']
        ],
        response: '{"resCode":1,"resData":{"taskConfig":{"params":[],"areas":[],"shieldedAreas":[],"facesetConfig":[]}}}'
    },
    '/gtw/vision/Task/SwitchTask': {
        title: 'C04 - Start or stop task',
        description: 'Start or stop an algorithm task on a channel.',
        body: { channelId: 'RT0000000002', algorithmId: 'ALG0000000001', switch: 1 },
        fields: [
            ['channelId', 'string', 'Required', 'Channel ID'],
            ['algorithmId', 'string', 'Required', 'Algorithm ID'],
            ['switch', 'number', 'Required', '1 start, 0 stop']
        ],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/gtw/vision/Task/Delete': {
        title: 'C05 - Delete task configuration',
        description: 'Delete the task configuration of a channel and algorithm.',
        body: { channelId: 'RT0000000002', algorithmId: 'ALG0000000001' },
        fields: [
            ['channelId', 'string', 'Required', 'Channel ID'],
            ['algorithmId', 'string', 'Required', 'Algorithm ID']
        ],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/gtw/vision/Task/SelectAllAlgorithmInfo': {
        title: 'C06 - Query algorithms available to a channel',
        description: 'Query the list of algorithms a channel can be configured with.',
        body: { channelId: 'RT0000000002' },
        fields: [['channelId', 'string', 'Required', 'Channel ID']],
        response: '{"resCode":1,"resData":[{"algorithmId":"ALG0000000001","algorithmName":"Safety Helmet Detection"}]}'
    },
    '/gtw/vision/Task/SelectConfigByAlgorithmId': {
        title: 'C07 - Query configuration of an algorithm',
        description: 'Query the configuration details of an algorithm on a channel.',
        body: { channelId: 'RT0000000002', algorithmId: 'ALG0000000001' },
        fields: [
            ['channelId', 'string', 'Required', 'Channel ID'],
            ['algorithmId', 'string', 'Required', 'Algorithm ID']
        ],
        response: '{"resCode":1,"resData":{"algorithmId":"ALG0000000001","taskConfig":{"params":[]}}}'
    },
    '/v1/vision/visionhost/TaskCreate': {
        title: 'D01 - Create core video task',
        description: 'Create a video analysis task on the AI core.',
        body: {
            taskId: 'task-RT0000000002-ALG0000000001',
            videoChannelId: 'RT0000000002',
            videoChannelName: 'Test live channel',
            streamUrl: 'rtsp://<username>:<password>@<camera-ip>:554/h264/ch1/main/av_stream',
            algorithmCode: 'helmet_detect',
            algorithmUpdateTime: '1716172800000',
            algorithmId: 'ALG0000000001',
            algorithmName: 'Safety Helmet Detection',
            taskConfig: { params: [], areas: [], shieldedAreas: [], facesetConfig: [] }
        },
        fields: [
            ['taskId', 'string', 'Required', 'Unique task ID'],
            ['videoChannelId', 'string', 'Required', 'Video channel ID'],
            ['videoChannelName', 'string', 'Optional', 'Video channel name'],
            ['streamUrl', 'string', 'Optional', 'Video stream address'],
            ['algorithmCode', 'string', 'Required', 'Algorithm code'],
            ['algorithmUpdateTime', 'string', 'Required', 'Algorithm update time or version timestamp'],
            ['algorithmId', 'string', 'Optional', 'Platform algorithm ID'],
            ['algorithmName', 'string', 'Optional', 'Algorithm name'],
            ['taskConfig', 'object', 'Optional', 'Algorithm run configuration']
        ],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/v1/vision/visionhost/TaskCancle': {
        title: 'D02 - Cancel core video task',
        description: 'Cancel a core video task.',
        body: { taskId: 'task-RT0000000002-ALG0000000001' },
        fields: [['taskId', 'string', 'Required', 'ID of the task to cancel']],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/v1/vision/visionhost/Info': {
        title: 'D03 - Query core info',
        description: 'Query AI core runtime information.',
        body: { devId: '<device-sn>' },
        fields: [['devId', 'string', 'Required', 'Device SN or device ID']],
        response: '{"resCode":1,"resData":{"devId":"<device-sn>","hostStatus":0}}'
    },
    '/gtw/vision/System/QueryDeviceInfo': {
        title: 'E00 - Query device info',
        description: 'Query basic device information.',
        body: {},
        fields: [],
        response: '{"resCode":1,"resData":{}}'
    },
    '/gtw/vision/System/QueryHardwareResource': {
        title: 'E00 - Query hardware resources',
        description: 'Query CPU, memory, disk and other hardware resources.',
        body: {},
        fields: [],
        response: '{"resCode":1,"resData":{}}'
    },
    '/gtw/vision/System/QueryMqttAdapterParam': {
        title: 'E01 - Query MQTT parameters',
        description: 'Query the device MQTT adapter parameters.',
        body: {},
        fields: [],
        response: '{"resCode":1,"resData":{"switch":true,"url":"192.168.0.10","port":1883,"authMode":0}}'
    },
    '/gtw/vision/System/SetMqttAdapterParam': {
        title: 'E02 - Set MQTT parameters',
        description: 'Set the device MQTT connection parameters.',
        body: {
            switch: true,
            url: '192.168.0.10',
            port: 1883,
            authMode: 0,
            clientId: '<device-sn>',
            userName: 'visionbox::<device-sn>',
            passwd: '******'
        },
        fields: [
            ['switch', 'boolean', 'Required', 'Whether the MQTT adapter is enabled'],
            ['url', 'string', 'Required', 'MQTT broker address'],
            ['port', 'number', 'Required', 'MQTT broker port'],
            ['authMode', 'number', 'Required', 'Authentication mode, using the device configuration enum'],
            ['clientId', 'string', 'Optional', 'Client ID'],
            ['userName', 'string', 'Optional', 'MQTT user name'],
            ['passwd', 'string', 'Optional', 'MQTT password']
        ],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/gtw/vision/System/QueryRunModeParam': {
        title: 'E03 - Query run mode',
        description: 'Query the device run mode.',
        body: {},
        fields: [],
        response: '{"resCode":1,"resData":{"runMode":1}}'
    },
    '/gtw/vision/System/ModifyRunModeParam': {
        title: 'E03 - Modify run mode',
        description: 'Modify the device run mode.',
        body: { runMode: 1 },
        fields: [['runMode', 'number', 'Required', 'Run mode value, using the enum the device supports']],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/gtw/vision/System/QueryIotNetworkParam': {
        title: 'E04 - Query IoT network parameters',
        description: 'Query IoT network parameters.',
        body: {},
        fields: [],
        response: '{"resCode":1,"resData":{}}'
    },
    '/gtw/vision/System/ModifyIotNetworkParam': {
        title: 'E04 - Modify IoT network parameters',
        description: 'Modify IoT network parameters.',
        body: {
            mqttIp: '192.168.0.10',
            mqttPort: 1883,
            httpUrl: 'http://192.168.0.10:18080',
            status: true
        },
        fields: [
            ['mqttIp', 'string', 'Required', 'MQTT service address'],
            ['mqttPort', 'number', 'Required', 'MQTT service port'],
            ['httpUrl', 'string', 'Required', 'HTTP service address'],
            ['status', 'boolean', 'Required', 'Whether this network configuration is enabled']
        ],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/gtw/vision/Algorithm/Page': {
        title: 'F01 - Query algorithms (paged)',
        description: 'Query the algorithm list page by page.',
        body: { pageNum: 1, pageSize: 10, algorithmName: 'Helmet', algorithmId: '' },
        fields: [
            ['pageNum', 'number', 'Required', 'Page number, starting at 1'],
            ['pageSize', 'number', 'Required', 'Items per page'],
            ['algorithmName', 'string', 'Optional', 'Filter by algorithm name'],
            ['algorithmId', 'string', 'Optional', 'Filter by algorithm ID']
        ],
        response: '{"resCode":1,"resData":{"total":1,"list":[{"algorithmId":"ALG0000000001","algorithmName":"Safety Helmet Detection"}]}}'
    },
    '/gtw/vision/Algorithm/Add': {
        title: 'F02 - Add algorithm configuration',
        description: 'Add an algorithm configuration record.',
        body: {
            algorithmCode: 'helmet_detect',
            algorithmName: 'Safety Helmet Detection',
            algorithmCategory: 1,
            algorithmUsage: 0,
            checkType: 0,
            remark: 'Construction site safety detection',
            eventType: 'helmet_alarm',
            filePath: '/data/algorithm/helmet.zip'
        },
        fields: [
            ['algorithmCode', 'string', 'Optional', 'Algorithm code'],
            ['algorithmName', 'string', 'Required', 'Algorithm name'],
            ['algorithmCategory', 'number', 'Required', 'Algorithm category, using the platform enum'],
            ['algorithmUsage', 'number', 'Required', 'Algorithm usage, using the platform enum'],
            ['checkType', 'number', 'Optional', 'Detection type'],
            ['remark', 'string', 'Optional', 'Remark'],
            ['eventType', 'string', 'Optional', 'Event type code'],
            ['filePath', 'string', 'Optional', 'Algorithm file path']
        ],
        response: '{"resCode":1,"resData":{"algorithmId":"ALG0000000001"}}'
    },
    '/gtw/vision/Algorithm/Update': {
        title: 'F03 - Edit algorithm configuration',
        description: 'Edit an existing algorithm configuration.',
        body: {
            algorithmId: 'ALG0000000001',
            algorithmName: 'Safety Helmet Detection - new version',
            algorithmCategory: 1,
            remark: 'Updated parameters'
        },
        fields: [
            ['algorithmId', 'string', 'Required', 'Algorithm ID'],
            ['algorithmName', 'string', 'Optional', 'Algorithm name'],
            ['algorithmCategory', 'number', 'Optional', 'Algorithm category'],
            ['remark', 'string', 'Optional', 'Remark']
        ],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/gtw/vision/Algorithm/Delete': {
        title: 'F04 - Delete algorithm configuration',
        description: 'Delete an algorithm configuration.',
        body: { algorithmId: 'ALG0000000001' },
        fields: [['algorithmId', 'string', 'Required', 'Algorithm ID']],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/gtw/vision/algorithm/layout/save': {
        title: 'F05 - Save algorithm layout',
        description: 'Save the layout algorithm version and metadata.',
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
            filePath: '/data/algorithm/layout/helmet.json'
        },
        fields: [
            ['confVersionId', 'string', 'Required', 'Layout configuration version ID'],
            ['configVersionName', 'string', 'Optional', 'Layout configuration version name'],
            ['algorithmId', 'string', 'Required', 'Algorithm ID'],
            ['algorithmCategory', 'string', 'Optional', 'Algorithm category'],
            ['algorithmUsage', 'string', 'Optional', 'Algorithm usage'],
            ['atomicList', 'string', 'Optional', 'The current DTO is a string; send a JSON string, e.g. []'],
            ['algorithmProcessdata', 'string', 'Optional', 'The current DTO is a string; send a JSON string, e.g. {}'],
            ['algorithmMetadata', 'string', 'Optional', 'The current DTO is a string; send a JSON string, e.g. {}'],
            ['filePath', 'string', 'Optional', 'Layout file path']
        ],
        response: '{"resCode":1,"resMsg":[{"msgCode":"0","msgText":"Operation succeeded"}]}'
    },
    '/gtw/vision/algorithm/layout/list': {
        title: 'F06 - Query layout algorithm list',
        description: 'Query the layout algorithm list.',
        body: { supplier: 'VISION', algorithmUsage: -1, filePath: '' },
        fields: [
            ['supplier', 'string', 'Optional', 'Supplier identifier'],
            ['algorithmUsage', 'number', 'Optional', '-1 means no filter'],
            ['filePath', 'string', 'Optional', 'Filter by file path']
        ],
        response: '{"resCode":1,"resData":[]}'
    },
    '/gtw/vision/algorithm/layout/detail': {
        title: 'F07 - Query layout algorithm details',
        description: 'Query the details of a layout algorithm.',
        body: { id: 'ALG0000000001', filePath: '/data/algorithm/layout/helmet.json' },
        fields: [
            ['id', 'string', 'Required', 'Layout algorithm ID'],
            ['filePath', 'string', 'Optional', 'Layout file path']
        ],
        response: '{"resCode":1,"resData":{"id":"ALG0000000001"}}'
    },
    '/gtw/vision/atomic/action/list': {
        title: 'F08 - Query atomic action list',
        description: 'Query the atomic action list.',
        body: { actionUsage: 0, filePath: '' },
        fields: [
            ['actionUsage', 'number', 'Optional', 'Action usage, using the platform enum'],
            ['filePath', 'string', 'Optional', 'Action definition file path']
        ],
        response: '{"resCode":1,"resData":[]}'
    }
};

const templates = Object.fromEntries(
    Object.entries(commandDocs).map(([action, doc]) => [action, doc.body])
);

// DOM Elements
const tabs = document.querySelectorAll('.nav-btn');
const tabContents = document.querySelectorAll('.tab-content');
const alertsList = document.getElementById('alerts-list');
const deviceList = document.getElementById('device-list');
const mqttAction = document.getElementById('mqtt-action');
const customAction = document.getElementById('custom-action');
const mqttPayload = document.getElementById('mqtt-payload');
const mqttHelp = document.getElementById('mqtt-help');
const targetDevice = document.getElementById('target-device');
const sendMqttBtn = document.getElementById('send-mqtt');
const mqttLogs = document.getElementById('mqtt-logs');
const clearAlertsBtn = document.getElementById('clear-alerts');
const detailModal = document.getElementById('detail-modal');
const modalBody = document.getElementById('modal-body');
const closeModal = document.querySelector('.close-modal');

// --- Initialization ---

async function init() {
    try {
        const res = await fetch('/api/state');
        const data = await res.json();
        devices = data.devices;
        alerts = data.httpEvents;
        if (templates[mqttAction.value]) {
            mqttPayload.value = JSON.stringify(templates[mqttAction.value], null, 2);
        }
        renderCommandHelp(mqttAction.value);
        
        renderDevices();
        alerts.forEach(addAlertToUI);
        data.mqttMessages.reverse().forEach(addMqttLog);
    } catch (e) {
        console.error('Failed to init state', e);
    }
}

init();

// --- Tab Switching ---

tabs.forEach(tab => {
    tab.addEventListener('click', () => {
        const target = tab.dataset.tab;
        tabs.forEach(t => t.classList.remove('active'));
        tabContents.forEach(c => c.classList.remove('active'));
        tab.classList.add('active');
        document.getElementById(target).classList.add('active');
    });
});

// --- HTTP Alerts ---

// Render the detection target list from the `targets` field of the device push payload
// (commit 3fcabdc8, PR #51). Each target has label / confidence / trackId / box. For
// statistics events without individual targets the device sends no targets; return an
// empty string so the card reserves no space.
function buildTargetsHtml(alert) {
    const targets = Array.isArray(alert.targets) ? alert.targets : [];
    if (targets.length === 0) return '';

    const items = targets.map((t, idx) => {
        const label = escapeHtml(t.label || `Target ${idx + 1}`);
        const conf = typeof t.confidence === 'number'
            ? `<span class="alert-target-conf">${Math.round(t.confidence * 100)}%</span>`
            : '';
        const track = t.trackId
            ? `<span class="alert-target-track">#${escapeHtml(t.trackId)}</span>`
            : '';
        const b = t.box || {};
        const hasBox = b.x != null || b.y != null || b.width != null || b.height != null;
        const boxTitle = hasBox
            ? ` title="Box (x, y, w, h): ${b.x ?? '-'}, ${b.y ?? '-'}, ${b.width ?? '-'}, ${b.height ?? '-'} px"`
            : '';
        return `<span class="alert-target"${boxTitle}><span class="alert-target-label">${label}</span>${conf}${track}</span>`;
    }).join('');

    return `<p class="alert-targets-row"><strong>Detection targets:</strong> <span class="alert-targets">${items}</span></p>`;
}

function addAlertToUI(alert, prepend = false) {
    const card = document.createElement('div');
    card.className = 'alert-card';
    
    const time = new Date(alert._receivedAt || Date.now()).toLocaleTimeString();
    const targetCount = Array.isArray(alert.targets) ? alert.targets.length : 0;
    const targetsHtml = buildTargetsHtml(alert);
    
    let imagesHtml = '';
    if (alert.orignalPicture) imagesHtml += `<div class="alert-img-container"><img src="data:image/jpeg;base64,${alert.orignalPicture}" onclick="showDetail('image', '${alert.orignalPicture}')"></div>`;
    if (alert.fullPicture) imagesHtml += `<div class="alert-img-container"><img src="data:image/jpeg;base64,${alert.fullPicture}" onclick="showDetail('image', '${alert.fullPicture}')"></div>`;
    if (alert.detectedPicture) imagesHtml += `<div class="alert-img-container"><img src="data:image/jpeg;base64,${alert.detectedPicture}" onclick="showDetail('image', '${alert.detectedPicture}')"></div>`;

    card.innerHTML = `
        <div class="alert-header">
            <span>
                ${alert.algorithmName || 'Unknown algorithm'}
                ${targetCount > 0 ? `<span class="alert-target-count" title="Detection target count">🎯 ${targetCount}</span>` : ''}
            </span>
            <span>${time}</span>
        </div>
        <div class="alert-body">
            <div class="alert-images">${imagesHtml}</div>
            <div class="alert-info">
                <p><strong>Device ID:</strong> ${alert.devId || 'N/A'}</p>
                <p><strong>Channel:</strong> ${alert.channelName || alert.videoChannelId || 'N/A'}</p>
                <p><strong>Category:</strong> ${alert.category || 'N/A'}</p>
                ${targetsHtml}
                ${alert.video ? `<button class="btn btn-primary btn-sm" onclick="showDetail('video', '${alert.video}')">Play video</button>` : ''}
            </div>
        </div>
    `;
    
    if (prepend) {
        alertsList.prepend(card);
    } else {
        alertsList.appendChild(card);
    }
}

function showDetail(type, data) {
    modalBody.innerHTML = '';
    if (type === 'image') {
        const img = document.createElement('img');
        img.src = `data:image/jpeg;base64,${data}`;
        img.style.maxWidth = '100%';
        modalBody.appendChild(img);
    } else if (type === 'video') {
        const video = document.createElement('video');
        video.controls = true;
        video.autoplay = true;
        // The server serves /video/* paths
        video.src = `/video/${data.startsWith('/') ? data.substring(1) : data}`;
        modalBody.appendChild(video);
    }
    detailModal.classList.remove('hidden');
}

closeModal.onclick = () => detailModal.classList.add('hidden');
window.onclick = (event) => {
    if (event.target === detailModal) detailModal.classList.add('hidden');
};

clearAlertsBtn.onclick = () => {
    alertsList.innerHTML = '';
    alerts = [];
};

// --- MQTT Testing ---

function renderDevices() {
    deviceList.innerHTML = '';
    devices.forEach(dev => {
        const li = document.createElement('li');
        li.className = `device-item ${selectedDeviceSn === dev.deviceSn ? 'active' : ''}`;
        li.innerHTML = `
            <span class="device-sn">${dev.deviceSn}</span>
            <span class="device-status">${dev.status || 'online'}</span>
            <div style="font-size: 0.7rem; color: #64748b;">
                Model: ${dev.deviceModel || 'N/A'}<br>
                CPU: ${dev.cpuUsage ? (dev.cpuUsage * 100).toFixed(1) + '%' : 'N/A'}
            </div>
        `;
        li.onclick = () => {
            selectedDeviceSn = dev.deviceSn;
            targetDevice.value = dev.deviceSn;
            renderDevices();
        };
        deviceList.appendChild(li);
    });
}

mqttAction.onchange = () => {
    const val = mqttAction.value;
    if (val === 'custom') {
        customAction.classList.remove('hidden');
        renderCommandHelp(val);
    } else {
        customAction.classList.add('hidden');
        if (templates[val]) {
            mqttPayload.value = JSON.stringify(templates[val], null, 2);
        }
        renderCommandHelp(val);
    }
};

function escapeHtml(value) {
    return String(value)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function renderCommandHelp(action) {
    if (!mqttHelp) return;

    const doc = commandDocs[action];
    if (!doc) {
        mqttHelp.innerHTML = `
            <div class="mqtt-help-title">Custom API</div>
            <p>Enter the full Action and put the business JSON for the API in JSON Body. When sending, the tool wraps the business JSON into the outer MQTT body string.</p>
        `;
        return;
    }

    const fieldRows = doc.fields.length
        ? doc.fields.map(([name, type, required, remark]) => `
            <tr>
                <td><code>${escapeHtml(name)}</code></td>
                <td>${escapeHtml(type)}</td>
                <td>${escapeHtml(required)}</td>
                <td>${escapeHtml(remark)}</td>
            </tr>
        `).join('')
        : '<tr><td colspan="4">No request parameters; an empty object <code>{}</code> is sent.</td></tr>';

    const tips = (doc.tips || []).map(tip => `<li>${escapeHtml(tip)}</li>`).join('');
    const response = doc.response ? `<pre>${escapeHtml(doc.response)}</pre>` : '';

    mqttHelp.innerHTML = `
        <div class="mqtt-help-title">${escapeHtml(doc.title)}</div>
        <p>${escapeHtml(doc.description)}</p>
        ${tips ? `<ul>${tips}</ul>` : ''}
        <table>
            <thead>
                <tr><th>Field</th><th>Type</th><th>Required</th><th>Description</th></tr>
            </thead>
            <tbody>${fieldRows}</tbody>
        </table>
        <div class="mqtt-help-subtitle">Response example</div>
        ${response}
        <p class="mqtt-help-note">Note: the descriptions are not sent with the command; only the JSON Body on the left is sent as business parameters.</p>
    `;
}

sendMqttBtn.onclick = async () => {
    const sn = targetDevice.value;
    const action = mqttAction.value === 'custom' ? customAction.value : mqttAction.value;
    let body;
    try {
        body = JSON.parse(mqttPayload.value);
    } catch (e) {
        alert('Invalid JSON payload');
        return;
    }

    if (!sn) {
        alert('Please specify a target device SN');
        return;
    }

    try {
        const res = await fetch('/api/mqtt/send', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ deviceSn: sn, action, body })
        });
        const result = await res.json();
        if (result.success) {
            console.log('Command sent');
        }
    } catch (e) {
        console.error('Failed to send MQTT', e);
    }
};

function addMqttLog(log) {
    const entry = document.createElement('div');
    entry.className = 'log-entry';
    const time = new Date(log.at).toLocaleTimeString();
    const typeClass = log.type === 'sent' ? 'log-type-sent' : 'log-type-received';
    const direction = log.type === 'sent' ? '-> SENT' : '<- RECV';
    
    entry.innerHTML = `
        <span class="${typeClass}">[${time}] ${direction}</span>
        <span style="color: #94a3b8">Topic: ${log.topic}</span>
        <pre style="margin: 5px 0 0 0; color: #e2e8f0">${JSON.stringify(log.payload, null, 2)}</pre>
    `;
    mqttLogs.prepend(entry);
}

// --- Socket.io Events ---

socket.on('http_event', (alert) => {
    alerts.unshift(alert);
    addAlertToUI(alert, true);
});

socket.on('mqtt_log', (log) => {
    addMqttLog(log);
});

socket.on('device_updated', (device) => {
    const idx = devices.findIndex(d => d.deviceSn === device.deviceSn);
    if (idx > -1) {
        devices[idx] = device;
    } else {
        devices.push(device);
    }
    renderDevices();
    refreshDeviceSnSelect();
});

socket.on('mqtt_client_connected', ({ id }) => {
    console.log('MQTT Client connected:', id);
});

socket.on('mqtt_client_disconnected', ({ id }) => {
    console.log('MQTT Client disconnected:', id);
});

// ══════════════════════════════════════════════════════════════════════════
// MQTT automated test page
// ══════════════════════════════════════════════════════════════════════════

let autoTestRunning = false;
let autoTestResults = [];
let autoTestCategories = [];

// Category display names
const categoryLabels = {
    builtin: 'Built-in protocol',
    'core-task': 'Core tasks',
    system: 'System management',
    camera: 'Camera',
    task: 'Task configuration',
    algorithm: 'Algorithm management',
    exception: 'Exception scenarios',
};

// Load the category list
async function loadCategories() {
    try {
        const res = await fetch('/api/mqtt/test/categories');
        autoTestCategories = await res.json();
        renderCategoryChecklist();
    } catch (e) {
        console.error('Failed to load categories', e);
        // Fallback: use the default categories
        autoTestCategories = Object.entries(categoryLabels).map(([key, label]) => ({
            key, label, icon: '', count: '?',
        }));
        renderCategoryChecklist();
    }
}

// Refresh the target device dropdown (synced from state.devices)
// Safe to call before the tab is opened (returns early when getElementById returns null)
function refreshDeviceSnSelect() {
    const select = document.getElementById('auto-test-sn');
    if (!select) return;  // do not update while the tab is not open
    const currentVal = select.value;

    // keep the existing options and rebuild the list
    select.innerHTML = '';

    // always keep the simulated test device option
    const syntheticOption = document.createElement('option');
    syntheticOption.value = 'test-device-auto-001';
    syntheticOption.textContent = '🖥️ Simulated test device (test-device-auto-001)';
    syntheticOption.style.color = '#64748b';
    select.appendChild(syntheticOption);

    // add the real online devices
    if (devices.length > 0) {
        const group = document.createElement('optgroup');
        group.label = '── Online devices ──';
        devices.forEach(dev => {
            const sn = dev.deviceSn || dev.devId || '';
            if (!sn) return;
            const option = document.createElement('option');
            option.value = sn;
            const model = dev.deviceModel ? ` (${dev.deviceModel})` : '';
            option.textContent = `${sn}${model}`;
            group.appendChild(option);
        });
        select.appendChild(group);
    } else {
        const emptyGroup = document.createElement('optgroup');
        emptyGroup.label = '── Online devices (none) ──';
        const emptyOption = document.createElement('option');
        emptyOption.disabled = true;
        emptyOption.textContent = 'No online devices';
        emptyGroup.appendChild(emptyOption);
        select.appendChild(emptyGroup);
    }

    // restore the previously selected value
    select.value = currentVal || 'test-device-auto-001';
}

function renderCategoryChecklist() {
    const container = document.getElementById('auto-test-categories');
    if (!container) return;
    container.innerHTML = autoTestCategories
        .filter(c => c.count > 0)
        .map(c => {
            const readOnly = c.count - c.mutationCount;
            const mutationNote = c.mutationCount > 0
                ? ` (<span style="color:#16a34a;">📖${readOnly}</span> + <span style="color:#dc2626;">🔧${c.mutationCount}</span>)`
                : '';
            return `
                <label title="${c.label}: 📖 read-only ${readOnly}, 🔧 modifying ${c.mutationCount}">
                    <input type="checkbox" value="${c.key}" checked>
                    <span>${c.icon} ${c.label}</span>
                    <span style="color:#64748b;font-size:0.75rem;">(${c.count})${mutationNote}</span>
                </label>
            `;
        }).join('');
}

// Handle a device SN change
function onDeviceSnChange() {
    const select = document.getElementById('auto-test-sn');
    if (!select) return;
    const sn = select.value;
    const isSimulated = sn === 'test-device-auto-001';

    const warnBox = document.getElementById('auto-test-device-warning');
    if (warnBox) {
        if (isSimulated) {
            warnBox.classList.add('hidden');
        } else {
            warnBox.classList.remove('hidden');
            warnBox.querySelector('.warn-device-sn').textContent = escapeHtml(sn);
        }
    }

    // on a real device, uncheck the modifying case categories automatically
    if (!isSimulated) {
        const checkboxes = document.querySelectorAll('#auto-test-categories input[type="checkbox"]');
        checkboxes.forEach(cb => {
            const cat = autoTestCategories.find(c => c.key === cb.value);
            if (cat && cat.mutationCount > 0) {
                cb.checked = false;
                cb.parentElement.style.opacity = '0.5';
            }
        });
    } else {
        // on the simulated device, check every category again
        const checkboxes = document.querySelectorAll('#auto-test-categories input[type="checkbox"]');
        checkboxes.forEach(cb => {
            cb.checked = true;
            cb.parentElement.style.opacity = '1';
        });
    }
}

// Get the selected categories
function getSelectedCategories() {
    const checkboxes = document.querySelectorAll('#auto-test-categories input[type="checkbox"]:checked');
    return Array.from(checkboxes).map(cb => cb.value);
}

// Refresh the report history list
async function loadTestHistory() {
    const container = document.getElementById('auto-test-history');
    if (!container) return;
    try {
        const res = await fetch('/api/mqtt/test/history');
        const list = await res.json();
        if (list.length === 0) {
            container.innerHTML = '<p class="text-muted">No report history</p>';
            return;
        }
        container.innerHTML = list.map(item => {
            const s = item.summary || {};
            const time = item.timestamp ? new Date(item.timestamp).toLocaleString('en-US') : 'Unknown';
            return `
                <div class="history-item" onclick="loadHistoryReport('${item.filename}')" title="Click to view details">
                    <div class="history-item-time">${time}</div>
                    <div class="history-item-stats">
                        <span style="color:#16a34a;">✅ ${s.passed || 0}</span>
                        <span style="color:#dc2626;">❌ ${s.failed || 0}</span>
                        <span style="color:#d97706;">⏱ ${s.timeout || 0}</span>
                        <span style="color:#7c3aed;">⏱ ${s.totalElapsed || '?'}</span>
                        <span>Pass rate: ${s.passRate || '?'}</span>
                    </div>
                </div>
            `;
        }).join('');
    } catch (e) {
        container.innerHTML = '<p class="text-muted">Failed to load</p>';
    }
}

// Click a historical report to view details
async function loadHistoryReport(filename) {
    try {
        const res = await fetch(`/api/mqtt/test/history/${encodeURIComponent(filename)}`);
        const report = await res.json();
        renderHistoryReport(report);
    } catch (e) {
        console.error('Failed to load report', e);
    }
}

function renderHistoryReport(report) {
    const container = document.getElementById('auto-test-results');
    const summary = report.summary || {};
    const results = report.results || [];

    // update the summary
    updateSummaryUI({
        summary: {
            total: results.length,
            passed: summary.passed || 0,
            failed: summary.failed || 0,
            timeout: summary.timeout || 0,
            warn: summary.warn || 0,
            passRate: summary.passRate || '0%',
            totalElapsed: summary.totalElapsed || '?',
            failures: summary.failures || [],
        },
    });

    // render the results list
    const statusEl = document.getElementById('auto-test-status');
    if (statusEl) statusEl.textContent = '(report history)';
    document.getElementById('auto-test-summary').classList.remove('hidden');
    document.getElementById('auto-test-progress-bar').classList.add('hidden');

    container.innerHTML = results.map((r, i) => buildResultLine(r, i)).join('');
    container.scrollTop = 0;
}

// Start tests
async function startAutoTest() {
    if (autoTestRunning) return;

    const timeoutMs = parseInt(document.getElementById('auto-test-timeout').value) || 5000;
    const categories = getSelectedCategories();
    const deviceSn = document.getElementById('auto-test-sn').value || 'test-device-auto-001';

    if (categories.length === 0) {
        alert('Select at least one test category');
        return;
    }

    autoTestRunning = true;
    autoTestResults = [];
    updateButtonStates();

    // clear
    const container = document.getElementById('auto-test-results');
    container.innerHTML = '<p class="text-muted">Starting the test engine...</p>';
    document.getElementById('auto-test-summary').classList.remove('hidden');
    document.getElementById('auto-test-progress-bar').classList.remove('hidden');
    const statusEl = document.getElementById('auto-test-status');
    if (statusEl) statusEl.textContent = '(starting...)';

    try {
        const res = await fetch('/api/mqtt/test/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ categories, timeoutMs, deviceSn }),
        });
        const data = await res.json();
        if (!data.success) {
            alert('Failed to start tests: ' + (data.error || 'unknown error'));
            autoTestRunning = false;
            updateButtonStates();
        }
    } catch (e) {
        console.error('Failed to start test', e);
        autoTestRunning = false;
        updateButtonStates();
    }
}

// Stop tests
async function stopAutoTest() {
    if (!autoTestRunning) return;
    try {
        await fetch('/api/mqtt/test/stop', { method: 'POST' });
    } catch (e) {
        console.error('Failed to stop test', e);
    }
}

function updateButtonStates() {
    const startBtn = document.getElementById('auto-test-start');
    const stopBtn = document.getElementById('auto-test-stop');
    if (startBtn) startBtn.disabled = autoTestRunning;
    if (stopBtn) stopBtn.disabled = !autoTestRunning;
}

// Build the result row HTML (always expandable to show input and output)
function buildResultLine(r, index) {
    const catLabel = categoryLabels[r.category] || r.category;
    const mutationBadge = r.mutation ? ' 🔧' : ' 📖';
    let icon, cssClass;
    switch (r.verdict) {
        case 'PASS':  icon = '✅'; cssClass = 'test-result-pass'; break;
        case 'FAIL':  icon = '❌'; cssClass = 'test-result-fail'; break;
        case 'TIMEOUT': icon = '⏰'; cssClass = 'test-result-timeout'; break;
        case 'WARN':  icon = '⚠️'; cssClass = 'test-result-warn'; break;
        case 'ABORTED': icon = '⊘'; cssClass = 'test-result-info'; break;
        default:      icon = '⏳'; cssClass = 'test-result-running'; break;
    }
    const elapsed = r.elapsedMs ? `${r.elapsedMs}ms` : '';
    const errorLine = r.error ? `<div class="test-result-error">↳ ${escapeHtml(r.error)}</div>` : '';
    const detailLine = r.detail && !r.error ? `<div class="test-result-info">↳ ${escapeHtml(r.detail)}</div>` : '';

    const idx = index !== undefined ? index : Date.now();

    const reqPretty = r.requestPayload ? formatJsonForDisplay(r.requestPayload) : null;
    const rspPretty = r.responsePayload ? formatJsonForDisplay(r.responsePayload) : null;
    // rebuild the response from responseBody + responseHead (fallback)
    const rspFromParts = (!rspPretty && r.responseHead)
        ? JSON.stringify({ head: r.responseHead, body: r.responseBody }, null, 2) : null;

    return `
        <div class="test-result-row">
            <div class="test-result-line clickable" onclick="togglePayload('payload-${idx}', this)">
                <span class="test-result-icon ${cssClass}">${icon}</span>
                <span class="test-result-text">
                    <span class="test-result-cat">${escapeHtml(catLabel)}</span>
                    ${escapeHtml(r.name)}
                    ${errorLine}
                    ${detailLine}
                </span>
                <span class="test-result-elapsed">${elapsed}</span>
                <span class="test-result-expand">▼</span>
            </div>
            <div class="test-payload-panel hidden" id="payload-${idx}">
                ${reqPretty ? `<div class="payload-section">
                    <div class="payload-label">📤 Request</div>
                    <pre class="payload-json">${escapeHtml(reqPretty)}</pre>
                </div>` : `<div class="payload-section">
                    <div class="payload-label">📤 Request</div>
                    <pre class="payload-json" style="color:#64748b;">(no request data)</pre>
                </div>`}
                ${rspPretty || rspFromParts ? `<div class="payload-section">
                    <div class="payload-label">📥 Response</div>
                    <pre class="payload-json">${escapeHtml(rspPretty || rspFromParts)}</pre>
                </div>` : `<div class="payload-section">
                    <div class="payload-label">📥 Response</div>
                    <pre class="payload-json" style="color:#64748b;">(no response data)</pre>
                </div>`}
            </div>
        </div>
    `;
}

// Format JSON for display (compact but readable)
function formatJsonForDisplay(jsonStr) {
    try {
        const obj = JSON.parse(jsonStr);
        return JSON.stringify(obj, null, 2);
    } catch (_) {
        return jsonStr;
    }
}

// Expand or collapse the input/output panel
function togglePayload(payloadId, lineEl) {
    const panel = document.getElementById(payloadId);
    if (!panel) return;
    const isHidden = panel.classList.contains('hidden');
    panel.classList.toggle('hidden');
    // update the expand arrow
    const expandEl = lineEl.querySelector('.test-result-expand');
    if (expandEl) {
        expandEl.textContent = isHidden ? '▲' : '▼';
    }
}

function updateSummaryUI(data) {
    const s = data.summary;
    document.getElementById('sum-pass').textContent = s.passed || 0;
    document.getElementById('sum-fail').textContent = s.failed || 0;
    document.getElementById('sum-timeout').textContent = s.timeout || 0;
    document.getElementById('sum-warn').textContent = s.warn || 0;
    document.getElementById('sum-rate').textContent = s.passRate || '0%';
    document.getElementById('sum-elapsed').textContent = s.totalElapsed || '0s';
}

// ── Socket.IO events ──────────────────────────────────────────────────────

socket.on('test_start', (info) => {
    const container = document.getElementById('auto-test-results');
    container.innerHTML = '';
    const statusEl = document.getElementById('auto-test-status');
    if (statusEl) statusEl.textContent = `(0/${info.total})`;
    document.getElementById('auto-test-progress-bar').classList.remove('hidden');
    document.querySelector('.progress-bar-inner').style.width = '0%';
    document.querySelector('.progress-bar-text').textContent = `0 / ${info.total}`;
});

socket.on('test_progress', (info) => {
    const statusEl = document.getElementById('auto-test-status');
    if (statusEl) statusEl.textContent = `(${info.index}/${info.total})`;
    const pct = Math.round((info.index / info.total) * 100);
    document.querySelector('.progress-bar-inner').style.width = pct + '%';
    document.querySelector('.progress-bar-text').textContent = `${info.index} / ${info.total} (${pct}%)`;

    // remove the previous running placeholder row
    const container = document.getElementById('auto-test-results');
    const prevRunning = container.querySelector('.test-result-row-running');
    if (prevRunning) prevRunning.remove();

    // add a new "running" row (same structure as a result row, so test_result can remove it)
    const catLabel = categoryLabels[info.category] || info.category;
    const row = document.createElement('div');
    row.className = 'test-result-row test-result-row-running';
    row.innerHTML = `
        <div class="test-result-line">
            <span class="test-result-icon test-result-running">⏳</span>
            <span class="test-result-text">
                <span class="test-result-cat">${escapeHtml(catLabel)}</span>
                ${escapeHtml(info.name)}
            </span>
            <span class="test-result-elapsed">...</span>
        </div>
    `;
    container.appendChild(row);
    container.scrollTop = container.scrollHeight;
});

socket.on('test_result', (result) => {
    // debug log: confirm whether the data contains the payload field
    console.log('[test_result]', result.testId, result.verdict,
        'req:', typeof result.requestPayload, 'rsp:', typeof result.responsePayload,
        'head:', !!result.responseHead, 'body:', !!result.responseBody,
        'keys:', Object.keys(result).join(','));

    autoTestResults.push(result);

    const container = document.getElementById('auto-test-results');
    // remove the running placeholder row
    const runningRow = container.querySelector('.test-result-row-running');
    if (runningRow) runningRow.remove();

    // insert the result row
    const tmpDiv = document.createElement('div');
    tmpDiv.innerHTML = buildResultLine(result, autoTestResults.length);
    const resultRow = tmpDiv.firstElementChild;
    if (resultRow) {
        container.appendChild(resultRow);
    }
    container.scrollTop = container.scrollHeight;

    // update the summary live
    const counts = { PASS: 0, FAIL: 0, TIMEOUT: 0, WARN: 0, ABORTED: 0 };
    autoTestResults.forEach(r => { counts[r.verdict] = (counts[r.verdict] || 0) + 1; });
    const total = autoTestResults.length;
    const passRate = total > 0 ? ((counts.PASS / total) * 100).toFixed(1) + '%' : '0%';
    updateSummaryUI({
        summary: {
            passed: counts.PASS, failed: counts.FAIL, timeout: counts.TIMEOUT,
            warn: counts.WARN, aborted: counts.ABORTED, passRate, totalElapsed: '...',
            failures: [],
        },
    });
});

socket.on('test_done', (report) => {
    autoTestRunning = false;
    updateButtonStates();
    updateSummaryUI(report);

    const statusEl = document.getElementById('auto-test-status');
    if (statusEl) statusEl.textContent = '(finished)';
    document.querySelector('.progress-bar-text').textContent = 'Finished';

    // refresh the history list
    loadTestHistory();
});

socket.on('test_stopped', (info) => {
    autoTestRunning = false;
    updateButtonStates();
    const statusEl = document.getElementById('auto-test-status');
    if (statusEl) statusEl.textContent = '(stopped)';
    document.querySelector('.progress-bar-text').textContent = 'Stopped';
});

socket.on('test_error', (info) => {
    autoTestRunning = false;
    updateButtonStates();
    const statusEl = document.getElementById('auto-test-status');
    if (statusEl) statusEl.textContent = '(error)';
});

socket.on('test_log', (entry) => {
    console.log(`[Test ${entry.level}] ${entry.msg}`);
});

// ── Page initialization ──────────────────────────────────────────────────────────

function initAutoTestPage() {
    loadCategories();
    loadTestHistory();
    refreshDeviceSnSelect();

    // check the device selection on init (the first default is the simulated device, which is safe)
    setTimeout(() => onDeviceSnChange(), 100);

    document.getElementById('auto-test-start').onclick = startAutoTest;
    document.getElementById('auto-test-stop').onclick = stopAutoTest;

    document.getElementById('auto-test-select-all').onclick = () => {
        document.querySelectorAll('#auto-test-categories input[type="checkbox"]')
            .forEach(cb => { cb.checked = true; });
    };
    document.getElementById('auto-test-deselect-all').onclick = () => {
        document.querySelectorAll('#auto-test-categories input[type="checkbox"]')
            .forEach(cb => { cb.checked = false; });
    };
}

// Initialize on the first switch to the automated tests tab
const autoTestTab = document.querySelector('[data-tab="mqtt-auto-test"]');
if (autoTestTab) {
    autoTestTab.addEventListener('click', () => {
        initAutoTestPage();
    }, { once: true });
}

// ══════════════════════════════════════════════════════════════════════════
// Image analysis API test page
// ══════════════════════════════════════════════════════════════════════════

const imageAnalysisState = {
    connected: false,
    busy: false,
    baseUrl: '',
    mtk: '',
    file: null,
    previewUrl: '',
    targets: [],
    activeTask: null,
};

const imageUi = {
    deviceUrl: document.getElementById('image-device-url'),
    account: document.getElementById('image-account'),
    password: document.getElementById('image-password'),
    connect: document.getElementById('image-connect'),
    connection: document.getElementById('image-analysis-connection'),
    algorithm: document.getElementById('image-algorithm'),
    taskId: document.getElementById('image-task-id'),
    regenerateTask: document.getElementById('image-regenerate-task'),
    file: document.getElementById('image-file'),
    fileMeta: document.getElementById('image-file-meta'),
    run: document.getElementById('image-run'),
    release: document.getElementById('image-release'),
    status: document.getElementById('image-analysis-status'),
    statusText: document.getElementById('image-analysis-status-text'),
    summary: document.getElementById('image-analysis-summary'),
    targetCount: document.getElementById('image-target-count'),
    faceCount: document.getElementById('image-face-count'),
    elapsed: document.getElementById('image-elapsed'),
    chunks: document.getElementById('image-chunks'),
    originalEmpty: document.getElementById('image-original-empty'),
    originalStage: document.getElementById('image-original-stage'),
    originalPreview: document.getElementById('image-original-preview'),
    overlay: document.getElementById('image-overlay-canvas'),
    resultEmpty: document.getElementById('image-result-empty'),
    resultPreview: document.getElementById('image-result-preview'),
    targetsEmpty: document.getElementById('image-targets-empty'),
    targetsWrap: document.getElementById('image-targets-table-wrap'),
    targetsBody: document.getElementById('image-targets-body'),
    rawResponse: document.getElementById('image-raw-response'),
};

function newImageTaskId() {
    const suffix = typeof globalThis.crypto?.randomUUID === 'function'
        ? globalThis.crypto.randomUUID()
        : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
    return `image-test-${suffix}`;
}

function setImageStatus(kind, text) {
    imageUi.status.className = `analysis-status ${kind}`;
    imageUi.statusText.textContent = text;
}

function setImageConnection(connected, label) {
    imageUi.connection.className = `connection-badge ${connected ? 'connected' : 'disconnected'}`;
    imageUi.connection.textContent = label || (connected ? 'Connected' : 'Not connected');
}

function updateImageButtons() {
    const taskLocked = Boolean(imageAnalysisState.activeTask);
    imageUi.connect.disabled = imageAnalysisState.busy;
    imageUi.algorithm.disabled = !imageAnalysisState.connected || imageAnalysisState.busy || taskLocked;
    imageUi.taskId.disabled = imageAnalysisState.busy || taskLocked;
    imageUi.regenerateTask.disabled = imageAnalysisState.busy || taskLocked;
    imageUi.file.disabled = imageAnalysisState.busy;
    imageUi.run.disabled = imageAnalysisState.busy
        || !imageAnalysisState.connected
        || !imageAnalysisState.file
        || !imageUi.algorithm.value
        || !imageUi.taskId.value.trim();
    imageUi.release.disabled = imageAnalysisState.busy || !taskLocked;
}

function imageApiError(payload, fallback) {
    const deviceMessage = payload?.deviceResponse?.resMsg?.[0];
    return deviceMessage?.msgText
        || deviceMessage?.messageKey
        || payload?.error
        || fallback;
}

async function parseTestApiResponse(response) {
    let payload = {};
    try {
        payload = await response.json();
    } catch (_) {
        throw new Error(`The test service returned non-JSON data (HTTP ${response.status})`);
    }
    if (!response.ok || payload.success !== true) {
        throw new Error(imageApiError(payload, `Request failed (HTTP ${response.status})`));
    }
    return payload;
}

function fillImageAlgorithms(algorithms) {
    imageUi.algorithm.innerHTML = '';
    if (!algorithms.length) {
        const option = document.createElement('option');
        option.value = '';
        option.textContent = 'The device has no image analysis algorithms';
        imageUi.algorithm.appendChild(option);
        return;
    }
    algorithms.forEach(algorithm => {
        const option = document.createElement('option');
        option.value = algorithm.algorithmId || '';
        option.textContent = `${algorithm.algorithmName || 'Unnamed algorithm'} (${algorithm.algorithmId || '-'})`;
        imageUi.algorithm.appendChild(option);
    });
}

async function connectImageDevice() {
    if (imageAnalysisState.activeTask) {
        const released = await releaseImageTask(true);
        if (!released) {
            setImageStatus('error', 'Releasing the current task failed; retry releasing it before connecting to another device');
            return;
        }
    }
    const baseUrl = imageUi.deviceUrl.value.trim();
    const account = imageUi.account.value.trim();
    const password = imageUi.password.value;
    if (!baseUrl || !account || !password) {
        setImageStatus('error', 'Enter the device address, account and password');
        return;
    }

    imageAnalysisState.busy = true;
    imageAnalysisState.connected = false;
    imageAnalysisState.mtk = '';
    setImageConnection(false, 'Connecting');
    setImageStatus('running', 'Logging in to the device and querying image analysis algorithms…');
    updateImageButtons();

    try {
        const response = await fetch('/api/image-analysis/login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ baseUrl, account, password }),
        });
        const payload = await parseTestApiResponse(response);
        imageUi.password.value = '';
        if (payload.passwordChangeRequired) {
            fillImageAlgorithms([]);
            setImageConnection(false, 'Password change required');
            setImageStatus('error', 'The device still uses its initial password; log in to the device console and change it first');
            return;
        }

        imageAnalysisState.baseUrl = payload.baseUrl;
        imageAnalysisState.mtk = payload.mtk;
        imageAnalysisState.connected = true;
        fillImageAlgorithms(Array.isArray(payload.algorithms) ? payload.algorithms : []);
        setImageConnection(true, `Connected · ${payload.accountName || account}`);
        if (payload.algorithms?.length) {
            setImageStatus('success', `Loaded ${payload.algorithms.length} image analysis algorithms`);
        } else {
            setImageStatus('error', 'Connected, but the device has no usable image analysis algorithms');
        }
    } catch (error) {
        fillImageAlgorithms([]);
        setImageConnection(false);
        setImageStatus('error', error.message);
    } finally {
        imageAnalysisState.busy = false;
        updateImageButtons();
    }
}

function formatFileSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
}

function clearImageResult() {
    imageAnalysisState.targets = [];
    imageUi.summary.classList.add('hidden');
    imageUi.targetsBody.innerHTML = '';
    imageUi.targetsWrap.classList.add('hidden');
    imageUi.targetsEmpty.classList.remove('hidden');
    imageUi.resultPreview.removeAttribute('src');
    imageUi.resultPreview.classList.add('hidden');
    imageUi.resultEmpty.classList.remove('hidden');
    imageUi.rawResponse.textContent = 'The image analysis API has not been called yet.';
    const ctx = imageUi.overlay.getContext('2d');
    ctx.clearRect(0, 0, imageUi.overlay.width, imageUi.overlay.height);
}

function selectImageFile() {
    const file = imageUi.file.files?.[0] || null;
    const supportedTypes = new Set(['image/jpeg', 'image/png', 'image/bmp']);
    if (file && (!supportedTypes.has(file.type) || file.size <= 0)) {
        imageUi.file.value = '';
        imageAnalysisState.file = null;
        setImageStatus('error', 'Select a non-empty JPEG, PNG or BMP image');
        updateImageButtons();
        return;
    }

    if (imageAnalysisState.previewUrl) URL.revokeObjectURL(imageAnalysisState.previewUrl);
    imageAnalysisState.file = file;
    imageAnalysisState.previewUrl = file ? URL.createObjectURL(file) : '';
    clearImageResult();

    if (!file) {
        imageUi.fileMeta.textContent = 'JPEG, PNG and BMP are supported; the device capability is the final limit.';
        imageUi.originalPreview.removeAttribute('src');
        imageUi.originalStage.classList.add('hidden');
        imageUi.originalEmpty.classList.remove('hidden');
    } else {
        imageUi.fileMeta.textContent = `${file.name} · ${formatFileSize(file.size)} · ${file.type || 'unknown type'}`;
        imageUi.originalPreview.src = imageAnalysisState.previewUrl;
        imageUi.originalStage.classList.remove('hidden');
        imageUi.originalEmpty.classList.add('hidden');
        setImageStatus(imageAnalysisState.connected ? 'success' : 'idle', 'Image selected, waiting to start analysis');
    }
    updateImageButtons();
}

function responseData(response) {
    return response?.resData?.resData || response?.resData || {};
}

function collectImageTargets(data) {
    const targets = [];
    (data.areaList || []).forEach(area => {
        (area.targetList || []).forEach(target => targets.push({
            ...target,
            _areaName: area.areaName || area.areaId || 'default',
        }));
    });
    return targets;
}

function targetConfidenceText(target) {
    const confidence = Array.isArray(target.confidence) ? target.confidence : [];
    if (!confidence.length) return '-';
    return confidence.map(item => {
        const score = typeof item.confidence === 'number'
            ? `${(item.confidence * 100).toFixed(1)}%`
            : '-';
        return `${item.label || 'unknown'} ${score}`;
    }).join(' / ');
}

function primaryTargetLabel(target) {
    const confidence = Array.isArray(target.confidence) ? target.confidence : [];
    return confidence[0]?.label || 'unknown';
}

function renderImageTargets(targets) {
    imageUi.targetsBody.innerHTML = '';
    if (!targets.length) {
        imageUi.targetsWrap.classList.add('hidden');
        imageUi.targetsEmpty.classList.remove('hidden');
        imageUi.targetsEmpty.textContent = 'Analysis succeeded, no targets detected';
        return;
    }

    targets.forEach((target, index) => {
        const row = document.createElement('tr');
        const box = target.box || {};
        const cells = [
            String(index + 1),
            target._areaName,
            primaryTargetLabel(target),
            targetConfidenceText(target),
            `${box.x ?? '-'}, ${box.y ?? '-'}, ${box.width ?? '-'}, ${box.height ?? '-'}`,
            String(Array.isArray(target.landmark) ? target.landmark.length : 0),
        ];
        cells.forEach((value, cellIndex) => {
            const cell = document.createElement('td');
            if (cellIndex === 2) {
                const pill = document.createElement('span');
                pill.className = 'target-label-pill';
                pill.textContent = value;
                cell.appendChild(pill);
            } else {
                cell.textContent = value;
                if (cellIndex === 3) cell.className = 'target-confidence';
            }
            row.appendChild(cell);
        });
        imageUi.targetsBody.appendChild(row);
    });
    imageUi.targetsEmpty.classList.add('hidden');
    imageUi.targetsWrap.classList.remove('hidden');
}

function drawImageOverlay() {
    const image = imageUi.originalPreview;
    const canvas = imageUi.overlay;
    if (!image.naturalWidth || !image.naturalHeight) return;

    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    canvas.style.width = `${image.clientWidth}px`;
    canvas.style.height = `${image.clientHeight}px`;
    canvas.style.left = `${image.offsetLeft}px`;
    canvas.style.top = `${image.offsetTop}px`;

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.lineWidth = Math.max(2, image.naturalWidth / 500);
    ctx.font = `${Math.max(14, image.naturalWidth / 55)}px sans-serif`;
    const colors = ['#ef4444', '#2563eb', '#16a34a', '#f59e0b', '#9333ea', '#0891b2'];

    imageAnalysisState.targets.forEach((target, index) => {
        const box = target.box || {};
        const x = Number(box.x);
        const y = Number(box.y);
        const width = Number(box.width);
        const height = Number(box.height);
        if (![x, y, width, height].every(Number.isFinite) || width <= 0 || height <= 0) return;

        const color = colors[index % colors.length];
        ctx.strokeStyle = color;
        ctx.strokeRect(x, y, width, height);

        const label = targetConfidenceText(target);
        const metrics = ctx.measureText(label);
        const labelHeight = Math.max(20, image.naturalWidth / 40);
        const labelY = Math.max(labelHeight, y);
        ctx.fillStyle = color;
        ctx.fillRect(x, labelY - labelHeight, metrics.width + 12, labelHeight);
        ctx.fillStyle = '#fff';
        ctx.fillText(label, x + 6, labelY - 5);

        ctx.fillStyle = '#22c55e';
        (target.landmark || []).forEach(point => {
            const px = Number(point.x ?? point.xRatio);
            const py = Number(point.y ?? point.yRatio);
            if (!Number.isFinite(px) || !Number.isFinite(py)) return;
            ctx.beginPath();
            ctx.arc(px, py, Math.max(2, image.naturalWidth / 300), 0, Math.PI * 2);
            ctx.fill();
        });
    });
}

function resolveResultImage(value) {
    if (!value) return '';
    if (value.startsWith('data:') || /^https?:\/\//i.test(value)) return value;
    try {
        return new URL(value, `${imageAnalysisState.baseUrl}/`).href;
    } catch (_) {
        return '';
    }
}

function sanitizedRawResult(result) {
    const copy = JSON.parse(JSON.stringify(result));
    const data = responseData(copy.response);
    if (typeof data.fullPicture === 'string' && data.fullPicture.startsWith('data:')) {
        data.fullPicture = `<Base64 annotated image omitted, ${data.fullPicture.length} characters>`;
    }
    return copy;
}

function renderImageAnalysisResult(result) {
    const data = responseData(result.response);
    const targets = collectImageTargets(data);
    imageAnalysisState.targets = targets;

    const faces = targets.filter(target =>
        (target.confidence || []).some(item => String(item.label || '').toLowerCase() === 'face')
    );
    imageUi.targetCount.textContent = String(targets.length);
    imageUi.faceCount.textContent = String(faces.length);
    imageUi.elapsed.textContent = `${result.elapsedMs} ms`;
    imageUi.chunks.textContent = String(result.upload?.totalChunks || 0);
    imageUi.summary.classList.remove('hidden');
    renderImageTargets(targets);

    const resultImage = resolveResultImage(data.fullPicture || '');
    if (resultImage) {
        imageUi.resultPreview.src = resultImage;
        imageUi.resultPreview.classList.remove('hidden');
        imageUi.resultEmpty.classList.add('hidden');
    } else {
        imageUi.resultPreview.classList.add('hidden');
        imageUi.resultEmpty.classList.remove('hidden');
        imageUi.resultEmpty.textContent = 'The device returned no annotated image; the structured detection boxes are drawn on the original image on the left';
    }

    imageUi.rawResponse.textContent = JSON.stringify(sanitizedRawResult(result), null, 2);
    requestAnimationFrame(drawImageOverlay);
}

async function runImageAnalysisTest() {
    const taskId = imageUi.taskId.value.trim();
    if (!/^[A-Za-z0-9_.:-]{1,128}$/.test(taskId)) {
        setImageStatus('error', 'The task ID allows only 1-128 letters, digits, dots, underscores, colons and hyphens');
        return;
    }
    if (!imageAnalysisState.file || !imageUi.algorithm.value) {
        setImageStatus('error', 'Select an algorithm and a test image');
        return;
    }

    imageAnalysisState.busy = true;
    setImageStatus('running', 'Creating the task, uploading the image and running inference…');
    imageUi.rawResponse.textContent = 'Request in progress…';
    updateImageButtons();

    try {
        const response = await fetch('/api/image-analysis/run', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/octet-stream',
                'x-anet-vision-base-url': imageAnalysisState.baseUrl,
                'x-anet-vision-mtk': imageAnalysisState.mtk,
                'x-anet-vision-algorithm-code': imageUi.algorithm.value,
                'x-anet-vision-task-id': taskId,
                'x-anet-vision-file-name': encodeURIComponent(imageAnalysisState.file.name),
            },
            body: imageAnalysisState.file,
        });
        const result = await parseTestApiResponse(response);
        imageAnalysisState.activeTask = {
            taskId,
            algorithmCode: imageUi.algorithm.value,
        };
        renderImageAnalysisResult(result);
        setImageStatus('success', `Analysis finished: ${imageAnalysisState.targets.length} targets detected`);
    } catch (error) {
        imageUi.rawResponse.textContent = error.message;
        setImageStatus('error', error.message);
    } finally {
        imageAnalysisState.busy = false;
        updateImageButtons();
    }
}

async function releaseImageTask(silent = false) {
    const task = imageAnalysisState.activeTask;
    if (!task) return true;

    imageAnalysisState.busy = true;
    if (!silent) setImageStatus('running', 'Releasing the image analysis task…');
    updateImageButtons();
    try {
        const response = await fetch('/api/image-analysis/cancel', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                baseUrl: imageAnalysisState.baseUrl,
                mtk: imageAnalysisState.mtk,
                algorithmCode: task.algorithmCode,
                taskId: task.taskId,
            }),
        });
        await parseTestApiResponse(response);
        imageAnalysisState.activeTask = null;
        if (!silent) setImageStatus('success', 'Task released; you can switch the algorithm or task ID');
        return true;
    } catch (error) {
        if (!silent) setImageStatus('error', `Failed to release the task: ${error.message}`);
        return false;
    } finally {
        imageAnalysisState.busy = false;
        updateImageButtons();
    }
}

function initImageAnalysisPage() {
    if (!imageUi.connect) return;
    imageUi.taskId.value = newImageTaskId();
    imageUi.connect.onclick = connectImageDevice;
    imageUi.file.onchange = selectImageFile;
    imageUi.run.onclick = runImageAnalysisTest;
    imageUi.release.onclick = () => releaseImageTask(false);
    imageUi.regenerateTask.onclick = () => {
        imageUi.taskId.value = newImageTaskId();
        updateImageButtons();
    };
    imageUi.algorithm.onchange = updateImageButtons;
    imageUi.taskId.oninput = updateImageButtons;
    imageUi.originalPreview.onload = drawImageOverlay;
    window.addEventListener('resize', drawImageOverlay);
    updateImageButtons();
}

initImageAnalysisPage();
