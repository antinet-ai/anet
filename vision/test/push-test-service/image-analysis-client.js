'use strict';

const crypto = require('crypto');

const DEFAULT_CHUNK_SIZE = 8 * 1024 * 1024;

class DeviceApiError extends Error {
  constructor(message, options = {}) {
    super(message);
    this.name = 'DeviceApiError';
    this.status = options.status || 0;
    this.path = options.path || '';
    this.payload = options.payload || null;
  }
}

function normalizeBaseUrl(input) {
  const value = String(input || '').trim();
  if (!value) throw new DeviceApiError('The device address must not be empty');

  let url;
  try {
    url = new URL(value);
  } catch (_) {
    throw new DeviceApiError('Invalid device address; enter a full http:// or https:// address');
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new DeviceApiError('The device address supports only HTTP or HTTPS');
  }
  if (url.username || url.password) {
    throw new DeviceApiError('The device address must not contain a user name or password');
  }
  if (url.search || url.hash) {
    throw new DeviceApiError('The device address must not contain query parameters or a fragment');
  }
  return url.toString().replace(/\/$/, '');
}

function md5Password(password) {
  return crypto.createHash('md5').update(String(password || ''), 'utf8').digest('hex');
}

function payloadData(payload) {
  return payload && payload.resData && payload.resData.resData
    ? payload.resData.resData
    : (payload && payload.resData) || {};
}

function errorMessage(payload, fallback) {
  const item = payload && Array.isArray(payload.resMsg) ? payload.resMsg[0] : null;
  return (item && (item.msgText || item.messageKey || item.msgCode)) || fallback;
}

async function fetchWithTimeout(url, options, timeoutMs) {
  if (typeof fetch !== 'function' || typeof FormData !== 'function' || typeof Blob !== 'function') {
    throw new DeviceApiError('This Node.js version lacks built-in fetch/FormData; use Node.js 18 or later');
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } catch (error) {
    if (error && error.name === 'AbortError') {
      throw new DeviceApiError(`Request timed out (${timeoutMs} ms)`);
    }
    if (error instanceof DeviceApiError) throw error;
    throw new DeviceApiError(`Cannot reach the device: ${error.message}`);
  } finally {
    clearTimeout(timer);
  }
}

async function parseDeviceResponse(response, path) {
  const text = await response.text();
  let payload;
  try {
    payload = text ? JSON.parse(text) : {};
  } catch (_) {
    throw new DeviceApiError(`The device API returned non-JSON data: ${path}`, {
      status: response.status,
      path,
    });
  }

  if (!response.ok || payload.resCode !== 1) {
    throw new DeviceApiError(errorMessage(payload, `Device API call failed: ${path}`), {
      status: response.status,
      path,
      payload,
    });
  }
  return payload;
}

async function postJson(baseUrl, path, body, mtk = '', timeoutMs = 30000) {
  const response = await fetchWithTimeout(`${normalizeBaseUrl(baseUrl)}${path}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(mtk ? { mtk, token: mtk } : {}),
    },
    body: JSON.stringify(body || {}),
  }, timeoutMs);
  return parseDeviceResponse(response, path);
}

async function postMultipart(baseUrl, path, form, mtk, timeoutMs = 120000) {
  const response = await fetchWithTimeout(`${normalizeBaseUrl(baseUrl)}${path}`, {
    method: 'POST',
    headers: { mtk, token: mtk },
    body: form,
  }, timeoutMs);
  return parseDeviceResponse(response, path);
}

async function loginAndListAlgorithms({ baseUrl, account, password }) {
  if (!String(account || '').trim()) throw new DeviceApiError('The login account must not be empty');
  if (!String(password || '')) throw new DeviceApiError('The login password must not be empty');

  const normalizedBaseUrl = normalizeBaseUrl(baseUrl);
  const login = await postJson(normalizedBaseUrl, '/gtw/vision/login/DoLogin', {
    account: String(account).trim(),
    pwd: md5Password(password),
  });
  const loginData = payloadData(login);
  if (!loginData.mtk) throw new DeviceApiError('The successful login response has no mtk');

  const page = await postJson(normalizedBaseUrl, '/gtw/vision/algorithm/page', {
    algorithmUsage: '2',
    algorithmName: '',
    supplier: '',
    algorithmId: '',
    algorithmCategory: '',
    pageNum: 1,
    pageSize: 1000,
  }, loginData.mtk);
  const rows = payloadData(page).rows;

  return {
    baseUrl: normalizedBaseUrl,
    mtk: loginData.mtk,
    accountName: loginData.accountName || String(account).trim(),
    passwordChangeRequired: loginData.passwordChangeRequired === true,
    algorithms: Array.isArray(rows) ? rows : [],
  };
}

function positiveInteger(value) {
  const number = Number(value);
  return Number.isSafeInteger(number) && number > 0 ? number : 0;
}

async function cancelUpload(baseUrl, mtk, uploadId) {
  if (!uploadId) return;
  await postJson(baseUrl, '/gtw/vision/atomic/model/cancelUpload', { uploadId }, mtk, 30000);
}

async function uploadImage({ baseUrl, mtk, fileName, imageBuffer }) {
  if (!Buffer.isBuffer(imageBuffer) || imageBuffer.length === 0) {
    throw new DeviceApiError('Select a non-empty image');
  }
  const safeFileName = String(fileName || 'image.jpg').replace(/[\r\n"\\/]/g, '_').slice(0, 255);
  const capabilitiesResponse = await postJson(
    baseUrl,
    '/gtw/vision/atomic/model/uploadCapabilities',
    {},
    mtk,
    30000
  );
  const capabilities = payloadData(capabilitiesResponse);
  const maxEncodedImageBytes = positiveInteger(capabilities.maxEncodedImageBytes);
  const availableBytes = positiveInteger(capabilities.availableForNewUploadsBytes);
  if (maxEncodedImageBytes && imageBuffer.length > maxEncodedImageBytes) {
    throw new DeviceApiError(`Image size ${imageBuffer.length} bytes exceeds the device limit of ${maxEncodedImageBytes} bytes`);
  }
  if (availableBytes && imageBuffer.length > availableBytes) {
    throw new DeviceApiError(`Not enough safe free space on the device: ${imageBuffer.length} bytes needed, ${availableBytes} bytes available`);
  }

  const maxChunkSize = positiveInteger(capabilities.maxChunkSize) || DEFAULT_CHUNK_SIZE;
  const chunkSize = Math.min(DEFAULT_CHUNK_SIZE, maxChunkSize);
  const totalChunks = Math.ceil(imageBuffer.length / chunkSize);
  const clientRequestId = crypto.randomUUID
    ? crypto.randomUUID()
    : crypto.randomBytes(16).toString('hex');
  let uploadId = '';

  try {
    for (let chunkIndex = 0; chunkIndex < totalChunks; chunkIndex++) {
      const start = chunkIndex * chunkSize;
      const end = Math.min(start + chunkSize, imageBuffer.length);
      const chunk = imageBuffer.subarray(start, end);
      const form = new FormData();
      form.append('file', new Blob([chunk]), safeFileName);
      form.append('purpose', 'image');
      form.append('chunkIndex', String(chunkIndex));
      form.append('totalChunks', String(totalChunks));
      form.append('totalSize', String(imageBuffer.length));
      form.append('chunkSize', String(chunk.length));
      form.append('clientRequestId', clientRequestId);
      if (uploadId) form.append('uploadId', uploadId);

      const uploadResponse = await postMultipart(
        baseUrl,
        '/gtw/vision/atomic/model/uploadTemp',
        form,
        mtk
      );
      const uploadData = payloadData(uploadResponse);
      uploadId = uploadData.uploadId || uploadId;
      if (!uploadId) throw new DeviceApiError('The upload response has no uploadId');
      const expectedNext = chunkIndex + 1;
      if (Number(uploadData.nextChunkIndex) !== expectedNext) {
        throw new DeviceApiError(`The device expects chunk ${uploadData.nextChunkIndex}, but the client has sent up to ${expectedNext}`);
      }
      if (chunkIndex === totalChunks - 1 && uploadData.complete !== true) {
        throw new DeviceApiError('The device did not confirm the upload was complete after the last chunk was sent');
      }
    }
  } catch (error) {
    if (uploadId) await cancelUpload(baseUrl, mtk, uploadId).catch(() => {});
    throw error;
  }

  return {
    uploadId,
    totalSize: imageBuffer.length,
    totalChunks,
    capabilities,
  };
}

async function runImageAnalysis({ baseUrl, mtk, algorithmCode, taskId, fileName, imageBuffer }) {
  if (!String(mtk || '').trim()) throw new DeviceApiError('mtk must not be empty; reconnect the device');
  if (!String(algorithmCode || '').trim()) throw new DeviceApiError('Select an image analysis algorithm');
  if (!String(taskId || '').trim()) throw new DeviceApiError('taskId must not be empty');

  const startedAt = Date.now();
  await postJson(baseUrl, '/gtw/vision/visionhost/PTaskCreate', {
    mvDebug: 'AnetVision-Debug',
    taskId: String(taskId).trim(),
    algorithmCode: String(algorithmCode).trim(),
    algorithmUpdateTime: String(Date.now()),
  }, mtk, 120000);

  let upload = null;
  try {
    upload = await uploadImage({ baseUrl, mtk, fileName, imageBuffer });
    const detection = await postJson(baseUrl, '/gtw/vision/visionhost/PTaskDetectPic', {
      taskId: String(taskId).trim(),
      algorithmCode: String(algorithmCode).trim(),
      uploadId: upload.uploadId,
    }, mtk, 120000);
    return {
      taskId: String(taskId).trim(),
      algorithmCode: String(algorithmCode).trim(),
      elapsedMs: Date.now() - startedAt,
      upload: {
        totalSize: upload.totalSize,
        totalChunks: upload.totalChunks,
      },
      response: detection,
    };
  } catch (error) {
    if (upload && upload.uploadId) {
      await cancelUpload(baseUrl, mtk, upload.uploadId).catch(() => {});
    }
    await cancelImageTask({ baseUrl, mtk, algorithmCode, taskId }).catch(() => {});
    throw error;
  }
}

async function cancelImageTask({ baseUrl, mtk, algorithmCode, taskId }) {
  return postJson(baseUrl, '/gtw/vision/visionhost/PTaskCancle', {
    mvDebug: 'AnetVision-Debug',
    taskId: String(taskId || '').trim(),
    algorithmCode: String(algorithmCode || '').trim(),
  }, mtk, 30000);
}

module.exports = {
  DeviceApiError,
  normalizeBaseUrl,
  md5Password,
  payloadData,
  loginAndListAlgorithms,
  uploadImage,
  runImageAnalysis,
  cancelImageTask,
};
