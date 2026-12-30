/**
 * A logged-in session lives on one connection (specs/0144, LCF-17): when the
 * service closes that connection, the client drops the token instead of
 * sending it on the next connection, and `logout` forgets the token whatever
 * the service answers. A socket that answers what each test scripts stands
 * in for the service.
 */
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { type Server, type Socket, createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { AntinetError, connect } from "../src/index.ts";

interface Answer {
  status: number;
  body: unknown;
  close: boolean;
}

/** Answers each request with the next scripted answer and records each request's head, per connection. */
function scriptedService(answers: Answer[]): { path: string; connections: string[][]; server: Server } {
  const path = join(mkdtempSync(join(tmpdir(), "anet-")), "s.sock");
  const connections: string[][] = [];
  const server = createServer((socket: Socket) => {
    const heads: string[] = [];
    connections.push(heads);
    let received = "";
    socket.on("data", (chunk) => {
      received += chunk.toString("latin1");
      for (;;) {
        const headEnd = received.indexOf("\r\n\r\n");
        if (headEnd < 0) {
          return;
        }
        const head = received.slice(0, headEnd).toLowerCase();
        const lengthLine = head.split("\r\n").find((line) => line.startsWith("content-length:"));
        const length = lengthLine === undefined ? 0 : Number(lengthLine.split(":")[1]);
        if (received.length < headEnd + 4 + length) {
          return;
        }
        received = received.slice(headEnd + 4 + length);
        heads.push(head);
        const answer = answers.shift();
        assert.ok(answer !== undefined, "a request nobody scripted");
        const payload = JSON.stringify(answer.body);
        socket.write(
          `HTTP/1.1 ${answer.status} X\r\ncontent-type: application/json\r\ncontent-length: ${Buffer.byteLength(payload)}\r\n\r\n${payload}`,
        );
        if (answer.close) {
          socket.end();
          return;
        }
      }
    });
  });
  server.listen(path);
  return { path, connections, server };
}

test("a reconnect drops the token and refuses the request that needed it", async () => {
  const service = scriptedService([
    { status: 200, body: { token: "abc" }, close: true },
    { status: 200, body: { status: "ok" }, close: false },
  ]);
  const client = connect({ socket: service.path });
  try {
    await client.login("ana", "password");
    // The service's close reaches the client before its next request.
    await new Promise((resolve) => setTimeout(resolve, 50));
    await assert.rejects(client.status(), (error: unknown) => error instanceof AntinetError && error.code === "session_ended");
    assert.deepEqual(await client.status(), { status: "ok" });
  } finally {
    await client.close();
    service.server.close();
  }
  assert.equal(service.connections.length, 2);
  assert.ok(!service.connections[1]![0]!.includes("authorization"));
});

test("a refused logout still forgets the token", async () => {
  const service = scriptedService([
    { status: 200, body: { token: "abc" }, close: false },
    { status: 401, body: { error: { message: "the session has ended", type: "session_ended", code: 401 } }, close: false },
    { status: 200, body: { status: "ok" }, close: false },
  ]);
  const client = connect({ socket: service.path });
  try {
    await client.login("ana", "password");
    await assert.rejects(client.logout(), (error: unknown) => error instanceof AntinetError && error.code === "session_ended");
    assert.deepEqual(await client.status(), { status: "ok" });
  } finally {
    await client.close();
    service.server.close();
  }
  assert.ok(service.connections[0]![1]!.includes("authorization: bearer abc"));
  assert.ok(!service.connections[0]![2]!.includes("authorization"));
});
