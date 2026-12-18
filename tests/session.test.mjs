// Chạy: node --test tests/session.test.mjs
import { readFileSync } from "node:fs";
import test from "node:test";
import assert from "node:assert/strict";

// web/session.js không có import nên nạp thẳng được (không cần bundler)
const src = readFileSync(new URL("../web/session.js", import.meta.url), "utf8");
const { Session } = await import("data:text/javascript," + encodeURIComponent(src));

test("không vẽ khi chưa bấm SPACE", () => {
  const s = new Session({ alpha: 1 });
  assert.equal(s.update({ x: 0, y: 0 }), false);
  assert.deepEqual(s.allStrokes(), []);
});

test("vòng trạng thái idle -> drawing -> done -> drawing (xoá hình cũ)", () => {
  const s = new Session({ alpha: 1 });
  assert.equal(s.toggle(), "drawing");
  s.update({ x: 0, y: 0 }); s.update({ x: 50, y: 0 });
  assert.equal(s.toggle(), "done");
  assert.equal(s.allStrokes().length, 1);
  assert.equal(s.toggle(), "drawing");
  assert.deepEqual(s.allStrokes(), []);
});

test("bỏ điểm gần nhau hơn minDist", () => {
  const s = new Session({ alpha: 1, minDist: 4 });
  s.toggle();
  assert.equal(s.update({ x: 0, y: 0 }), true);
  assert.equal(s.update({ x: 1, y: 1 }), false);
  assert.equal(s.update({ x: 10, y: 0 }), true);
});

test("mất tay giữa nét thì đóng nét, tay hiện lại bắt đầu nét mới", () => {
  const s = new Session({ alpha: 1 });
  s.toggle();
  s.update({ x: 0, y: 0 }); s.update({ x: 50, y: 0 });
  s.update(null);
  s.update({ x: 200, y: 200 }); s.update({ x: 250, y: 200 });
  assert.equal(s.allStrokes().length, 2);   // không có đoạn nối thẳng từ (50,0) sang (200,200)
});

test("làm mượt EMA: alpha = 0.5 đi nửa đường tới điểm mới", () => {
  const s = new Session({ alpha: 0.5, minDist: 0 });
  s.toggle();
  s.update({ x: 0, y: 0 }); s.update({ x: 100, y: 0 });
  assert.deepEqual(s.allStrokes()[0][1], [50, 0]);
});
