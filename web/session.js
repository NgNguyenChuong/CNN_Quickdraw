// Gom các điểm đầu ngón tay thành nét vẽ (bản JS của lớp Session trong app webcam cũ). Không phụ thuộc camera hay DOM.
//   SPACE lần 1: bắt đầu vẽ  ->  SPACE lần 2: kết thúc  ->  SPACE lần 3: xoá và vẽ hình mới
export class Session {
  /** alpha: làm mượt EMA (1 = không làm mượt, nhỏ hơn = mượt hơn nhưng trễ hơn); minDist: bỏ điểm gần nhau hơn (px). */
  constructor({ minDist = 4, alpha = 0.5 } = {}) {
    this.minDist = minDist;
    this.alpha = alpha;
    this.smooth = null;   // vị trí đã làm mượt của đầu ngón tay
    this.clear();
  }

  clear() { this.strokes = []; this.cur = []; this.state = "idle"; }   // state: idle | drawing | done

  toggle() {
    if (this.state === "drawing") { this._finish(); this.state = "done"; }
    else { this.clear(); this.state = "drawing"; }   // từ idle hoặc done: bắt đầu hình mới
    return this.state;
  }

  _finish() { if (this.cur.length) { this.strokes.push(this.cur); this.cur = []; } }

  /** tip = {x, y} hoặc null (mất tay). Trả về true nếu vừa thêm một điểm vào nét. */
  update(tip) {
    if (!tip) {              // mất tay giữa nét: đóng nét, để khi tay hiện lại không bị nối thẳng sang chỗ khác
      this.smooth = null;
      this._finish();
      return false;
    }
    const p = [tip.x, tip.y], s = this.smooth, a = this.alpha;
    this.smooth = s ? [a * p[0] + (1 - a) * s[0], a * p[1] + (1 - a) * s[1]] : p;
    if (this.state !== "drawing") return false;
    const last = this.cur[this.cur.length - 1];
    if (last && Math.hypot(this.smooth[0] - last[0], this.smooth[1] - last[1]) < this.minDist) return false;
    this.cur.push(this.smooth);
    return true;
  }

  allStrokes() { return this.cur.length ? [...this.strokes, this.cur] : this.strokes; }
}
