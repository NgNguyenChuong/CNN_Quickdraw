// Phần dùng chung cho cả trang canvas lẫn trang camera: gọi /predict và hiển thị kết quả.
// Hai trang chỉ cần có sẵn 3 phần tử: #top (kết quả), #bars (thanh %), #hint (ghi chú nhỏ).

const $ = id => document.getElementById(id);

// Icon cho 25 lớp (emoji nên không cần file ảnh). Lớp lạ -> "❓".
export const ICONS = {
  apple: "🍎", basketball: "🏀", book: "📖", bowtie: "🎀", butterfly: "🦋", candle: "🕯️", cloud: "☁️", cup: "☕",
  door: "🚪", envelope: "✉️", eyeglasses: "👓", fish: "🐟", flower: "🌸", guitar: "🎸", hammer: "🔨", hat: "🎩",
  "ice cream": "🍦", leaf: "🍃", lightning: "⚡", pants: "👖", scissors: "✂️", star: "⭐", sun: "☀️", "t-shirt": "👕", tree: "🌳",
};

// Tên tiếng Việt để người dùng biết nên vẽ gì.
export const VI = {
  apple: "quả táo", basketball: "bóng rổ", book: "quyển sách", bowtie: "nơ cổ", butterfly: "con bướm", candle: "cây nến", cloud: "đám mây",
  cup: "cái cốc", door: "cánh cửa", envelope: "phong bì", eyeglasses: "mắt kính", fish: "con cá", flower: "bông hoa", guitar: "đàn guitar",
  hammer: "cái búa", hat: "cái mũ", "ice cream": "cây kem", leaf: "chiếc lá", lightning: "tia chớp", pants: "quần dài",
  scissors: "cái kéo", star: "ngôi sao", sun: "mặt trời", "t-shirt": "áo thun", tree: "cái cây",
};

// Tiếng "phần thưởng" nhỏ: 3 nốt đi lên (Đô-Mi-Sol), tạo trực tiếp bằng WebAudio nên không cần file âm thanh.
let audio;
function unlockAudio() {   // trình duyệt chỉ cho phát tiếng sau khi người dùng đã bấm/chạm/nhấn phím ít nhất một lần
  audio ??= new AudioContext();
  if (audio.state === "suspended") audio.resume();
}
addEventListener("pointerdown", unlockAudio, { once: true });
addEventListener("keydown", unlockAudio, { once: true });

export function playReward() {
  try { unlockAudio(); } catch { return; }   // không có WebAudio thì bỏ qua, không làm hỏng trang
  [523.25, 659.25, 783.99].forEach((freq, i) => {
    const t = audio.currentTime + i * 0.09, osc = audio.createOscillator(), gain = audio.createGain();
    osc.type = "sine"; osc.frequency.value = freq;
    gain.gain.setValueAtTime(0.0001, t);                   // tăng nhanh rồi tắt dần -> tiếng "ting" mềm, không gắt
    gain.gain.exponentialRampToValueAtTime(0.12, t + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.3);
    osc.connect(gain).connect(audio.destination);
    osc.start(t); osc.stop(t + 0.32);
  });
}

/** Hiện danh sách những thứ vẽ được vào #classes (nếu trang có phần tử này). */
function renderClasses() {
  const el = $("classes");
  if (!el) return;
  el.innerHTML = Object.keys(ICONS).map(k =>
    `<div class="chip" data-label="${k}"><span class="ic">${ICONS[k]}</span><span><b>${k}</b><i>${VI[k]}</i></span></div>`).join("");
}
renderClasses();

export function showResult(label, top3, hint = "") {
  $("top").innerHTML = label
    ? `<span class="icon">${ICONS[label] ?? "❓"}</span><div><small>Có vẻ bạn đang vẽ</small><strong>${label}</strong></div>`
    : `<span class="empty">Hãy vẽ gì đó...</span>`;
  $("hint").textContent = hint;
  $("bars").innerHTML = top3.map(g => `
    <div class="row"><span>${ICONS[g.label] ?? "❓"}</span><span>${g.label}</span>
      <div class="bar"><div style="width:${g.prob * 100}%"></div></div>
      <span class="pct">${Math.round(g.prob * 100)}%</span></div>`).join("");
  document.querySelectorAll(".chip").forEach(c => c.classList.toggle("active", c.dataset.label === label));
}

/** getStrokes: hàm trả về danh sách nét hiện tại. Trả về {now, schedule, cancel}. */
export function createPredictor(getStrokes) {
  let timer = null, seq = 0, rewarded = null;   // rewarded: lớp đã được thưởng của hình hiện tại

  /** final = true khi người dùng vừa kết thúc vẽ (nhấc bút / bấm kết thúc): lúc này mới phát tiếng thưởng. */
  async function now({ final = false } = {}) {
    const strokes = getStrokes();
    if (!strokes.length) return;
    const mine = ++seq;                // đánh số request; response về trễ sẽ bị bỏ qua
    try {
      const res = await fetch("/predict", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ strokes }),
      });
      if (mine !== seq) return;        // đã có request mới hơn -> kết quả này cũ, bỏ
      const data = await res.json();
      if (res.ok) {
        showResult(data.prediction, data.top_3, `${data.processing_ms} ms · model v${data.model_version}`);
        // thưởng khi đã khá chắc (>= 50%) và chưa thưởng lớp này cho hình hiện tại (vẽ nhiều nét không bị kêu liên tục)
        if (final && data.confidence >= 0.5 && data.prediction !== rewarded) { rewarded = data.prediction; playReward(); }
      } else showResult(null, [], data.detail);   // ví dụ "Hình vẽ quá nhỏ"
    } catch { showResult(null, [], "Không kết nối được server"); }
  }

  // Không gọi mỗi lần có điểm mới (hàng chục lần/giây): chỉ gọi tối đa 1 lần / 120 ms.
  function schedule() {
    if (timer) return;
    timer = setTimeout(() => { timer = null; now(); }, 120);
  }

  const cancel = () => { seq++; rewarded = null; };   // xoá hình: bỏ request đang bay, cho phép thưởng lại

  return { now, schedule, cancel };
}
