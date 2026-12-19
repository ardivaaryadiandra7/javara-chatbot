const API_URL = "http://127.0.0.1:8000/chat"; // <-- Sesuaikan path endpoint Anda

const chatForm = document.getElementById("chat-form");
const userInput = document.getElementById("user-input");
const langSelect = document.getElementById("lang-select");
const chatBox = document.getElementById("chat-box");
const sendBtn = document.getElementById("send-btn");

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();

  const message = userInput.value.trim();
  if (!message) return;

  // 1. Tampilkan pesan user ke layar
  appendMessage(message, "user");
  userInput.value = "";
  setLoading(true);

  // 2. Siapkan payload sesuai ChatRequest
  const payload = {
    message: message,
    lang: langSelect.value || null // null jika pilih "Auto"
  };

  // Tambahkan bubble indikator mengetik
  const loadingBubble = appendMessage("Sedang mengetik...", "bot");

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify(payload)
    });

    if (!response.ok) {
      throw new Error(`HTTP error! Status: ${response.status}`);
    }

    // 3. Parse JSON sesuai ChatResponse
    const data = await response.json();

    // Hapus bubble loading dan tampilkan jawaban asli
    loadingBubble.remove();
    appendBotResponse(data);

  } catch (error) {
    console.error("Fetch error:", error);
    loadingBubble.textContent = "Maaf, gagal terhubung ke server.";
    loadingBubble.classList.add("refused");
  } finally {
    setLoading(false);
    userInput.focus();
  }
});

// Fungsi menampilkan teks biasa (User / Loading)
function appendMessage(text, sender) {
  const msgDiv = document.createElement("div");
  msgDiv.classList.add("message", sender);
  msgDiv.textContent = text;
  chatBox.appendChild(msgDiv);
  scrollToBottom();
  return msgDiv;
}

// Fungsi merender ChatResponse secara lengkap
function appendBotResponse(data) {
  const msgDiv = document.createElement("div");
  msgDiv.classList.add("message", "bot");

  // Tandai visual jika jawaban ditolak (refused: true)
  if (data.refused) {
    msgDiv.classList.add("refused");
  }

  // Teks jawaban utama
  const answerP = document.createElement("p");
  answerP.textContent = data.answer;
  msgDiv.appendChild(answerP);

  // Render links jika array links tidak kosong
  if (data.links && data.links.length > 0) {
    const linkContainer = document.createElement("div");
    linkContainer.classList.add("link-list");

    data.links.forEach((item) => {
      const a = document.createElement("a");
      a.href = item.url;
      a.textContent = item.label || item.url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.classList.add("link-btn");
      linkContainer.appendChild(a);
    });

    msgDiv.appendChild(linkContainer);
  }

  // Opsional: log metadata ke console untuk keperluan debugging
  console.debug("Metadata Chatbot:", {
    intent: data.intent,
    confidence: data.confidence_score,
    reason: data.reason,
    degraded: data.degraded,
    sources: data.sources
  });

  chatBox.appendChild(msgDiv);
  scrollToBottom();
}

function setLoading(isLoading) {
  userInput.disabled = isLoading;
  sendBtn.disabled = isLoading;
}

function scrollToBottom() {
  chatBox.scrollTop = chatBox.scrollHeight;
}
