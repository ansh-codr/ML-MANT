const form = document.getElementById("predict-form");
const resultText = document.getElementById("result-text");

const render = (payload) => {
  resultText.textContent = JSON.stringify(payload, null, 2);
};

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const data = new FormData(form);
  const body = Object.fromEntries(data.entries());
  const submitButton = form.querySelector("button");

  submitButton.disabled = true;
  render({ status: "loading" });

  try {
    const response = await fetch("http://127.0.0.1:8000/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        feature_a: Number(body.feature_a),
        feature_b: Number(body.feature_b),
        feature_c: Number(body.feature_c),
      }),
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const payload = await response.json();
    render(payload);
  } catch (err) {
    render({ error: err.message || "request failed" });
  } finally {
    submitButton.disabled = false;
  }
});
