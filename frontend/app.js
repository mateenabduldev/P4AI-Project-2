const API_URL = "http://127.0.0.1:8000";

const form = document.getElementById("predictForm");
const submitBtn = document.getElementById("submitBtn");
const resultBox = document.getElementById("resultBox");
const errorBox = document.getElementById("errorBox");
const riskLabel = document.getElementById("riskLabel");
const riskProb = document.getElementById("riskProb");
const barFill = document.getElementById("barFill");
const bmiNote = document.getElementById("bmiNote");

function fillForm(data) {
  document.getElementById("gender").value = data.gender;
  document.getElementById("age").value = data.age;
  document.getElementById("hypertension").value = data.hypertension;
  document.getElementById("heart_disease").value = data.heart_disease;
  document.getElementById("ever_married").value = data.ever_married;
  document.getElementById("work_type").value = data.work_type;
  document.getElementById("Residence_type").value = data.Residence_type;
  document.getElementById("avg_glucose_level").value = data.avg_glucose_level;
  document.getElementById("bmi").value = data.bmi;
  document.getElementById("smoking_status").value = data.smoking_status;
}

document.getElementById("lowBtn").addEventListener("click", () => {
  fillForm({
    gender: "Female",
    age: 24,
    hypertension: "0",
    heart_disease: "0",
    ever_married: "No",
    work_type: "Private",
    Residence_type: "Urban",
    avg_glucose_level: 88.5,
    bmi: 22.1,
    smoking_status: "never smoked",
  });
});

document.getElementById("highBtn").addEventListener("click", () => {
  fillForm({
    gender: "Male",
    age: 72,
    hypertension: "1",
    heart_disease: "1",
    ever_married: "Yes",
    work_type: "Private",
    Residence_type: "Urban",
    avg_glucose_level: 225.4,
    bmi: 31.2,
    smoking_status: "formerly smoked",
  });
});

document.getElementById("missingBmiBtn").addEventListener("click", () => {
  fillForm({
    gender: "Male",
    age: 68,
    hypertension: "1",
    heart_disease: "0",
    ever_married: "Yes",
    work_type: "Self-employed",
    Residence_type: "Rural",
    avg_glucose_level: 210.0,
    bmi: "",
    smoking_status: "smokes",
  });
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  errorBox.classList.add("hidden");
  resultBox.classList.add("hidden");
  submitBtn.disabled = true;
  submitBtn.textContent = "Predicting...";

  const bmiRaw = document.getElementById("bmi").value.trim();

  const payload = {
    gender: document.getElementById("gender").value,
    age: Number(document.getElementById("age").value),
    hypertension: Number(document.getElementById("hypertension").value),
    heart_disease: Number(document.getElementById("heart_disease").value),
    ever_married: document.getElementById("ever_married").value,
    work_type: document.getElementById("work_type").value,
    Residence_type: document.getElementById("Residence_type").value,
    avg_glucose_level: Number(document.getElementById("avg_glucose_level").value),
    bmi: bmiRaw === "" ? null : Number(bmiRaw),
    smoking_status: document.getElementById("smoking_status").value,
  };

  try {
    const res = await fetch(`${API_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      throw new Error(`Request failed with status ${res.status}`);
    }

    const data = await res.json();
    const pct = Math.round(data.probability * 1000) / 10;
    const cls = data.prediction === 1 ? "high" : "low";

    riskLabel.textContent = data.label;
    riskLabel.className = `badge ${cls}`;
    riskProb.textContent = `${pct}% probability`;
    barFill.className = `bar-fill ${cls}`;
    barFill.style.width = `${Math.min(pct, 100)}%`;
    bmiNote.textContent = data.bmi_imputed
      ? "BMI was blank, so the Pipeline imputed the training median."
      : "BMI value was passed directly to the Pipeline.";

    resultBox.classList.remove("hidden");
  } catch (err) {
    errorBox.textContent = err.message || "Could not connect to backend API.";
    errorBox.classList.remove("hidden");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Predict Risk";
  }
});